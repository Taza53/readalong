//! Speech-friendly math normalization for PDF glyphs.
//!
//! PDF text keeps mathematical notation as raw glyphs: `∥A∥₂ = σ₁` comes out
//! as `∥`, `A`, `∥`, `2`, `=`, `σ`, `1`, and symbols missing from the TTS
//! vocab are simply dropped. This module rewrites those glyph runs into
//! spoken words while keeping every output char attached to the glyph box it
//! came from, so highlighting and click-to-seek stay aligned.

use crate::pdf::CharBox;

fn center(b: CharBox) -> f32 {
    (b.top + b.bottom) * 0.5
}

fn height(b: CharBox) -> f32 {
    b.top - b.bottom
}

/// A digit drawn small and low relative to its neighbour is a subscript.
fn is_sub(prev: CharBox, cur: CharBox) -> bool {
    center(cur) < center(prev) - 0.8 && height(cur) < height(prev) * 0.85
}

fn is_sup(prev: CharBox, cur: CharBox) -> bool {
    center(cur) > center(prev) + 0.8 && height(cur) < height(prev) * 0.85
}

/// Combining marks, plus this font's accent drawn over the letter before it
/// (`ŷ` arrives as `y` followed by a separate tilde glyph).
pub(crate) fn is_accent(c: char) -> bool {
    matches!(c, '\u{304}' | '\u{305}' | '\u{AF}' | '\u{E024}')
}

/// The glyph a raised digit is an exponent of. This font writes a zero-width
/// space glyph between `a` and the `2` of `a²`, so the glyph stream is not
/// adjacent; the boxes touching (gap 0.0pt measured) is what proves they are
/// one symbol rather than "step 2".
fn sup_base(tokens: &[(char, CharBox)], i: usize) -> Option<usize> {
    if !tokens[i].0.is_ascii_digit() {
        return None;
    }
    let mut k = i;
    while let Some(j) = tokens[..k].iter().rposition(|(c, _)| !c.is_whitespace()) {
        if !tokens[j].0.is_alphanumeric()
            // Touching, not merely to the right: a line-start digit sits far
            // from the glyph on the previous line, and a word space is wide.
            || (tokens[k].1.left - tokens[j].1.right).abs() > 0.6
        {
            break;
        }
        k = j;
    }
    (k < i && tokens[k].0.is_alphanumeric()).then_some(k)
}

/// How a raised digit is read: 2 and 3 have their own words, the rest need the
/// phrase, so 10^7 is "ten to the power of seven" and not "ten seven".
fn power(d: &str) -> String {
    if matches!(d, "squared" | "cubed") {
        d.to_string()
    } else {
        format!("to the power of {d}")
    }
}

/// True when `cur` starts where `prev` ends. Math is set glyph by glyph with no
/// spacing, so an index always touches its base; prose, table columns and
/// fraction numerators are set apart, which is what keeps them out.
fn attached(prev: CharBox, cur: CharBox) -> bool {
    (cur.left - prev.right).abs() <= 1.0
}

/// The glyph `i`'s index hangs off. Index glyphs share a size and baseline, so
/// the walk skips them and stops at the first bigger glyph. Matrix entries are
/// set apart by positioning alone (`a11a12` has no space glyph), so this finds
/// each entry's own base instead of the row's first letter.
fn index_base(tokens: &[(char, CharBox)], i: usize) -> Option<usize> {
    let b = tokens[i].1;
    let mut k = i;
    let mut right = i;
    while k > 0 {
        let (c, pb) = tokens[k - 1];
        if is_accent(c) || c == '_' || c.is_whitespace() {
            k -= 1;
            continue;
        }
        // An exponent printed above the index (`x²₁` for x₁²) shares the
        // index's slot instead of sitting beside it, so it is passed through
        // without the attachment check. The speech keeps the printed order and
        // says "x squared sub one".
        if center(pb) > center(b) + 0.8 && height(pb) < height(b) * 1.05 {
            k -= 1;
            continue;
        }
        if !attached(pb, tokens[right].1) {
            return None;
        }
        if !c.is_alphanumeric() {
            return None;
        }
        if is_letter_sub(pb, b) {
            return Some(k - 1);
        }
        if height(pb) < height(b) * 1.05 && (center(pb) - center(b)).abs() <= 0.5 {
            right = k - 1;
            k -= 1;
            continue;
        }
        return None;
    }
    None
}

/// True when `i` begins an index rather than continuing one.
fn index_fresh(tokens: &[(char, CharBox)], i: usize) -> bool {
    let b = tokens[i].1;
    match tokens[..i].iter().rev().find(|(c, _)| !is_accent(*c)) {
        Some((c, pb)) => {
            !c.is_alphanumeric() || is_letter_sub(*pb, b) || center(*pb) > center(b) + 0.8
        }
        None => true,
    }
}

/// A letter drawn small and low against the glyph before it. Text fonts set
/// every glyph of a word on one baseline, so the bottom offset is what keeps
/// prose out: "layer" has short `a`, `y`, `e`, `r` but identical bottoms,
/// while a real subscript's box bottom sits clear of the base's.
fn is_letter_sub(base: CharBox, cur: CharBox) -> bool {
    height(cur) < height(base) * 0.85
        && (cur.bottom - base.bottom).abs() > 0.2
        && center(cur) < center(base)
}

/// The rewritten glyph stream. `spoke` records that the last entry came from a
/// spoken word, so a full-size glyph drawn right after an index ("a2x") starts
/// a new word instead of running into it as "twox".
#[derive(Default)]
struct Spoken {
    chars: Vec<(char, CharBox)>,
    spoke: bool,
}

impl Spoken {
    fn push(&mut self, c: char, b: CharBox) {
        if self.spoke && !c.is_whitespace() {
            self.chars.push((' ', b));
        }
        self.chars.push((c, b));
        self.spoke = false;
    }

    fn emit(&mut self, word: &str, b: CharBox) {
        if !self.chars.is_empty()
            && !word.is_empty()
            && !self.chars.last().is_some_and(|(c, _)| c.is_whitespace())
        {
            self.chars.push((' ', b));
        }
        for c in word.chars() {
            self.chars.push((c, b));
        }
        self.spoke = word.chars().last().is_some_and(|c| !c.is_whitespace());
    }
}

fn digit(c: char) -> Option<&'static str> {
    match c {
        '0' => Some("zero"),
        '1' => Some("one"),
        '2' => Some("two"),
        '3' => Some("three"),
        '4' => Some("four"),
        '5' => Some("five"),
        '6' => Some("six"),
        '7' => Some("seven"),
        '8' => Some("eight"),
        '9' => Some("nine"),
        _ => None,
    }
}

fn sub_digit(c: char) -> Option<&'static str> {
    match c {
        '₀' => Some("zero"),
        '₁' => Some("one"),
        '₂' => Some("two"),
        '₃' => Some("three"),
        '₄' => Some("four"),
        '₅' => Some("five"),
        '₆' => Some("six"),
        '₇' => Some("seven"),
        '₈' => Some("eight"),
        '₉' => Some("nine"),
        _ => None,
    }
}

fn sup_digit(c: char) -> Option<&'static str> {
    match c {
        '⁰' => Some("zero"),
        '¹' => Some("one"),
        '²' => Some("squared"),
        '³' => Some("cubed"),
        '⁴' => Some("four"),
        '⁵' => Some("five"),
        '⁶' => Some("six"),
        '⁷' => Some("seven"),
        '⁸' => Some("eight"),
        '⁹' => Some("nine"),
        'ⁿ' => Some("n"),
        'ⁱ' => Some("i"),
        _ => None,
    }
}

fn greek(c: char) -> Option<&'static str> {
    Some(match c {
        'α' => "alpha",
        'β' => "beta",
        'γ' => "gamma",
        'δ' => "delta",
        'Δ' | '∆' => "capital delta",
        'ε' => "epsilon",
        'ζ' => "zeta",
        'η' => "eta",
        'θ' => "theta",
        'ι' => "iota",
        'κ' => "kappa",
        'λ' => "lambda",
        'Λ' => "capital lambda",
        'μ' | 'µ' => "mu",
        'ν' => "nu",
        'ξ' | 'Ξ' => "xi",
        'π' => "pi",
        'Π' => "capital pi",
        'ρ' => "rho",
        'σ' => "sigma",
        'Σ' | '∑' => "sum",
        'τ' => "tau",
        'υ' => "upsilon",
        'φ' | 'ϕ' => "phi",
        'Φ' => "capital phi",
        'χ' => "chi",
        'ψ' => "psi",
        'Ψ' => "capital psi",
        'ω' => "omega",
        'Ω' | 'Ω' => "capital omega",
        _ => return None,
    })
}

/// Every relation/operator glyph we know how to speak. Add rows here for more
/// symbols; greek letters are handled separately as letter names.
const SYMBOLS: &[(char, &str)] = &[
    ('=', "is equal to"),
    ('≠', "is not equal to"),
    ('+', "plus"),
    ('−', "minus"),
    ('≃', "is approximately equal to"),
    ('≈', "is approximately equal to"),
    ('±', "plus or minus"),
    ('∓', "minus or plus"),
    ('<', "less than"),
    ('⩽', "less than or equal to"),
    ('≤', "less than or equal to"),
    ('≲', "less than approximately"),
    ('>', "greater than"),
    ('⩾', "greater than or equal to"),
    ('≥', "greater than or equal to"),
    ('≳', "greater than approximately"),
    ('⇒', "implies"),
    ('⇔', "if and only if"),
    ('∈', "belongs to"),
    ('∉', "is not in"),
    ('∝', "is proportional to"),
];

fn symbol(c: char) -> Option<&'static str> {
    SYMBOLS
        .iter()
        .find(|(known, _)| *known == c)
        .map(|(_, speech)| *speech)
}

fn negated(word: &str) -> Option<&'static str> {
    match word {
        "is equal to" => Some("is not equal to"),
        "is approximately equal to" => Some("is not approximately equal to"),
        _ => None,
    }
}

/// `<` and `>` are spoken only next to a number or a single-letter variable;
/// literal angle brackets in prose (and arrows like `->`) stay as they are.
fn in_math(tokens: &[(char, CharBox)], i: usize) -> bool {
    let isolated_var = |j: usize| {
        let c = tokens[j].0;
        if c.is_ascii_digit() {
            return true;
        }
        if !c.is_alphabetic() || c.len_utf8() != 1 {
            return false;
        }
        let before = j
            .checked_sub(1)
            .and_then(|k| tokens.get(k))
            .is_none_or(|(p, _)| p.is_whitespace() || !p.is_alphanumeric());
        let after = tokens
            .get(j + 1)
            .is_none_or(|(n, _)| n.is_whitespace() || !n.is_alphanumeric());
        before && after
    };
    let prev = (0..i).rev().find(|&j| !tokens[j].0.is_whitespace());
    let next = (i + 1..tokens.len()).find(|&j| !tokens[j].0.is_whitespace());
    [prev, next].into_iter().flatten().any(isolated_var)
}

/// Rewrites one page's glyph stream. Only math glyphs are touched; prose is
/// passed through unchanged.
pub fn speak(tokens: &[(char, CharBox)]) -> Vec<(char, CharBox)> {
    let mut out = Spoken::default();
    let mut i = 0;
    let mut negate = false;
    let mut bar_pending = false;
    while i < tokens.len() {
        let (c, b) = tokens[i];
        let pending_negate = negate;
        let pending_bar = bar_pending;
        negate = false;
        bar_pending = false;

        // Combining slash overlay: "̸=" (as well as precomposed "≠").
        if c == '\u{338}' {
            negate = true;
            i += 1;
            continue;
        }
        // Combining macron / overline: "z̄" -> "z bar" where the PDF encodes
        // it as text (some PDFs draw it as a graphic instead).
        if is_accent(c) {
            bar_pending = true;
            i += 1;
            continue;
        }
        // A raised asterisk after a variable: "z∗" -> "z star".
        if c == '∗' || (c == '*' && in_math(tokens, i)) {
            let prev = (0..i).rev().find(|&j| !tokens[j].0.is_whitespace());
            if let Some(j) = prev {
                if tokens[j].0.is_alphanumeric() && (is_sup(tokens[j].1, b) || c == '∗') {
                    out.emit("star", b);
                    i += 1;
                    continue;
                }
            }
        }

        let accent = tokens.get(i + 1).filter(|(n, _)| is_accent(*n));
        if c.is_alphanumeric() && (pending_bar || accent.is_some()) {
            if let Some(word) = greek(c) {
                out.emit(word, b);
            } else {
                out.push(c, b);
            }
            // The rule is its own glyph, so "bar" highlights the bar above the
            // letter instead of repeating the letter's box.
            out.emit("bar", accent.map(|(_, ab)| *ab).unwrap_or(b));
            i += if accent.is_some() { 2 } else { 1 };
            continue;
        }

        // A matched pair of modulus bars: |z| -> "the modulus of z".
        if c == '|' {
            let closing = (i + 1..tokens.len())
                .find(|&j| tokens[j].0 == '|' && (center(tokens[j].1) - center(b)).abs() < 2.0);
            if let Some(j) = closing {
                out.emit("the modulus of ", b);
                for (ic, ib) in speak(&tokens[i + 1..j]) {
                    out.push(ic, ib);
                }
                i = j + 1;
                continue;
            }
        }
        // Radical sign: √a² + b² -> "the square root of a squared plus b squared".
        if c == '√' {
            out.emit("the square root of ", b);
            i += 1;
            continue;
        }

        // A matched pair of norm bars: ∥A∥₂ -> "the two norm of A".
        if c == '∥' {
            let closing = (i + 1..tokens.len())
                .find(|&j| tokens[j].0 == '∥' && (center(tokens[j].1) - center(b)).abs() < 2.0);
            if let Some(j) = closing {
                out.emit("the", b);
                let mut k = j + 1;
                if let Some(next) = tokens.get(k) {
                    if next.0.is_ascii_digit() && is_sub(b, next.1) {
                        out.emit(digit(next.0).unwrap_or(""), b);
                        k += 1;
                    } else if let Some(d) = sub_digit(next.0) {
                        out.emit(d, b);
                        k += 1;
                    }
                }
                out.emit("norm of ", b);
                for (ic, ib) in speak(&tokens[i + 1..j]) {
                    out.push(ic, ib);
                }
                i = k;
                continue;
            }
            out.emit("norm", b);
            i += 1;
            continue;
        }

        if let Some(word) = greek(c) {
            out.emit(word, b);
            // A following drawn-low digit is a subscript: σ₁ -> "sigma sub one".
            if let Some(next) = tokens.get(i + 1) {
                let sub = if next.0.is_ascii_digit() {
                    is_sub(b, next.1).then(|| digit(next.0).unwrap_or(""))
                } else {
                    sub_digit(next.0)
                };
                if let Some(d) = sub {
                    out.emit("sub", b);
                    out.emit(d, b);
                    i += 2;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        if let Some(word) = symbol(c) {
            if (c == '<' || c == '>') && !in_math(tokens, i) {
                out.push(c, b);
                i += 1;
                continue;
            }
            let following_slash = tokens.get(i + 1).is_some_and(|(n, _)| *n == '\u{338}');
            let word = if pending_negate || following_slash {
                negated(word).unwrap_or(word)
            } else {
                word
            };
            out.emit(word, b);
            i += if following_slash { 2 } else { 1 };
            continue;
        }

        if c.is_whitespace() {
            if !out.chars.is_empty() && out.chars.last().is_some_and(|(c, _)| !c.is_whitespace()) {
                out.push(c, b);
            }
            // The rule can be drawn as a glyph before a gap and its variable.
            bar_pending = pending_bar;
            i += 1;
            continue;
        }

        // Only the first digit of a run says the phrase: x₁₀ -> "x sub one zero".
        let continues = tokens[..i]
            .last()
            .is_some_and(|(prev, _)| sub_digit(*prev).is_some() || sup_digit(*prev).is_some());
        if let Some(d) = sub_digit(c) {
            if !continues {
                out.emit("sub", b);
            }
            out.emit(d, b);
            i += 1;
            continue;
        }
        if let Some(d) = sup_digit(c) {
            if continues {
                // "²" and "³" are phrases on their own but digits in a run.
                out.emit(
                    match c {
                        '²' => "two",
                        '³' => "three",
                        _ => d,
                    },
                    b,
                );
            } else {
                out.emit(&power(d), b);
            }
            i += 1;
            continue;
        }
        // A digit drawn high and touching a variable is an exponent: a2 -> "a
        // squared", 10^7 -> "ten to the power of seven". Only the first digit
        // of a multi-digit exponent says the phrase.
        if let Some(s) = sup_base(tokens, i) {
            if is_sup(tokens[s].1, b) {
                // Only another raised digit continues the exponent: this font
                // also puts a zero-height space glyph in between, whose box
                // sits high enough to look superscript.
                let first = !(s + 1..i)
                    .any(|k| tokens[k].0.is_ascii_digit() && is_sup(tokens[s].1, tokens[k].1));
                let word = if first {
                    match c {
                        '2' => "squared".to_string(),
                        '3' => "cubed".to_string(),
                        _ => power(digit(c).unwrap_or("")),
                    }
                } else {
                    digit(c).unwrap_or("").to_string()
                };
                out.emit(&word, b);
                i += 1;
                continue;
            }
        }
        // A glyph drawn small and low on a variable is an index: x_i -> "x sub
        // i", a2 -> "a sub two", and a matrix row a11a12 -> "a sub one one a
        // sub one two".
        if c.is_alphanumeric() {
            if let Some(s) = index_base(tokens, i) {
                if tokens[s].0.is_alphabetic() {
                    if index_fresh(tokens, i) {
                        out.emit("sub", b);
                    }
                    match digit(c) {
                        Some(d) => out.emit(d, b),
                        None => {
                            let mut buf = [0u8; 4];
                            out.emit(c.encode_utf8(&mut buf), b);
                        }
                    }
                    i += 1;
                    continue;
                }
            }
        }

        out.push(c, b);
        i += 1;
    }
    out.chars
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_at(y: f32, h: f32) -> CharBox {
        CharBox::glyph(0, 0.0, y, 1.0, y + h)
    }

    /// A box that advances sideways, for rules that read how far apart two
    /// glyphs are drawn.
    fn box_at_x(left: f32, y: f32, h: f32) -> CharBox {
        CharBox::glyph(0, left, y, left + 6.9, y + h)
    }

    fn box_at_span(left: f32, right: f32, y: f32, h: f32) -> CharBox {
        CharBox::glyph(0, left, y, right, y + h)
    }

    #[test]
    fn norm_pair_becomes_formal_speech() {
        let b = box_at(10.0, 10.0);
        let sub = box_at(10.0, 5.0); // centre 12.5 vs 15.0 -> low and short
        let tokens = [
            ('∥', b),
            ('A', b),
            ('∥', b),
            ('2', sub),
            (' ', b),
            ('=', b),
            ('σ', b),
            ('1', sub),
        ];
        let text: String = speak(&tokens).into_iter().map(|(c, _)| c).collect();
        assert_eq!(text, "the two norm of A is equal to sigma sub one");
    }

    #[test]
    fn prose_is_untouched() {
        let b = box_at(10.0, 10.0);
        let tokens: Vec<(char, CharBox)> = "A normal sentence, with commas."
            .chars()
            .map(|c| (c, b))
            .collect();
        let text: String = speak(&tokens).into_iter().map(|(c, _)| c).collect();
        assert_eq!(text, "A normal sentence, with commas.");
    }

    #[test]
    fn unicode_math_glyphs_are_spoken() {
        let b = box_at(10.0, 10.0);
        let tokens: Vec<(char, CharBox)> = "σ₁ + x² ≈ ∑".chars().map(|c| (c, b)).collect();
        let text: String = speak(&tokens).into_iter().map(|(c, _)| c).collect();
        assert_eq!(
            text,
            "sigma sub one plus x squared is approximately equal to sum"
        );
    }

    #[test]
    fn greek_glyph_variants_are_spoken_as_letters() {
        // pg5-7handbook.pdf draws µ, ϕ, Ξ and Ω from non-Greek Unicode blocks.
        assert_eq!(speak_str("µϕΞΩ∆"), "mu phi xi capital omega capital delta");
    }

    fn speak_str(s: &str) -> String {
        let b = box_at(10.0, 10.0);
        speak(&s.chars().map(|c| (c, b)).collect::<Vec<_>>())
            .into_iter()
            .map(|(c, _)| c)
            .collect()
    }

    fn speak_boxes(tokens: &[(char, CharBox)]) -> String {
        speak(tokens).into_iter().map(|(c, _)| c).collect()
    }

    #[test]
    fn subscript_letters_after_a_variable_are_spoken() {
        // Measured on pg57- mst374-handbook.pdf page 1: bold `x` 7.08pt tall,
        // its italic subscript `i` 5.34pt tall and 0.4pt lower.
        let base = box_at(535.8, 7.1);
        let sub = box_at(536.3, 5.3);
        assert_eq!(speak_boxes(&[('x', base), ('i', sub)]), "x sub i");
        assert_eq!(
            speak_boxes(&[('x', base), ('i', sub), ('j', box_at(536.3, 5.2))]),
            "x sub i j"
        );
        // ŷ_i: the letter, the tilde drawn over it, then the subscript.
        assert_eq!(
            speak_boxes(&[
                ('y', box_at(522.3, 7.1)),
                ('\u{E024}', box_at(531.2, 1.2)),
                ('i', box_at(522.7, 5.3)),
            ]),
            "y bar sub i"
        );
        // Each spoken word keeps the box of the glyph it names, so saying
        // "bar" lights the rule and not the letter again.
        let rule = box_at(531.2, 1.2);
        let out = speak(&[('y', box_at(522.3, 7.1)), ('\u{E024}', rule), ('i', sub)]);
        assert_eq!(
            out.iter()
                .skip_while(|(c, _)| *c != 'b')
                .take(3)
                .map(|(_, b)| b.bottom)
                .collect::<Vec<_>>(),
            [rule.bottom, rule.bottom, rule.bottom]
        );
        assert_eq!(out[0].1.bottom, 522.3);
        // A subscript on a Greek letter keeps working.
        assert_eq!(speak_boxes(&[('σ', base), ('i', sub)]), "sigma sub i");
        // A subscript drawn as a small digit, measured on mst374-handbook.pdf
        // page 8: "a2x2" means a₂x², so the digit is an index, not "a two".
        assert_eq!(
            speak_boxes(&[
                ('a', box_at_x(294.6, 561.4, 10.9)),
                ('2', box_at_x(301.5, 560.5, 8.0)),
                ('x', box_at_x(306.5, 561.4, 10.9)),
            ]),
            "a sub two x"
        );
        // Matrix entries are set apart by positioning only: measured on
        // mst374-handbook.pdf page 21, `a11a12` has no space glyph, and the
        // row read as "a sub one one a two two".
        assert_eq!(
            speak_boxes(&[
                ('a', box_at_span(240.5, 246.3, 308.4, 10.9)),
                ('1', box_at_span(246.3, 250.5, 307.5, 8.0)),
                ('1', box_at_span(250.5, 254.8, 307.5, 8.0)),
                ('a', box_at_span(265.2, 271.0, 308.4, 10.9)),
                ('1', box_at_span(271.0, 275.2, 307.5, 8.0)),
                ('2', box_at_span(275.2, 279.5, 307.5, 8.0)),
            ]),
            "a sub one one a sub one two"
        );
    }

    #[test]
    fn short_letters_inside_prose_words_are_not_subscripts() {
        // Measured on both fixture PDFs: "layer" and "Deep" have x-height
        // glyphs 0.73x the ascender or capital before them, but on the same
        // baseline, so they are not subscripts.
        let layer: Vec<(char, CharBox)> = [
            ('l', 684.91, 9.73),
            ('a', 684.91, 7.11),
            ('y', 684.91, 7.08),
            ('e', 684.91, 7.11),
        ]
        .iter()
        .map(|(c, y, h)| (*c, box_at(*y, *h)))
        .collect();
        let deep: Vec<(char, CharBox)> = [
            ('D', 653.40, 9.65),
            ('e', 653.40, 7.11),
            ('e', 653.40, 7.11),
        ]
        .iter()
        .map(|(c, y, h)| (*c, box_at(*y, *h)))
        .collect();
        assert_eq!(speak_boxes(&layer), "laye");
        assert_eq!(speak_boxes(&deep), "Dee");
    }

    #[test]
    fn every_symbol_in_the_table_is_spoken() {
        // The glyphs supplied as examples, plus the existing relation entries.
        let cases = [
            ('=', "is equal to"),
            ('≃', "is approximately equal to"),
            ('±', "plus or minus"),
            ('∓', "minus or plus"),
            ('<', "less than"), // no adjacent number/variable -> literal
            ('⩽', "less than or equal to"),
            ('≲', "less than approximately"),
            ('>', "greater than"),
            ('⩾', "greater than or equal to"),
            ('≳', "greater than approximately"),
            ('⇒', "implies"),
            ('⇔', "if and only if"),
            ('∈', "belongs to"),
        ];
        for (glyph, speech) in cases {
            let b = box_at(10.0, 10.0);
            let tokens: Vec<(char, CharBox)> = ['a', ' ', glyph, ' ', 'b']
                .into_iter()
                .map(|c| (c, b))
                .collect();
            let text: String = speak(&tokens).into_iter().map(|(c, _)| c).collect();
            assert_eq!(text, format!("a {speech} b"), "glyph {glyph}");
        }
        // With a numeric neighbour, < and > are spoken.
        assert_eq!(speak_str("x < 5"), "x less than 5");
        assert_eq!(speak_str("3 > y"), "3 greater than y");
        // Arrows and angle brackets in prose stay literal.
        assert_eq!(speak_str("use -> here"), "use -> here");
        assert_eq!(speak_str("word < another"), "word < another");
    }

    #[test]
    fn combining_slash_negates_the_base_symbol() {
        assert_eq!(speak_str("a =\u{338} b"), "a is not equal to b");
        assert_eq!(speak_str("a \u{338}= b"), "a is not equal to b");
        assert_eq!(speak_str("a ≠ b"), "a is not equal to b");
    }

    #[test]
    fn multi_digit_unicode_exponents_say_the_phrase_once() {
        assert_eq!(speak_str("a¹⁰"), "a to the power of one zero");
        assert_eq!(speak_str("x₁₀"), "x sub one zero");
        assert_eq!(speak_str("a¹²"), "a to the power of one two");
        // A separate group starts over.
        assert_eq!(speak_str("a¹ b²"), "a to the power of one b squared");
    }

    #[test]
    fn conjugates_are_spoken_as_bar_and_star() {
        let normal = box_at(10.0, 10.0);
        let raised = box_at(14.0, 4.0); // asterisk sits above the z
        let tokens = [('z', normal), ('∗', raised)];
        let text: String = speak(&tokens).into_iter().map(|(c, _)| c).collect();
        assert_eq!(text, "z star");
        assert_eq!(speak_str("z\u{304}"), "z bar");
        assert_eq!(speak_str("\u{304}z"), "z bar");
        assert_eq!(speak_str("σ\u{304}"), "sigma bar");
        assert_eq!(speak_str("\u{304} z"), "z bar");
    }

    #[test]
    fn raised_digits_are_exponents_even_through_a_space() {
        // Measured on pg5-7handbook.pdf page 2: a² is drawn as `a` 6.9pt tall
        // and a 5.3pt `2` raised 6.6pt, touching it, with a zero-width space
        // glyph in between. It was read as "a two".
        let a = box_at_x(191.7, 433.0, 6.9);
        let sq = box_at_x(198.6, 439.6, 5.3);
        assert_eq!(speak_boxes(&[('a', a), (' ', a), ('2', sq)]), "a squared");
        assert_eq!(speak_boxes(&[('a', a), ('2', sq)]), "a squared");
        // ℝ² in the notation table is the same drawing.
        let r = box_at_x(259.4, 106.8, 7.9);
        let sq2 = box_at_x(266.3, 110.8, 5.5);
        assert_eq!(speak_boxes(&[('R', r), (' ', r), ('2', sq2)]), "R squared");
        // A list number on the baseline is still a number.
        let text = box_at_x(291.0, 291.0, 10.9);
        assert_eq!(speak_boxes(&[('p', text), (' ', text), ('2', text)]), "p 2");
        // Other exponents need the phrase: 10^7 is not "ten seven".
        let ten = [
            ('1', box_at_x(0.0, 433.0, 10.9)),
            ('0', box_at_x(6.9, 433.0, 10.9)),
            ('7', box_at_x(13.8, 439.6, 5.3)),
        ];
        assert_eq!(speak_boxes(&ten), "10 to the power of seven");
        // A second raised digit continues the exponent, so it stays a number.
        // Superscript digits are ~3pt wide, measured on pg57- mst374-handbook.pdf.
        let eleven = [
            ('1', box_at_span(0.0, 6.9, 433.0, 10.9)),
            ('1', box_at_span(6.9, 10.0, 439.6, 5.3)),
            ('0', box_at_span(10.0, 13.1, 439.6, 5.3)),
        ];
        assert_eq!(speak_boxes(&eleven), "1 to the power of one zero");
    }

    #[test]
    fn modulus_and_radical_are_spoken() {
        // Boxes mirror the glyphs in the handbook: bars are tall, the radical
        // is tall, and the exponent digits sit raised and touching a and b.
        let space = box_at(273.9, 0.0);
        let tokens = [
            ('|', box_at_x(10.0, 263.4, 18.6)),
            ('z', box_at_x(17.0, 271.8, 6.9)),
            ('|', box_at_x(24.0, 263.4, 18.6)),
            (' ', space),
            ('=', box_at_x(31.0, 271.8, 6.9)),
            ('√', box_at_x(45.0, 272.4, 18.6)),
            ('a', box_at_x(63.0, 271.8, 6.9)),
            ('2', box_at_x(69.9, 277.0, 5.3)),
            (' ', space),
            ('+', box_at_x(77.0, 271.8, 6.9)),
            (' ', space),
            ('b', box_at_x(90.0, 271.8, 6.9)),
            ('2', box_at_x(96.9, 277.0, 5.3)),
        ];
        let text: String = speak(&tokens).into_iter().map(|(c, _)| c).collect();
        assert_eq!(
            text,
            "the modulus of z is equal to the square root of a squared plus b squared"
        );
    }

    #[test]
    fn an_index_must_touch_its_base_and_a_stacked_line_is_not_one() {
        // x²₁: the exponent is printed above the index, in the index's slot,
        // so it is passed through and the speech keeps the printed order.
        assert_eq!(
            speak_boxes(&[
                ('x', box_at_span(234.1, 240.3, 409.7, 10.9)),
                (' ', box_at_span(240.3, 240.3, 412.4, 0.0)),
                ('2', box_at_span(240.3, 244.5, 414.2, 8.0)),
                (' ', box_at_span(244.5, 244.5, 416.2, 0.0)),
                ('1', box_at_span(240.3, 244.5, 407.3, 8.0)),
            ]),
            "x squared sub one"
        );
        // A fraction's denominator (measured on pg5-7handbook.pdf page 1):
        // `c` is drawn under the numerator's `d`, same size, set apart sideways.
        assert_eq!(
            speak_boxes(&[
                ('b', box_at_span(258.4, 264.6, 430.0, 10.9)),
                ('d', box_at_span(264.6, 270.8, 430.0, 10.9)),
                (' ', box_at_span(270.8, 270.8, 432.8, 0.0)),
                ('c', box_at_span(250.0, 256.2, 410.0, 10.9)),
                (' ', box_at_span(256.2, 256.2, 412.8, 0.0)),
                ('2', box_at_span(256.2, 260.4, 414.5, 8.0)),
            ]),
            "bd c squared"
        );
        // Letters of a spaced heading are set apart, so "R e a l" is not
        // "R e a sub l".
        assert_eq!(
            speak_boxes(&[
                ('R', box_at_span(236.7, 242.9, 584.5, 9.7)),
                (' ', box_at_span(242.9, 246.2, 587.3, 0.0)),
                ('e', box_at_span(246.2, 251.0, 584.5, 9.7)),
                (' ', box_at_span(251.0, 254.3, 587.3, 0.0)),
                ('a', box_at_span(254.3, 259.7, 584.5, 9.7)),
                (' ', box_at_span(259.7, 263.0, 587.3, 0.0)),
                ('l', box_at_span(263.0, 266.1, 584.5, 9.7)),
            ]),
            "R e a l"
        );
    }
}
