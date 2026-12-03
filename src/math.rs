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

fn emit(out: &mut Vec<(char, CharBox)>, word: &str, b: CharBox) {
    if !out.is_empty() && !word.is_empty() && out.last().is_some_and(|(c, _)| !c.is_whitespace()) {
        out.push((' ', b));
    }
    for c in word.chars() {
        out.push((c, b));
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
        'Δ' => "capital delta",
        'ε' => "epsilon",
        'ζ' => "zeta",
        'η' => "eta",
        'θ' => "theta",
        'ι' => "iota",
        'κ' => "kappa",
        'λ' => "lambda",
        'Λ' => "capital lambda",
        'μ' => "mu",
        'ν' => "nu",
        'ξ' => "xi",
        'π' => "pi",
        'Π' => "capital pi",
        'ρ' => "rho",
        'σ' => "sigma",
        'Σ' | '∑' => "sum",
        'τ' => "tau",
        'υ' => "upsilon",
        'φ' => "phi",
        'Φ' => "capital phi",
        'χ' => "chi",
        'ψ' => "psi",
        'Ψ' => "capital psi",
        'ω' => "omega",
        'Ω' => "capital omega",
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
    let mut out = Vec::new();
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
        if matches!(c, '\u{304}' | '\u{305}' | '\u{AF}') {
            bar_pending = true;
            i += 1;
            continue;
        }
        // A raised asterisk after a variable: "z∗" -> "z star".
        if c == '∗' || (c == '*' && in_math(tokens, i)) {
            let prev = (0..i).rev().find(|&j| !tokens[j].0.is_whitespace());
            if let Some(j) = prev {
                if tokens[j].0.is_alphanumeric() && (is_sup(tokens[j].1, b) || c == '∗') {
                    emit(&mut out, "star", b);
                    i += 1;
                    continue;
                }
            }
        }

        if c.is_alphanumeric()
            && (pending_bar
                || tokens
                    .get(i + 1)
                    .is_some_and(|(n, _)| matches!(n, '\u{304}' | '\u{305}' | '\u{AF}')))
        {
            out.push((c, b));
            emit(&mut out, "bar", b);
            let following = tokens
                .get(i + 1)
                .is_some_and(|(n, _)| matches!(n, '\u{304}' | '\u{305}' | '\u{AF}'));
            i += if following { 2 } else { 1 };
            continue;
        }

        // A matched pair of modulus bars: |z| -> "the modulus of z".
        if c == '|' {
            let closing = (i + 1..tokens.len())
                .find(|&j| tokens[j].0 == '|' && (center(tokens[j].1) - center(b)).abs() < 2.0);
            if let Some(j) = closing {
                emit(&mut out, "the modulus of ", b);
                for (ic, ib) in speak(&tokens[i + 1..j]) {
                    out.push((ic, ib));
                }
                i = j + 1;
                continue;
            }
        }
        // Radical sign: √a² + b² -> "the square root of a squared plus b squared".
        if c == '√' {
            emit(&mut out, "the square root of ", b);
            i += 1;
            continue;
        }

        // A matched pair of norm bars: ∥A∥₂ -> "the two norm of A".
        if c == '∥' {
            let closing = (i + 1..tokens.len())
                .find(|&j| tokens[j].0 == '∥' && (center(tokens[j].1) - center(b)).abs() < 2.0);
            if let Some(j) = closing {
                emit(&mut out, "the", b);
                let mut k = j + 1;
                if let Some(next) = tokens.get(k) {
                    if next.0.is_ascii_digit() && is_sub(b, next.1) {
                        emit(&mut out, digit(next.0).unwrap_or(""), b);
                        k += 1;
                    } else if let Some(d) = sub_digit(next.0) {
                        emit(&mut out, d, b);
                        k += 1;
                    }
                }
                emit(&mut out, "norm of ", b);
                for (ic, ib) in speak(&tokens[i + 1..j]) {
                    out.push((ic, ib));
                }
                i = k;
                continue;
            }
            emit(&mut out, "norm", b);
            i += 1;
            continue;
        }

        if let Some(word) = greek(c) {
            emit(&mut out, word, b);
            // A following drawn-low digit is a subscript: σ₁ -> "sigma sub one".
            if let Some(next) = tokens.get(i + 1) {
                let sub = if next.0.is_ascii_digit() {
                    is_sub(b, next.1).then(|| digit(next.0).unwrap_or(""))
                } else {
                    sub_digit(next.0)
                };
                if let Some(d) = sub {
                    emit(&mut out, "sub", b);
                    emit(&mut out, d, b);
                    i += 2;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        if let Some(word) = symbol(c) {
            if (c == '<' || c == '>') && !in_math(tokens, i) {
                out.push((c, b));
                i += 1;
                continue;
            }
            let following_slash = tokens.get(i + 1).is_some_and(|(n, _)| *n == '\u{338}');
            let word = if pending_negate || following_slash {
                negated(word).unwrap_or(word)
            } else {
                word
            };
            emit(&mut out, word, b);
            i += if following_slash { 2 } else { 1 };
            continue;
        }

        if c.is_whitespace() {
            if !out.is_empty() && out.last().is_some_and(|(c, _)| !c.is_whitespace()) {
                out.push((c, b));
            }
            i += 1;
            continue;
        }

        if let Some(d) = sub_digit(c) {
            emit(&mut out, "sub", b);
            emit(&mut out, d, b);
            i += 1;
            continue;
        }
        if let Some(d) = sup_digit(c) {
            emit(&mut out, d, b);
            i += 1;
            continue;
        }
        // A drawn-high digit after a letter is an exponent: x² -> "x squared".
        if c.is_ascii_digit()
            && i > 0
            && tokens[i - 1].0.is_alphanumeric()
            && is_sup(tokens[i - 1].1, b)
        {
            let word = match c {
                '2' => "squared",
                '3' => "cubed",
                _ => digit(c).unwrap_or(""),
            };
            emit(&mut out, word, b);
            i += 1;
            continue;
        }
        // This font's private-use math glyph (an input/output variable).
        if c == '\u{E024}' {
            emit(&mut out, "y", b);
            i += 1;
            continue;
        }

        out.push((c, b));
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_at(y: f32, h: f32) -> CharBox {
        CharBox {
            page: 0,
            left: 0.0,
            bottom: y,
            right: 1.0,
            top: y + h,
        }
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

    fn speak_str(s: &str) -> String {
        let b = box_at(10.0, 10.0);
        speak(&s.chars().map(|c| (c, b)).collect::<Vec<_>>())
            .into_iter()
            .map(|(c, _)| c)
            .collect()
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
    fn conjugates_are_spoken_as_bar_and_star() {
        let normal = box_at(10.0, 10.0);
        let raised = box_at(14.0, 4.0); // asterisk sits above the z
        let tokens = [('z', normal), ('∗', raised)];
        let text: String = speak(&tokens).into_iter().map(|(c, _)| c).collect();
        assert_eq!(text, "z star");
        assert_eq!(speak_str("z\u{304}"), "z bar");
        assert_eq!(speak_str("\u{304}z"), "z bar");
    }

    #[test]
    fn modulus_and_radical_are_spoken() {
        // Boxes mirror the glyphs in the handbook: bars are tall, the radical
        // is tall, and the exponent digits sit raised above a and b.
        let letter = box_at(271.8, 6.9);
        let bar = box_at(263.4, 18.6);
        let radical = box_at(272.4, 18.6);
        let exponent = box_at(277.0, 5.3);
        let space = box_at(273.9, 0.0);
        let tokens = [
            ('|', bar),
            ('z', letter),
            ('|', bar),
            (' ', space),
            ('=', letter),
            ('√', radical),
            ('a', letter),
            ('2', exponent),
            (' ', space),
            ('+', letter),
            (' ', space),
            ('b', letter),
            ('2', exponent),
        ];
        let text: String = speak(&tokens).into_iter().map(|(c, _)| c).collect();
        assert_eq!(
            text,
            "the modulus of z is equal to the square root of a squared plus b squared"
        );
    }
}
