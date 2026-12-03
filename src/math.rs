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
    center(cur) < center(prev) - 0.8 && height(cur) < height(prev) * 0.75
}

fn is_sup(prev: CharBox, cur: CharBox) -> bool {
    center(cur) > center(prev) + 0.8 && height(cur) < height(prev) * 0.75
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

fn relation(c: char) -> Option<&'static str> {
    Some(match c {
        '=' => "equals",
        '≠' => "is not equal to",
        '≤' => "is less than or equal to",
        '≥' => "is greater than or equal to",
        '≈' => "is approximately equal to",
        '∝' => "is proportional to",
        '∈' => "is in",
        '∉' => "is not in",
        _ => return None,
    })
}

/// Rewrites one page's glyph stream. Only math glyphs are touched; prose is
/// passed through unchanged.
pub fn speak(tokens: &[(char, CharBox)]) -> Vec<(char, CharBox)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let (c, b) = tokens[i];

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

        if let Some(word) = relation(c) {
            emit(&mut out, word, b);
            i += 1;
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
            emit(&mut out, digit(c).unwrap_or(""), b);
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
        assert_eq!(text, "the two norm of A equals sigma sub one");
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
            "sigma sub one + x squared is approximately equal to sum"
        );
    }
}
