use anyhow::{anyhow, Result};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct WordSpan {
    pub text: String,
    pub start: usize,
    pub end: usize,
}

pub fn extract_text(path: &Path) -> Result<String> {
    let raw = pdf_extract::extract_text(path).map_err(|e| anyhow!("PDF extraction failed: {e}"))?;
    Ok(normalize_whitespace(&raw))
}

fn normalize_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pending_space = false;
    for c in s.chars() {
        if c.is_whitespace() || c == '\u{000c}' {
            pending_space = !out.is_empty();
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(c);
        }
    }
    out
}

const ABBREVIATIONS: &[&str] = &["dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc"];

pub fn sentences(text: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut start = 0;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for (i, (byte, c)) in chars.iter().enumerate() {
        if !matches!(c, '.' | '!' | '?') {
            continue;
        }
        let next_space = chars
            .get(i + 1)
            .map(|(_, c)| c.is_whitespace())
            .unwrap_or(true);
        if !next_space {
            continue;
        }
        let before = &text[start..*byte];
        let last_word = before
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .next_back()
            .unwrap_or("")
            .to_lowercase();
        if *c == '.' && ABBREVIATIONS.contains(&last_word.as_str()) {
            continue;
        }
        let sentence = text[start..(*byte + c.len_utf8())].trim();
        if !sentence.is_empty() {
            result.push(sentence.to_string());
        }
        start = *byte + c.len_utf8();
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        result.push(tail.to_string());
    }
    result
}

pub fn word_spans(sentence: &str) -> Vec<WordSpan> {
    let mut words = Vec::new();
    let mut current: Option<(usize, usize)> = None;
    for (i, c) in sentence.char_indices() {
        let is_word = c.is_alphanumeric();
        let is_glue = matches!(c, '\'' | '-') && current.is_some();
        if is_word || is_glue {
            match &mut current {
                Some((_, end)) => *end = i + c.len_utf8(),
                None => current = Some((i, i + c.len_utf8())),
            }
        } else if let Some((start, end)) = current.take() {
            words.push(WordSpan {
                text: sentence[start..end].to_string(),
                start,
                end,
            });
        }
    }
    if let Some((start, end)) = current {
        words.push(WordSpan {
            text: sentence[start..end].to_string(),
            start,
            end,
        });
    }
    words
}

pub fn normalized(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences_without_breaking_titles() {
        let text = "Dr. Smith went home. He slept! Did they? Yes.";
        assert_eq!(
            sentences(text),
            vec![
                "Dr. Smith went home.",
                "He slept!",
                "Did they?",
                "Yes.",
            ]
        );
    }

    #[test]
    fn word_spans_keep_byte_offsets() {
        let words = word_spans("Hello, don't stop.");
        assert_eq!(
            words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
            vec!["Hello", "don't", "stop"]
        );
        assert_eq!(&"Hello, don't stop."[words[2].start..words[2].end], "stop");
    }

    #[test]
    fn no_text_is_empty() {
        assert!(extract_text(Path::new("/no/such/file.pdf")).is_err());
    }
}
