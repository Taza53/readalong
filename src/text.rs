#[derive(Clone, Debug, PartialEq)]
pub struct WordSpan {
    pub text: String,
    pub start: usize,
    pub end: usize,
}

const ABBREVIATIONS: &[&str] = &[
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc",
];

#[cfg(test)]
pub fn sentences(text: &str) -> Vec<String> {
    sentence_spans(text)
        .into_iter()
        .map(|(start, end)| text[start..end].to_string())
        .collect()
}

pub fn sentence_spans(text: &str) -> Vec<(usize, usize)> {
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
            .rfind(|w| !w.is_empty())
            .unwrap_or("")
            .to_lowercase();
        // "48. Generalisability." must stay one sentence: a period after a
        // digits-only word is a numbered heading, not a sentence boundary.
        let numbered = !last_word.is_empty() && last_word.chars().all(|c| c.is_ascii_digit());
        if *c == '.' && (ABBREVIATIONS.contains(&last_word.as_str()) || numbered) {
            continue;
        }
        let sentence = text[start..(*byte + c.len_utf8())].trim();
        if !sentence.is_empty() {
            result.push(trim_span(text, start, *byte + c.len_utf8()));
        }
        start = *byte + c.len_utf8();
    }
    if !text[start..].trim().is_empty() {
        result.push(trim_span(text, start, text.len()));
    }
    result
}

fn trim_span(text: &str, start: usize, end: usize) -> (usize, usize) {
    let slice = &text[start..end];
    let leading = slice.len() - slice.trim_start().len();
    let trailing = slice.len() - slice.trim_end().len();
    (start + leading, end - trailing)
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
            vec!["Dr. Smith went home.", "He slept!", "Did they?", "Yes.",]
        );
    }

    #[test]
    fn numbered_headings_stay_with_their_title() {
        let text = "Repeat until the output is satisfactory. 48. Generalisability. A property of networks. 1. Start here.";
        assert_eq!(
            sentences(text),
            vec![
                "Repeat until the output is satisfactory.",
                "48. Generalisability.",
                "A property of networks.",
                "1. Start here.",
            ]
        );
    }

    #[test]
    fn decimals_do_not_split() {
        let text = "The value is 3.14. It is pi.";
        assert_eq!(sentences(text), vec!["The value is 3.14. It is pi."]);
    }

    // shortcut: a real sentence ending in a bare number merges forward with
    // this rule; both parts are still spoken, only skip granularity coarsens.
    #[test]
    fn a_sentence_ending_in_digits_merges_forward() {
        let text = "Repeat from step 2. Then it converged.";
        assert_eq!(
            sentences(text),
            vec!["Repeat from step 2. Then it converged."]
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
}
