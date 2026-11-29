use anyhow::{anyhow, Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use crate::text::{normalized, word_spans};

#[derive(Default)]
struct Lexicon {
    words: HashMap<String, Vec<String>>,
}

impl Lexicon {
    fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Could not read lexicon {}", path.display()))?;
        let mut out = Self::default();
        for line in raw.lines() {
            let mut parts = line.split_whitespace();
            let Some(word) = parts.next() else { continue };
            if word.starts_with('#') || word.contains("||") {
                continue;
            }
            let phones: Vec<String> = parts
                .take_while(|p| !p.contains("||"))
                .map(str::to_owned)
                .collect();
            if !phones.is_empty() {
                out.words.entry(normalized(word)).or_insert(phones);
            }
        }
        Ok(out)
    }

    fn get(&self, word: &str) -> Option<&[String]> {
        self.words.get(&normalized(word)).map(Vec::as_slice)
    }

    fn contains(&self, word: &str) -> bool {
        self.words.contains_key(&normalized(word))
    }
}

impl Phonemizer {
    pub fn knows_mfa(&self, word: &str) -> bool {
        self.mfa.contains(&Self::aligner_key(word))
    }

    /// Mirrors the forced aligner's tokenizer: lowercase, strip edge
    /// punctuation, keep punctuation inside words (`general-enquiries`).
    pub fn aligner_key(word: &str) -> String {
        let lower: String = word.chars().flat_map(char::to_lowercase).collect();
        let start = lower
            .char_indices()
            .find(|(_, c)| c.is_alphanumeric())
            .map_or(lower.len(), |(i, _)| i);
        let end = lower
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_alphanumeric())
            .map_or(start, |(i, c)| i + c.len_utf8());
        lower[start..end].to_string()
    }
}

pub struct Phonemizer {
    kokoro: Lexicon,
    mfa: Lexicon,
    tokens: HashSet<char>,
}

impl Phonemizer {
    pub fn load(kokoro_dir: &Path, mfa_dir: &Path) -> Result<Self> {
        let kokoro = Lexicon::load(&kokoro_dir.join("lexicon-us-en.txt"))?;
        let mfa = Lexicon::load(&mfa_dir.join("lexicon.txt"))?;
        let raw = fs::read_to_string(kokoro_dir.join("tokens.txt"))?;
        let tokens = raw
            .lines()
            .filter_map(|line| line.split_whitespace().next())
            .filter_map(|token| token.chars().next())
            .collect();
        Ok(Self {
            kokoro,
            mfa,
            tokens,
        })
    }

    #[cfg(test)]
    fn from_maps(kokoro: &[(&str, &[&str])], mfa: &[(&str, &[&str])]) -> Self {
        let make = |entries: &[(&str, &[&str])]| {
            let mut lex = Lexicon::default();
            for (word, phones) in entries {
                lex.words.insert(
                    normalized(word),
                    phones.iter().map(|p| p.to_string()).collect(),
                );
            }
            lex
        };
        Self {
            kokoro: make(kokoro),
            mfa: make(mfa),
            tokens: HashSet::new(),
        }
    }

    /// Words from the lexicon (or lexicon-backed fallbacks) that pronounce `word`.
    /// No skipped tokens: every alphanumeric run becomes speech.
    pub fn subwords(&self, word: &str) -> Vec<String> {
        let key = normalized(word);
        if self.kokoro.contains(&key) {
            return vec![key];
        }
        let mut out = Vec::new();
        for part in alnum_runs(word) {
            self.expand_part(&part, &mut out);
        }
        out
    }

    /// Lexicon words spoken for each sentence word, paired with that word's
    /// index. Kokoro synthesis and forced alignment use this same vocabulary.
    pub fn spoken_words(&self, sentence: &str) -> Vec<(String, usize)> {
        word_spans(sentence)
            .iter()
            .enumerate()
            .flat_map(|(index, span)| {
                self.subwords(&span.text)
                    .into_iter()
                    .map(move |word| (word, index))
            })
            .collect()
    }

    fn expand_part(&self, part: &str, out: &mut Vec<String>) {
        let key = normalized(part);
        if key.is_empty() {
            return;
        }
        if key.chars().all(|c| c.is_ascii_digit()) {
            out.extend(number_words(&key).into_iter().map(str::to_owned));
            return;
        }
        if self.kokoro.contains(&key) {
            out.push(key);
            return;
        }
        let mut run = String::new();
        let mut flush = |run: &mut String| {
            if run.is_empty() {
                return;
            }
            if run.chars().all(|c| c.is_ascii_digit()) {
                out.extend(number_words(run).into_iter().map(str::to_owned));
            } else {
                for ch in run.chars() {
                    let letter = ch.to_lowercase().to_string();
                    if self.kokoro.contains(&letter) {
                        out.push(letter);
                    }
                }
            }
            run.clear();
        };
        for ch in part.chars() {
            let is_digit = ch.is_ascii_digit();
            if !run.is_empty() && run.chars().next().is_some_and(|c| c.is_ascii_digit()) != is_digit
            {
                flush(&mut run);
            }
            run.push(ch);
        }
        flush(&mut run);
    }

    fn append(&self, text: &mut String, phones: &[String]) {
        for phone in phones {
            for ch in phone.chars() {
                if self.tokens.is_empty() || self.tokens.contains(&ch) {
                    text.push(ch);
                }
            }
        }
    }

    pub fn phonemes(&self, sentence: &str) -> Vec<i32> {
        let mut out = String::new();
        let mut word = String::new();
        let flush = |word: &mut String, out: &mut String, this: &Self| {
            if word.is_empty() {
                return;
            }
            for sub in this.subwords(word) {
                if let Some(phones) = this.kokoro.get(&sub) {
                    this.append(out, phones);
                }
            }
            word.clear();
        };
        for ch in sentence.chars() {
            if ch.is_alphanumeric() || ((ch == '\'' || ch == '-') && !word.is_empty()) {
                word.push(ch);
            } else {
                flush(&mut word, &mut out, self);
                if self.tokens.contains(&ch) {
                    out.push(ch);
                }
            }
        }
        flush(&mut word, &mut out, self);
        out.chars().map(|c| c as i32).collect()
    }

    fn mfa_phones(&self, word: &str) -> Vec<String> {
        if let Some(phones) = self.mfa.get(word) {
            return phones.to_vec();
        }
        let mut out = Vec::new();
        for sub in self.subwords(&normalized(word)) {
            if let Some(phones) = self.mfa.get(&sub) {
                out.extend_from_slice(phones);
            } else {
                for ch in sub.chars() {
                    if let Some(phones) = self.mfa.get(&ch.to_string()) {
                        out.extend_from_slice(phones);
                    }
                }
            }
        }
        out
    }

    /// Writes a copy of the base aligner lexicon plus a pronunciation for every
    /// word the base lexicon does not know, so alignment never falls back to `spn`.
    pub fn augment_mfa_lexicon(&self, base: &Path, out: &Path, words: &[String]) -> Result<()> {
        let raw = fs::read_to_string(base)
            .with_context(|| format!("Could not read lexicon {}", base.display()))?;
        let mut seen: HashSet<String> = raw
            .lines()
            .filter_map(|line| line.split_whitespace().next())
            .map(Self::aligner_key)
            .collect();
        fs::copy(base, out)?;
        let mut file = OpenOptions::new().append(true).open(out)?;
        for word in words {
            let key = Self::aligner_key(word);
            if key.is_empty() || !seen.insert(key.clone()) {
                continue;
            }
            let phones = self.mfa_phones(&key);
            if phones.is_empty() {
                return Err(anyhow!("No fallback pronunciation for {key}"));
            }
            writeln!(file, "{} {}", key, phones.join(" "))?;
        }
        Ok(())
    }
}

fn alnum_runs(word: &str) -> Vec<String> {
    let mut runs = Vec::new();
    let mut current = String::new();
    for ch in word.chars() {
        if ch.is_alphanumeric() {
            current.push(ch);
        } else if !current.is_empty() {
            runs.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        runs.push(current);
    }
    runs
}

fn number_words(digits: &str) -> Vec<&'static str> {
    let groups: Vec<&str> = digits
        .as_bytes()
        .rchunks(3)
        .map(|g| std::str::from_utf8(g).unwrap())
        .rev()
        .collect();
    let scales = ["", "thousand", "million", "billion", "trillion"];
    let mut out = Vec::new();
    for (i, group) in groups.iter().enumerate() {
        let n: u32 = group.parse().unwrap_or(0);
        if n == 0 {
            continue;
        }
        let scale = scales[groups.len() - 1 - i];
        if !out.is_empty() && !scale.is_empty() && n < 100 {
            out.push("and");
        }
        append_group(n, &mut out);
        if !scale.is_empty() {
            out.push(scale);
        }
    }
    if out.is_empty() {
        out.push("zero");
    }
    out
}

fn append_group(n: u32, out: &mut Vec<&'static str>) {
    const UNITS: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    if n >= 100 {
        out.push(UNITS[(n / 100) as usize]);
        out.push("hundred");
        let rest = n % 100;
        if rest > 0 {
            out.push("and");
            append_group(rest, out);
        }
    } else if n >= 20 {
        out.push(TENS[(n / 10) as usize]);
        if n % 10 > 0 {
            out.push(UNITS[(n % 10) as usize]);
        }
    } else {
        out.push(UNITS[n as usize]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spells_oov_words_with_lexicon_words() {
        let p = Phonemizer::from_maps(
            &[
                ("m", &["ˈ", "ɛ", "m"]),
                ("s", &["ˈ", "ɛ", "s"]),
                ("t", &["t", "ˈ", "i"]),
                ("three", &["θ", "ɹ", "ˈ", "i"]),
                ("hundred", &["h", "ˈ", "ʌ", "n", "d", "ɹ", "ə", "d"]),
                ("seventy", &["s", "ˈ", "ɛ", "v", "ə", "n", "t", "i"]),
                ("four", &["f", "ˈ", "ɔ", "ɹ"]),
            ],
            &[],
        );
        assert_eq!(
            p.subwords("MST374"),
            ["m", "s", "t", "three", "hundred", "and", "seventy", "four"]
        );
        assert!(!p.phonemes("MST374").is_empty());
    }

    #[test]
    fn aligner_keys_keep_internal_punctuation() {
        assert_eq!(Phonemizer::aligner_key("(tel."), "tel");
        assert_eq!(Phonemizer::aligner_key("+44"), "44");
        assert_eq!(
            Phonemizer::aligner_key("general-enquiries"),
            "general-enquiries"
        );
        assert_eq!(Phonemizer::aligner_key("open.ac.uk"), "open.ac.uk");
    }

    #[test]
    fn numbers_are_read_aloud() {
        assert_eq!(
            number_words("197"),
            ["one", "hundred", "and", "ninety", "seven"]
        );
        assert_eq!(number_words("2024"), ["two", "thousand", "twenty", "four"]);
        assert_eq!(number_words("0"), ["zero"]);
    }
}
