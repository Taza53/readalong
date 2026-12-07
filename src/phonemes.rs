use anyhow::{Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::text::{normalized, word_spans};

#[derive(Default)]
struct Lexicon {
    words: HashMap<String, Vec<String>>,
    phones: HashSet<String>,
}

impl Lexicon {
    fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Could not read lexicon {}", path.display()))?;
        let mut out = Self::default();
        for line in raw.lines() {
            if line.starts_with('#') {
                continue;
            }
            // Kokoro's own en-US lexicon separates word and phones with "||",
            // the multi-lang one uses a plain space.
            let (word, rest) = match line.split_once("||") {
                Some(found) => found,
                None => match line.split_once(char::is_whitespace) {
                    Some(found) => found,
                    None => continue,
                },
            };
            // Phrase entries ("a lot") are skipped: asking for one word and
            // getting the next one as its phones mispronounces it.
            let word = word.trim();
            if word.is_empty() || word.contains(char::is_whitespace) {
                continue;
            }
            let phones: Vec<String> = rest.split_whitespace().map(str::to_owned).collect();
            if phones.is_empty() {
                continue;
            }
            out.phones.extend(phones.iter().cloned());
            out.words.entry(normalized(word)).or_insert(phones);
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

#[derive(Clone, Debug, Default, PartialEq)]
struct Pronunciation {
    kokoro: Vec<String>,
    mfa: Vec<String>,
}

/// The v1.0 en-US lexicon reads "xi" as the Roman numeral XI ("Roman eleven").
/// Patch it to the Greek letter's pronunciation, which the aligner lexicon
/// already has, so synthesis and word timing agree.
fn correct_kokoro_lexicon(kokoro: &mut Lexicon, scheme: Scheme) {
    if scheme == Scheme::KokoroV1_0 {
        kokoro.words.insert(
            "xi".into(),
            ["ɛ", "k", "s", "a", "ɪ"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
        );
    }
}

/// Which Kokoro model the phoneme stream is built for. The v1.0 ONNX model was
/// trained on espeak-ng IPA and Kokoro's own en-US lexicon (`ɚ`, `ː`, `aʊ` as
/// two phones); the multi-lang model uses its own scheme (`əɹ`, no length
/// marks, `W` for aʊ). Feeding one scheme to the other model mispronounces
/// every rhotic schwa, long vowel and diphthong.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    KokoroV1_0,
    MultiLang,
}

pub struct Phonemizer {
    kokoro: Lexicon,
    mfa: Lexicon,
    tokens: HashSet<char>,
    cache: HashMap<String, Pronunciation>,
    espeak: bool,
    scheme: Scheme,
}

/// The v1.0 model's vocabulary lives in its Hugging Face tokenizer.json rather
/// than a tokens.txt file.
fn v1_0_vocab(path: &Path) -> Result<HashSet<char>> {
    let raw =
        fs::read_to_string(path).with_context(|| format!("Could not read {}", path.display()))?;
    let json: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("Could not parse {}", path.display()))?;
    let vocab = json["model"]["vocab"]
        .as_object()
        .context("tokenizer.json has no model.vocab")?;
    Ok(vocab
        .keys()
        .filter_map(|token| token.chars().next())
        .collect())
}

/// The token can itself be a space (its line reads "  16"), so cut at the
/// last space rather than the first whitespace run, or every word boundary
/// would be dropped from the phoneme stream.
fn token_chars(raw: &str) -> HashSet<char> {
    raw.lines()
        .filter_map(|line| {
            line.rsplit_once(' ')
                .and_then(|(token, _)| token.chars().next())
        })
        .collect()
}

impl Phonemizer {
    pub fn load(data_dir: &Path, mfa_dir: &Path, scheme: Scheme) -> Result<Self> {
        let (lexicon, tokens) = match scheme {
            Scheme::KokoroV1_0 => (
                data_dir.join("lexicon-en-us.txt"),
                v1_0_vocab(&data_dir.join("kokoro-v1_0-onnx/tokenizer.json"))?,
            ),
            Scheme::MultiLang => {
                let kokoro = data_dir.join("kokoro-multi-lang-v1_1");
                let raw = fs::read_to_string(kokoro.join("tokens.txt")).with_context(|| {
                    format!("Could not read {}", kokoro.join("tokens.txt").display())
                })?;
                (kokoro.join("lexicon-us-en.txt"), token_chars(&raw))
            }
        };
        let mut kokoro = Lexicon::load(&lexicon)?;
        correct_kokoro_lexicon(&mut kokoro, scheme);
        let mfa = Lexicon::load(&mfa_dir.join("lexicon.txt"))?;
        let espeak = Command::new("espeak-ng")
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success());
        Ok(Self {
            kokoro,
            mfa,
            tokens,
            cache: HashMap::new(),
            espeak,
            scheme,
        })
    }

    #[cfg(test)]
    fn from_maps(kokoro: &[(&str, &[&str])], mfa: &[(&str, &[&str])]) -> Self {
        let make = |entries: &[(&str, &[&str])]| {
            let mut lex = Lexicon::default();
            for (word, phones) in entries {
                let phones: Vec<String> = phones.iter().map(|p| p.to_string()).collect();
                lex.phones.extend(phones.iter().cloned());
                lex.words.insert(normalized(word), phones);
            }
            lex
        };
        Self {
            kokoro: make(kokoro),
            mfa: make(mfa),
            tokens: HashSet::new(),
            cache: HashMap::new(),
            espeak: false,
            scheme: Scheme::MultiLang,
        }
    }

    pub fn knows_kokoro(&self, word: &str) -> bool {
        self.kokoro.contains(&normalized(word))
    }

    /// A word the TTS reads as a letter name ("y" -> "why"), which is the one
    /// class of pronunciation no English lexicon gets right in both accents.
    pub fn is_letter_word(word: &str) -> bool {
        let key = normalized(word);
        key.chars().count() == 1 && key.chars().next().is_some_and(|c| c.is_alphabetic())
    }

    /// The phones the forced aligner should look for in `word`'s audio. For a
    /// letter that is the pronunciation the voice actually synthesises: the MFA
    /// lexicon names letters the British way (`y i` for "ee", `z z ɛ d`), so a
    /// symbol like ŷ_i aligned to a slice of "ee" instead of the "why" spoken.
    pub fn aligner_phones(&mut self, word: &str) -> Vec<String> {
        let key = normalized(word);
        if Self::is_letter_word(&key) {
            let ipa = self.pronunciation(&key).kokoro.join("");
            let phones = mfa_ipa_phones(&ipa, &self.mfa.phones);
            if !phones.is_empty() {
                return phones;
            }
        }
        self.pronunciation(&key).mfa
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

    /// One pronunciation feeds both Kokoro synthesis and the aligner lexicon,
    /// so every spoken word maps back to the same PDF word.
    fn pronunciation(&mut self, word: &str) -> Pronunciation {
        let key = normalized(word);
        if key.is_empty() {
            return Pronunciation::default();
        }
        // Keyed by the raw word: the result depends on its hyphens, not only on
        // the normalized form ("well-known" and "wellknown" differ).
        if let Some(found) = self.cache.get(word) {
            return found.clone();
        }

        let digits = ascii_digits(&key);
        let decimal = decimal_words(word);
        let espeak = (digits.is_none() && decimal.is_none() && !self.kokoro.contains(&key))
            .then(|| self.espeak_pronunciation(&key))
            .flatten();
        let mut out = if let Some(words) = &decimal {
            self.lexicon_pronunciation(words)
        } else if let Some(digits) = &digits {
            let words = number_words(digits)
                .into_iter()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            self.lexicon_pronunciation(&words)
        } else if self.kokoro.contains(&key) {
            self.lexicon_pronunciation(std::slice::from_ref(&key))
        } else {
            espeak
                .clone()
                .unwrap_or_else(|| self.lexicon_pronunciation(&self.subwords(word)))
        };
        if out.kokoro.is_empty() {
            out.kokoro = espeak
                .as_ref()
                .map(|p| p.kokoro.clone())
                .unwrap_or_else(|| self.lexicon_pronunciation(&self.subwords(word)).kokoro);
        }
        if out.mfa.is_empty() {
            out.mfa = espeak
                .map(|p| p.mfa)
                .unwrap_or_else(|| self.mfa_phones(word));
        }

        self.cache.insert(word.to_string(), out.clone());
        out
    }

    fn lexicon_pronunciation(&self, words: &[String]) -> Pronunciation {
        let mut kokoro = Vec::new();
        let mut mfa = Vec::new();
        for word in words {
            if let Some(phones) = self.kokoro.get(word) {
                kokoro.extend_from_slice(phones);
            }
            mfa.extend(self.mfa_phones(word));
        }
        Pronunciation { kokoro, mfa }
    }

    fn espeak_pronunciation(&self, word: &str) -> Option<Pronunciation> {
        if !self.espeak {
            return None;
        }
        let output = Command::new("espeak-ng")
            .args(["-v", "en-us", "-q", "--ipa", word])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let ipa = String::from_utf8_lossy(&output.stdout);
        let out = Pronunciation {
            kokoro: kokoro_ipa_phones(&ipa, &self.tokens, self.scheme),
            mfa: mfa_ipa_phones(&ipa, &self.mfa.phones),
        };
        if out.kokoro.is_empty() || out.mfa.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    /// Words from the lexicon (or lexicon-backed fallbacks) that pronounce `word`.
    /// This is the fallback when espeak-ng is unavailable.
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

    /// Spoken labels paired with the displayed word they came from. Digits are
    /// expanded because the aligner tokenizes numbers before lexicon lookup.
    pub fn spoken_words(&self, sentence: &str) -> Vec<(String, usize)> {
        word_spans(sentence)
            .iter()
            .enumerate()
            .flat_map(|(index, span)| {
                let key = normalized(&span.text);
                if let Some(words) = decimal_words(&span.text) {
                    words
                        .into_iter()
                        .map(|word| (word, index))
                        .collect::<Vec<_>>()
                } else if let Some(digits) = ascii_digits(&key) {
                    number_words(&digits)
                        .into_iter()
                        .map(|word| (word.to_owned(), index))
                        .collect::<Vec<_>>()
                } else {
                    vec![(Self::aligner_key(&span.text), index)]
                }
            })
            .collect()
    }

    fn expand_part(&self, part: &str, out: &mut Vec<String>) {
        let key = normalized(part);
        if key.is_empty() {
            return;
        }
        if let Some(digits) = ascii_digits(&key) {
            out.extend(number_words(&digits).into_iter().map(str::to_owned));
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
            if let Some(digits) = ascii_digits(run) {
                out.extend(number_words(&digits).into_iter().map(str::to_owned));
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
            let is_digit = digit_value(ch).is_some();
            if !run.is_empty() && run.chars().next().is_some_and(|c| digit_value(c).is_some()) != is_digit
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

    fn flush_word(&mut self, word: &mut String, out: &mut String) {
        if word.is_empty() {
            return;
        }
        let pronunciation = self.pronunciation(word);
        self.append(out, &pronunciation.kokoro);
        word.clear();
    }

    pub fn phonemes(&mut self, sentence: &str) -> Vec<i32> {
        let mut out = String::new();
        let mut last = 0;
        // Same word boundaries as highlighting, so what is spoken and what is
        // highlighted can never disagree.
        for span in word_spans(sentence) {
            for ch in sentence[last..span.start].chars() {
                if self.tokens.contains(&ch) {
                    out.push(ch);
                }
            }
            let mut word = span.text;
            self.flush_word(&mut word, &mut out);
            last = span.end;
        }
        for ch in sentence[last..].chars() {
            if self.tokens.contains(&ch) {
                out.push(ch);
            }
        }
        out.chars().map(|c| c as i32).collect()
    }

    fn mfa_phones(&self, word: &str) -> Vec<String> {
        if let Some(phones) = self.mfa.get(word) {
            return phones.to_vec();
        }
        let mut out = Vec::new();
        for sub in self.subwords(word) {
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

    /// Rewrites the base aligner lexicon with one espeak-backed pronunciation
    /// for every word Kokoro's lexicon does not know. Replacing existing entries
    /// matters: the base lexicon can contain a word with bad IPA that alignment
    /// would otherwise keep using.
    pub fn augment_mfa_lexicon(&mut self, base: &Path, out: &Path, words: &[String]) -> Result<()> {
        let raw = fs::read_to_string(base)
            .with_context(|| format!("Could not read lexicon {}", base.display()))?;
        let mut seen = HashSet::new();
        let mut overrides = Vec::new();
        for word in words {
            let key = Self::aligner_key(word);
            if key.is_empty() || !seen.insert(key.clone()) {
                continue;
            }
            let phones = self.aligner_phones(&key);
            if phones.is_empty() {
                // One unphoneable glyph must not cost the whole document its audio.
                eprintln!("No pronunciation for {key}; leaving its lexicon entry unchanged");
                continue;
            }
            overrides.push((key, phones));
        }

        let replaced: HashSet<String> = overrides.iter().map(|(key, _)| key.clone()).collect();
        let mut text = String::new();
        use std::fmt::Write as _;
        for line in raw.lines() {
            let key = Self::aligner_key(line.split_whitespace().next().unwrap_or_default());
            if !replaced.contains(&key) {
                writeln!(text, "{line}")?;
            }
        }
        for (key, phones) in overrides {
            writeln!(text, "{} {}", key, phones.join(" "))?;
        }
        crate::voice::write_atomic(out, text.as_bytes())
            .with_context(|| format!("Could not write lexicon {}", out.display()))
    }
}

fn kokoro_ipa_phones(ipa: &str, tokens: &HashSet<char>, scheme: Scheme) -> Vec<String> {
    let chars: Vec<char> = ipa.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        let next = chars.get(i + 1).copied();
        let mapped: String = match (ch, next) {
            // Only the multi-lang model spells affricates as one phone.
            ('d', Some('ʒ')) if scheme == Scheme::MultiLang => {
                i += 1;
                "ʤ".into()
            }
            ('t', Some('ʃ')) if scheme == Scheme::MultiLang => {
                i += 1;
                "ʧ".into()
            }
            ('t', Some('s')) if scheme == Scheme::MultiLang => {
                i += 1;
                "ʦ".into()
            }
            ('t', Some('ɕ')) if scheme == Scheme::MultiLang => {
                i += 1;
                "ʨ".into()
            }
            ('d', Some('z')) if scheme == Scheme::MultiLang => {
                i += 1;
                "ʣ".into()
            }
            ('d', Some('ʑ')) if scheme == Scheme::MultiLang => {
                i += 1;
                "ʥ".into()
            }
            _ => kokoro_ipa_char(ch, scheme),
        };
        for c in mapped.chars() {
            if tokens.is_empty() || tokens.contains(&c) {
                out.push(c.to_string());
            }
        }
        i += 1;
    }
    out
}

fn kokoro_ipa_char(ch: char, scheme: Scheme) -> String {
    match ch {
        // The v1.0 model has ɚ in its vocabulary and spells the stressed rhotic
        // as ɜː; the multi-lang model has neither and writes both as a schwa
        // followed by ɹ.
        'ɚ' => match scheme {
            Scheme::KokoroV1_0 => "ɚ".into(),
            Scheme::MultiLang => "əɹ".into(),
        },
        'ɝ' => match scheme {
            Scheme::KokoroV1_0 => "ɜː".into(),
            Scheme::MultiLang => "ɜɹ".into(),
        },
        'ɫ' => "l".into(),
        'ʉ' => "u".into(),
        'ʏ' => "ɪ".into(),
        'ɞ' => "ɔ".into(),
        'ɵ' => "ʊ".into(),
        'ɘ' => "ə".into(),
        'ɶ' => "æ".into(),
        'ɱ' => "m".into(),
        'ʍ' => "w".into(),
        'ɥ' => "j".into(),
        _ => ch.to_string(),
    }
}

fn mfa_ipa_phones(ipa: &str, known: &HashSet<String>) -> Vec<String> {
    let chars: Vec<char> = ipa.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() || matches!(ch, 'ˈ' | 'ˌ') {
            i += 1;
            continue;
        }
        let next = chars.get(i + 1).copied();
        let (mapped, mut consumed) = match (ch, next) {
            ('d', Some('ʒ')) => ("dʒ".to_string(), 2),
            ('t', Some('ʃ')) => ("tʃ".to_string(), 2),
            ('t', Some('s')) => ("ts".to_string(), 2),
            ('t', Some('ɕ')) => ("tɕ".to_string(), 2),
            ('d', Some('z')) => ("dz".to_string(), 2),
            ('d', Some('ʑ')) => ("dʑ".to_string(), 2),
            _ => (mfa_ipa_char(ch), 1),
        };
        let mut phone = mapped;
        if chars.get(i + consumed) == Some(&'ː') {
            let longer = format!("{phone}ː");
            if known.is_empty() || known.contains(&longer) {
                phone = longer;
                consumed += 1;
            }
        }
        if known.is_empty() || known.contains(&phone) {
            out.push(phone);
        } else {
            for c in phone.chars() {
                let single = c.to_string();
                if known.is_empty() || known.contains(&single) {
                    out.push(single);
                }
            }
        }
        i += consumed;
    }
    out
}

fn mfa_ipa_char(ch: char) -> String {
    match ch {
        'ɫ' => "l".into(),
        'ʏ' => "ɪ".into(),
        'ɞ' => "ɔ".into(),
        'ɵ' => "ʊ".into(),
        'ɘ' => "ə".into(),
        'ɶ' => "ɑ".into(),
        'ɱ' => "m".into(),
        'ʍ' => "w".into(),
        'ɥ' => "j".into(),
        'ᵊ' => "ə".into(),
        'ᵻ' => "ɪ".into(),
        // The aligner has no STRUT phone; its own lexicon writes ɐ for it.
        'ʌ' => "ɐ".into(),
        // The multi-lang model spells the START and END vowels as one phone.
        'I' => "aj".into(),
        'O' => "ow".into(),
        '̃' | 'ʰ' | 'ʲ' => String::new(),
        _ => ch.to_string(),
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

/// Common decimal digit blocks; `char::to_digit` only understands ASCII.
fn digit_value(c: char) -> Option<u8> {
    if c.is_ascii_digit() {
        return Some(c as u8 - b'0');
    }
    const ZEROES: [u32; 5] = [0x660, 0x6f0, 0x966, 0x1040, 0xff10];
    let cp = c as u32;
    ZEROES
        .iter()
        .find(|&&zero| (zero..zero + 10).contains(&cp))
        .map(|&zero| (cp - zero) as u8)
}

/// "3.14" -> "three point one four": the whole part as a number, then each
/// fractional digit on its own. Version numbers and addresses ("1.2.3",
/// "192.168.1.1") are read part by part instead.
fn decimal_words(text: &str) -> Option<Vec<String>> {
    let parts = text
        .split('.')
        .map(ascii_digits)
        .collect::<Option<Vec<_>>>()?;
    let (whole, rest) = parts.split_first()?;
    if rest.is_empty() {
        return None;
    }
    let mut words: Vec<String> = number_words(whole)
        .into_iter()
        .map(str::to_owned)
        .collect();
    for (n, part) in rest.iter().enumerate() {
        words.push("point".to_owned());
        if n == 0 && rest.len() == 1 {
            words.extend(part.chars().map(digit_word));
        } else {
            words.extend(number_words(part).into_iter().map(str::to_owned));
        }
    }
    Some(words)
}

fn digit_word(digit: char) -> String {
    number_words(&digit.to_string())
        .first()
        .copied()
        .unwrap_or("zero")
        .to_owned()
}

/// Unicode digits map to their ASCII value; other characters return `None`.
fn ascii_digits(text: &str) -> Option<String> {
    if text.is_empty() {
        return None;
    }
    text.chars()
        .map(|c| digit_value(c).map(|d| (b'0' + d) as char))
        .collect()
}

fn number_words(digits: &str) -> Vec<&'static str> {
    let groups: Vec<&str> = digits
        .as_bytes()
        .rchunks(3)
        .map(|g| std::str::from_utf8(g).unwrap())
        .rev()
        .collect();
    const SCALES: [&str; 11] = [
        "",
        "thousand",
        "million",
        "billion",
        "trillion",
        "quadrillion",
        "quintillion",
        "sextillion",
        "septillion",
        "octillion",
        "nonillion",
    ];
    let mut out = Vec::new();
    for (i, group) in groups.iter().enumerate() {
        let n: u32 = group.parse().unwrap_or(0);
        if n == 0 {
            continue;
        }
        let scale = SCALES.get(groups.len() - 1 - i).copied().unwrap_or("");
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
        if !n.is_multiple_of(10) {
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
    fn token_chars_keeps_the_space_token() {
        let tokens = token_chars("; 1\n. 4\nˈ 156\n  16\nɾ 125\n");
        assert!(tokens.contains(&' ') && tokens.contains(&';') && tokens.contains(&'ˈ'));
        assert!(!tokens.contains(&'1'));
    }

    #[test]
    fn letter_words_align_like_the_voice() {
        let mut p = Phonemizer::from_maps(
            &[
                ("y", &["wˈ", "a", "ɪ"]),
                ("w", &["dˈ", "ʌ", "b", "ə", "l", "jˌ", "uː"]),
                ("bar", &["bˈ", "ɑː", "ɹ"]),
            ],
            &[
                ("y", &["i"]),
                ("bar", &["b", "a"]),
                ("why", &["w", "a", "ɪ"]),
                ("but", &["b", "ɐ", "t"]),
                ("double", &["d", "ɐ", "b", "ə", "l"]),
                ("you", &["j", "uː"]),
            ],
        );
        // The MFA lexicon calls "y" "ee"; the voice says "why".
        assert_eq!(p.aligner_phones("y"), ["w", "a", "ɪ"]);
        assert_eq!(p.aligner_phones("w"), ["d", "ɐ", "b", "ə", "l", "j", "uː"]);
        assert_eq!(p.aligner_phones("bar"), ["b", "a"]);
    }

    #[test]
    fn phonemes_separate_words_with_spaces() {
        let mut p = Phonemizer::from_maps(
            &[
                ("an", &["ˈ", "æ", "n"]),
                ("test", &["t", "ˈ", "ɛ", "s", "t"]),
            ],
            &[],
        );
        // Mirror tokens.txt lines, including the space token's "  16" line.
        p.tokens = token_chars("ˈ 156\næ 95\nn 110\nt 116\nɛ 102\ns 115\n. 4\n  16\n");
        assert_eq!(
            p.phonemes("an test."),
            "ˈæn tˈɛst.".chars().map(|c| c as i32).collect::<Vec<_>>()
        );
    }

    #[test]
    fn spells_oov_words_with_lexicon_words() {
        let mut p = Phonemizer::from_maps(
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
    fn spoken_labels_map_back_to_words() {
        let p = Phonemizer::from_maps(&[], &[]);
        assert_eq!(
            p.spoken_words("MST374 general-enquiries."),
            [("mst374".into(), 0), ("general-enquiries".into(), 1)]
        );
        assert_eq!(
            p.spoken_words("MST374 197"),
            [
                ("mst374".into(), 0),
                ("one".into(), 1),
                ("hundred".into(), 1),
                ("and".into(), 1),
                ("ninety".into(), 1),
                ("seven".into(), 1),
            ]
        );
    }

    #[test]
    fn maps_espeak_ipa_to_both_phone_sets() {
        let tokens: HashSet<char> = "ɛmstiːʌndɹəvɔˈˌ".chars().collect();
        let known: HashSet<String> = ["ɛ", "m", "s", "t", "iː", "ə", "v"]
            .map(str::to_owned)
            .into();
        let ipa = "ˌɛmˌɛstˈiː əv";
        assert!(!kokoro_ipa_phones(ipa, &tokens, Scheme::MultiLang).is_empty());
        assert_eq!(
            mfa_ipa_phones(ipa, &known),
            ["ɛ", "m", "ɛ", "s", "t", "iː", "ə", "v"]
        );
    }

    #[test]
    #[ignore = "manual: needs downloaded lexicons and espeak-ng"]
    fn espeak_pronounces_words_missing_from_kokoro() {
        let dir = crate::voice::model_dir();
        let mut p =
            Phonemizer::load(&dir, &dir.join("english-mfa-v3.1.0"), Scheme::MultiLang).unwrap();
        assert!(!p.knows_kokoro("conclusions"));
        let pronunciation = p.pronunciation("conclusions");
        let spelled = p.lexicon_pronunciation(&p.subwords("conclusions")).kokoro;
        assert!(!pronunciation.kokoro.is_empty());
        assert_ne!(pronunciation.kokoro, spelled);
    }

    #[test]
    fn mfa_only_words_are_not_kokoro_words() {
        let p = Phonemizer::from_maps(&[], &[("conclusions", &["bad"])]);
        assert!(!p.knows_kokoro("conclusions"));
    }

    #[test]
    fn replaces_existing_mfa_entries_for_kokoro_oov_words() {
        let letters: [(&str, &[&str]); 8] = [
            ("c", &["x"]),
            ("o", &["x"]),
            ("n", &["x"]),
            ("l", &["x"]),
            ("u", &["x"]),
            ("s", &["x"]),
            ("i", &["x"]),
            ("t", &["x"]),
        ];
        let mut p = Phonemizer::from_maps(&letters, &letters);

        let dir = std::env::temp_dir().join(format!(
            "readalong-lexicon-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let base = dir.join("base.txt");
        let out = dir.join("out.txt");
        fs::write(&base, "conclusions bad phone\nother good\n").unwrap();

        p.augment_mfa_lexicon(&base, &out, &["conclusions".to_string()])
            .unwrap();
        let text = fs::read_to_string(&out).unwrap();
        assert!(!text.contains("conclusions bad phone"));
        assert!(text.lines().any(|line| line.starts_with("conclusions x")));
        assert!(text.contains("other good"));
        fs::remove_dir_all(&dir).unwrap();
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

    #[test]
    fn more_than_five_groups_still_get_a_scale() {
        let words = number_words("1234567890123456");
        assert!(words.contains(&"quadrillion"));
    }

    #[test]
    fn decimals_are_spoken_digit_by_digit() {
        let mut p = Phonemizer::from_maps(
            &[
                ("three", &["θ"]),
                ("point", &["p"]),
                ("one", &["w"]),
                ("four", &["f"]),
            ],
            &[],
        );
        let labels: Vec<String> = p
            .spoken_words("The value is 3.14")
            .into_iter()
            .map(|(word, _)| word)
            .collect();
        assert_eq!(labels, ["the", "value", "is", "three", "point", "one", "four"]);
        assert_eq!(p.phonemes("3.14"), "θpwf".chars().map(|c| c as i32).collect::<Vec<_>>());
        // Version numbers and addresses read part by part, not as one huge number.
        let labels: Vec<String> = p
            .spoken_words("1.2.3")
            .into_iter()
            .map(|(word, _)| word)
            .collect();
        assert_eq!(labels, ["one", "point", "two", "point", "three"]);
    }

    #[test]
    fn unicode_digits_are_spoken_as_numbers() {
        let mut p = Phonemizer::from_maps(&[("three", &["θ", "ɹ", "ˈ", "i"])], &[]);
        assert_eq!(p.spoken_words("٣")[0].0, "three");
        assert!(!p.phonemes("٣").is_empty());
    }

    #[test]
    fn hyphenated_oov_words_keep_their_subwords() {
        let mut p = Phonemizer::from_maps(
            &[("well", &["w", "ɛ", "l"]), ("known", &["n", "oʊ", "n"])],
            &[],
        );
        assert_eq!(p.subwords("well-known"), ["well", "known"]);
        assert_eq!(p.pronunciation("well-known").kokoro, ["w", "ɛ", "l", "n", "oʊ", "n"]);
    }

    /// The phonemes the v1.0 model expects, taken from Kokoro's own lexicon.
    #[test]
    #[ignore = "manual: needs downloaded lexicons and espeak-ng"]
    fn v1_0_lexicon_says_er_and_long_i() {
        let dir = crate::voice::model_dir();
        let mut p =
            Phonemizer::load(&dir, &dir.join("english-mfa-v3.1.0"), Scheme::KokoroV1_0).unwrap();
        let say = |p: &mut Phonemizer, word: &str| -> String {
            p.phonemes(word)
                .iter()
                .filter_map(|c| char::from_u32(*c as u32))
                .collect()
        };
        assert_eq!(say(&mut p, "errors"), "ˈɛɹɚz");
        assert_eq!(say(&mut p, "previous"), "pɹˈiːviəs");
        assert_eq!(say(&mut p, "parameters"), "pɚɹˈæmɪɾɚz");
        assert_eq!(say(&mut p, "xi"), "ɛksaɪ");
    }

    #[test]
    fn lexicon_reads_kokoro_pipe_format_and_skips_phrases() {
        let dir = std::env::temp_dir().join(format!(
            "readalong-pipelex-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("lex.txt");
        fs::write(
            &path,
            "# Lexicon: word(s) || space-separated phones\n\
             previous || p ɹˈ iː v i ə s\n\
             a lot || ə l ˈ ɑ t\n\
             a || ˈ e ɪ\n",
        )
        .unwrap();
        let lex = Lexicon::load(&path).unwrap();
        assert_eq!(
            lex.get("previous").map(|p| p.join(" ")).as_deref(),
            Some("p ɹˈ iː v i ə s")
        );
        assert_eq!(lex.get("a").map(|p| p.join(" ")).as_deref(), Some("ˈ e ɪ"));
        assert_eq!(lex.get("lot"), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn v1_0_lexicon_pronounces_xi_as_a_greek_letter() {
        let mut v10 = Lexicon::default();
        v10.words.insert("xi".into(), vec!["roman".into()]);
        correct_kokoro_lexicon(&mut v10, Scheme::KokoroV1_0);
        assert_eq!(
            v10.get("xi").map(|p| p.join(" ")).as_deref(),
            Some("ɛ k s a ɪ")
        );
        // The multi-lang lexicon already has a Greek pronunciation for "xi".
        let mut multi = Lexicon::default();
        multi.words.insert("xi".into(), vec!["z".into()]);
        correct_kokoro_lexicon(&mut multi, Scheme::MultiLang);
        assert_eq!(multi.get("xi").map(|p| p.join(" ")).as_deref(), Some("z"));
    }

    #[test]
    fn rhotics_and_affricates_follow_the_scheme() {
        let v10: HashSet<char> = "ɚɜːɹətpʃɛszˈfɪ".chars().collect();
        let multi: HashSet<char> = "əɜɹtpʃɛszˈʧfɪ".chars().collect();
        assert_eq!(
            kokoro_ipa_phones("ˈɛɹɚz", &v10, Scheme::KokoroV1_0),
            ["ˈ", "ɛ", "ɹ", "ɚ", "z"]
        );
        assert_eq!(
            kokoro_ipa_phones("ˈɛɹɚz", &multi, Scheme::MultiLang),
            ["ˈ", "ɛ", "ɹ", "ə", "ɹ", "z"]
        );
        assert_eq!(
            kokoro_ipa_phones("pɹˈɝfɪt", &v10, Scheme::KokoroV1_0),
            ["p", "ɹ", "ˈ", "ɜ", "ː", "f", "ɪ", "t"]
        );
        // The v1.0 model has no ʧ token, so espeak's "tʃ" stays two phones.
        assert_eq!(
            kokoro_ipa_phones("ˈtʃɛs", &v10, Scheme::KokoroV1_0),
            ["ˈ", "t", "ʃ", "ɛ", "s"]
        );
        assert_eq!(
            kokoro_ipa_phones("ˈtʃɛs", &multi, Scheme::MultiLang),
            ["ˈ", "ʧ", "ɛ", "s"]
        );
    }
}
