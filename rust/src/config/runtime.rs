//! Runtime environment settings.
//!
//! Port of `ii_researcher/config.py` (with `.env.example` as the
//! operator-facing example). Python reads these values at import time
//! and crashes on malformed numbers; the Rust port instead returns a
//! typed [`ServiceError::Config`] and reads values through an injectable
//! lookup so every run can pin its own environment.
//!
//! Numeric parsing follows Python's `int()` / `float()` string rules,
//! including single underscores between digits (`"32_000"` is 32000).
//! String values set to the empty string stay empty (matching
//! `os.getenv`); only unset keys fall back to the Python defaults.

use std::collections::HashMap;

use crate::error::{Result, ServiceError};

/// Runtime settings mirroring `ii_researcher/config.py` module globals.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeConfig {
    /// `SEARCH_PROVIDER` (default `"serpapi"`).
    pub search_provider: String,
    /// `SCRAPER_PROVIDER` (default `"firecrawl"`).
    pub scraper_provider: String,
    /// `STEP_SLEEP` in milliseconds (default `100`).
    pub step_sleep: i64,
    /// `COMPRESS_MAX_OUTPUT_WORDS` (default `6500`).
    pub compress_max_output_words: i64,
    /// `COMPRESS_MAX_INPUT_WORDS` (default `32000`).
    pub compress_max_input_words: i64,
    /// `COMPRESS_SIMILARITY_THRESHOLD` (default `0.30`).
    pub compress_similarity_threshold: f64,
    /// `COMPRESS_EMBEDDING_MODEL` (default `"text-embedding-3-large"`).
    pub compress_embedding_model: String,
    /// `SEARCH_QUERY_TIMEOUT` in seconds (default `20`).
    pub search_query_timeout: i64,
    /// `SCRAPE_URL_TIMEOUT` in seconds (default `30`).
    pub scrape_url_timeout: i64,
    /// `SEARCH_PROCESS_TIMEOUT` in seconds (default `300`).
    pub search_process_timeout: i64,
    /// `OPENAI_BASE_URL` (default `"http://localhost:4000"`).
    pub openai_base_url: String,
    /// `USE_LLM_COMPRESSOR` (default `false`; true only for `"true"`
    /// case-insensitively, exactly like Python).
    pub use_llm_compressor: bool,
}

impl Default for RuntimeConfig {
    /// Pure Python defaults, as if no environment keys were set.
    fn default() -> Self {
        RuntimeConfig {
            search_provider: "serpapi".to_string(),
            scraper_provider: "firecrawl".to_string(),
            step_sleep: 100,
            compress_max_output_words: 6500,
            compress_max_input_words: 32000,
            compress_similarity_threshold: 0.30,
            compress_embedding_model: "text-embedding-3-large".to_string(),
            search_query_timeout: 20,
            scrape_url_timeout: 30,
            search_process_timeout: 300,
            openai_base_url: "http://localhost:4000".to_string(),
            use_llm_compressor: false,
        }
    }
}

impl RuntimeConfig {
    /// Read settings from the process environment.
    pub fn from_env() -> Result<Self> {
        Self::from_lookup(|key| match std::env::var(key) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                // `from_lookup` cannot fail on its own; encode the
                // failure as a sentinel the parser rejects below. In
                // practice environment values are UTF-8; surface a
                // config error rather than lossy-converting secrets.
                Some("\u{1}non-utf8".to_string())
            }
        })
    }

    /// Read settings through `lookup` (returning `None` for unset keys).
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(lookup: F) -> Result<Self> {
        let defaults = RuntimeConfig::default();
        Ok(RuntimeConfig {
            search_provider: string_value(&lookup, "SEARCH_PROVIDER", &defaults.search_provider),
            scraper_provider: string_value(&lookup, "SCRAPER_PROVIDER", &defaults.scraper_provider),
            step_sleep: int_value(&lookup, "STEP_SLEEP", defaults.step_sleep)?,
            compress_max_output_words: int_value(
                &lookup,
                "COMPRESS_MAX_OUTPUT_WORDS",
                defaults.compress_max_output_words,
            )?,
            compress_max_input_words: int_value(
                &lookup,
                "COMPRESS_MAX_INPUT_WORDS",
                defaults.compress_max_input_words,
            )?,
            compress_similarity_threshold: float_value(
                &lookup,
                "COMPRESS_SIMILARITY_THRESHOLD",
                defaults.compress_similarity_threshold,
            )?,
            compress_embedding_model: string_value(
                &lookup,
                "COMPRESS_EMBEDDING_MODEL",
                &defaults.compress_embedding_model,
            ),
            search_query_timeout: int_value(
                &lookup,
                "SEARCH_QUERY_TIMEOUT",
                defaults.search_query_timeout,
            )?,
            scrape_url_timeout: int_value(
                &lookup,
                "SCRAPE_URL_TIMEOUT",
                defaults.scrape_url_timeout,
            )?,
            search_process_timeout: int_value(
                &lookup,
                "SEARCH_PROCESS_TIMEOUT",
                defaults.search_process_timeout,
            )?,
            openai_base_url: string_value(&lookup, "OPENAI_BASE_URL", &defaults.openai_base_url),
            use_llm_compressor: bool_value(&lookup, "USE_LLM_COMPRESSOR", false),
        })
    }

    /// Read settings from a string map (unset for absent keys).
    pub fn from_map(map: &HashMap<String, String>) -> Result<Self> {
        Self::from_lookup(|key| map.get(key).cloned())
    }
}

fn string_value<F: Fn(&str) -> Option<String>>(lookup: &F, key: &str, default: &str) -> String {
    lookup(key).unwrap_or_else(|| default.to_string())
}

fn int_value<F: Fn(&str) -> Option<String>>(lookup: &F, key: &str, default: i64) -> Result<i64> {
    match lookup(key) {
        None => Ok(default),
        Some(raw) => parse_python_int(key, &raw),
    }
}

fn float_value<F: Fn(&str) -> Option<String>>(lookup: &F, key: &str, default: f64) -> Result<f64> {
    match lookup(key) {
        None => Ok(default),
        Some(raw) => parse_python_float(key, &raw),
    }
}

fn bool_value<F: Fn(&str) -> Option<String>>(lookup: &F, key: &str, default: bool) -> bool {
    match lookup(key) {
        // Python: os.getenv("USE_LLM_COMPRESSOR", "false").lower() == "true"
        Some(raw) => raw.to_lowercase() == "true",
        None => default,
    }
}

/// Start code points of the 77 Unicode decimal-digit (Nd) blocks,
/// each spanning ten consecutive code points with values 0..9.
/// Generated from Python `unicodedata` (category Nd, decimal 0).
const ND_DIGIT_BLOCK_STARTS: &[u32] = &[
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x10d30, 0x10d40, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0,
    0x11650, 0x116c0, 0x116d0, 0x116da, 0x11730, 0x118e0, 0x11950, 0x11bf0, 0x11c50, 0x11d50,
    0x11da0, 0x11de0, 0x11f50, 0x16130, 0x16a60, 0x16ac0, 0x16b50, 0x16d70, 0x1ccf0, 0x1d7ce,
    0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e5f1, 0x1e950, 0x1fbf0,
];

/// Value of a Unicode decimal digit (category Nd), matching
/// Python's `str.isdecimal` digit set; `None` for everything else
/// (including non-decimal numerics such as superscripts).
fn decimal_digit_value(c: char) -> Option<u32> {
    let cp = c as u32;
    let idx = ND_DIGIT_BLOCK_STARTS.partition_point(|&start| start <= cp);
    if idx == 0 {
        return None;
    }
    let start = ND_DIGIT_BLOCK_STARTS[idx - 1];
    if cp < start + 10 {
        Some(cp - start)
    } else {
        None
    }
}

/// Parse an integer the way Python's `int()` string conversion does:
/// surrounding whitespace and an optional ASCII sign are allowed, and
/// single underscores may appear between digits (`"32_000"`). Digits
/// may be any Unicode decimal digit (category Nd), as in Python.
pub fn parse_python_int(key: &str, raw: &str) -> Result<i64> {
    let trimmed = raw.trim();
    let digits = trimmed
        .strip_prefix('+')
        .or_else(|| trimmed.strip_prefix('-'))
        .unwrap_or(trimmed);
    if !valid_underscored_digits(digits) {
        return Err(ServiceError::config_invalid(
            key,
            format!("{raw:?} is not a valid integer"),
        ));
    }
    let cleaned: String = digits
        .chars()
        .filter_map(|c| decimal_digit_value(c).map(|v| char::from_digit(v, 10).expect("0..9")))
        .collect();
    let signed = if trimmed.starts_with('-') {
        format!("-{cleaned}")
    } else {
        cleaned
    };
    signed
        .parse::<i64>()
        .map_err(|_| ServiceError::config_invalid(key, format!("{raw:?} is not a valid integer")))
}

/// Parse a float the way Python's `float()` string conversion does,
/// including underscores between digits, Unicode decimal digits, and
/// `inf` / `nan` spellings. The decimal point and exponent markers
/// must be ASCII, as in Python.
pub fn parse_python_float(key: &str, raw: &str) -> Result<f64> {
    let trimmed = raw.trim();
    let lowered = trimmed.to_lowercase();
    match lowered.as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => return Ok(f64::INFINITY),
        "-inf" | "-infinity" => return Ok(f64::NEG_INFINITY),
        "nan" | "+nan" | "-nan" => return Ok(f64::NAN),
        _ => {}
    }
    if !valid_float_underscores(trimmed) {
        return Err(ServiceError::config_invalid(
            key,
            format!("{raw:?} is not a valid number"),
        ));
    }
    let cleaned: String = trimmed
        .chars()
        .filter_map(|c| {
            if c == '_' {
                None
            } else if let Some(v) = decimal_digit_value(c) {
                Some(char::from_digit(v, 10).expect("0..9"))
            } else {
                Some(c)
            }
        })
        .collect();
    cleaned
        .parse::<f64>()
        .map_err(|_| ServiceError::config_invalid(key, format!("{raw:?} is not a valid number")))
}

/// True when `s` is digits with single underscores strictly between them.
fn valid_underscored_digits(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let chars: Vec<char> = s.chars().collect();
    for (idx, ch) in chars.iter().enumerate() {
        match ch {
            '_' => {
                let prev_ok = idx > 0 && decimal_digit_value(chars[idx - 1]).is_some();
                let next_ok =
                    idx + 1 < chars.len() && decimal_digit_value(chars[idx + 1]).is_some();
                if !prev_ok || !next_ok {
                    return false;
                }
            }
            _ if decimal_digit_value(*ch).is_some() => {}
            _ => return false,
        }
    }
    true
}

fn valid_float_underscores(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    for (idx, ch) in chars.iter().enumerate() {
        if *ch == '_' {
            let prev_ok = idx > 0 && decimal_digit_value(chars[idx - 1]).is_some();
            let next_ok = idx + 1 < chars.len() && decimal_digit_value(chars[idx + 1]).is_some();
            if !prev_ok || !next_ok {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn unset_keys_use_python_defaults() {
        let cfg = RuntimeConfig::from_lookup(|_| None).unwrap();
        assert_eq!(cfg.search_provider, "serpapi");
        assert_eq!(cfg.scraper_provider, "firecrawl");
        assert_eq!(cfg.step_sleep, 100);
        assert_eq!(cfg.compress_max_output_words, 6500);
        assert_eq!(cfg.compress_max_input_words, 32000);
        assert_eq!(cfg.compress_similarity_threshold, 0.30);
        assert_eq!(cfg.compress_embedding_model, "text-embedding-3-large");
        assert_eq!(cfg.search_query_timeout, 20);
        assert_eq!(cfg.scrape_url_timeout, 30);
        assert_eq!(cfg.search_process_timeout, 300);
        assert_eq!(cfg.openai_base_url, "http://localhost:4000");
        assert!(!cfg.use_llm_compressor);
        assert_eq!(cfg, RuntimeConfig::default());
    }

    #[test]
    fn underscore_numerics_parse_like_python() {
        let cfg = RuntimeConfig::from_map(&map(&[
            ("COMPRESS_MAX_INPUT_WORDS", "32_000"),
            ("STEP_SLEEP", "1_00"),
            ("COMPRESS_SIMILARITY_THRESHOLD", "0.3"),
        ]))
        .unwrap();
        assert_eq!(cfg.compress_max_input_words, 32000);
        assert_eq!(cfg.step_sleep, 100);
        assert!((cfg.compress_similarity_threshold - 0.3).abs() < 1e-12);
        assert_eq!(parse_python_int("K", " 100 ").unwrap(), 100);
        assert_eq!(parse_python_int("K", "+5").unwrap(), 5);
        assert_eq!(parse_python_int("K", "-3").unwrap(), -3);
        assert_eq!(parse_python_float("K", "1_0.5").unwrap(), 10.5);
    }

    #[test]
    fn unicode_decimal_numerics_match_python() {
        // Arabic-Indic digits with underscore: Python int("٣٢_٠٠٠") == 32000.
        let arabic = "\u{663}\u{662}_\u{660}\u{660}\u{660}";
        assert_eq!(parse_python_int("K", arabic).unwrap(), 32000);
        let cfg = RuntimeConfig::from_map(&map(&[("COMPRESS_MAX_INPUT_WORDS", arabic)])).unwrap();
        assert_eq!(cfg.compress_max_input_words, 32000);
        // Fullwidth digits: Python float("０.３") == 0.3.
        let fullwidth = "\u{ff10}.\u{ff13}";
        let value = parse_python_float("K", fullwidth).unwrap();
        assert!((value - 0.3).abs() < 1e-12);
        // Mixed scripts in one number: ASCII 1, Arabic-Indic 2
        // (U+0662), Devanagari digit 3 (U+0969). Python: int == 123.
        assert_eq!(parse_python_int("K", "1\u{662}\u{969}").unwrap(), 123);
        // Non-decimal numerics (superscript two, category No) rejected.
        assert!(parse_python_int("K", "\u{b2}").is_err());
        assert!(parse_python_float("K", "\u{b2}").is_err());
        // Fullwidth decimal point and fullwidth sign are not ASCII.
        assert!(parse_python_float("K", "\u{ff10}\u{ff0e}\u{ff13}").is_err());
        assert!(parse_python_int("K", "\u{ff0b}5").is_err());
        // Unicode underscore rules mirror ASCII ones.
        assert!(parse_python_int("K", "\u{661}__\u{662}").is_err());
        assert!(parse_python_int("K", "_\u{661}\u{662}").is_err());
    }

    #[test]
    fn invalid_numerics_are_typed_config_errors() {
        let err = RuntimeConfig::from_map(&map(&[("SEARCH_QUERY_TIMEOUT", "abc")])).unwrap_err();
        assert_eq!(err.kind(), "config");
        assert_eq!(err.to_public_json()["key"], "SEARCH_QUERY_TIMEOUT");
        for bad in ["32__000", "_100", "100_", "", "1.5"] {
            assert!(
                RuntimeConfig::from_map(&map(&[("STEP_SLEEP", bad)])).is_err(),
                "STEP_SLEEP={bad:?} must be rejected"
            );
        }
        assert!(parse_python_float("K", "1__0.5").is_err());
        assert!(parse_python_float("K", "abc").is_err());
    }

    #[test]
    fn bool_matches_python_lower_true_rule() {
        for (raw, expected) in [
            ("true", true),
            ("TRUE", true),
            ("True", true),
            ("false", false),
            ("1", false),
            ("yes", false),
            ("", false),
        ] {
            let cfg = RuntimeConfig::from_map(&map(&[("USE_LLM_COMPRESSOR", raw)])).unwrap();
            assert_eq!(cfg.use_llm_compressor, expected, "raw={raw:?}");
        }
    }

    #[test]
    fn set_but_empty_strings_stay_empty() {
        let cfg = RuntimeConfig::from_map(&map(&[
            ("SEARCH_PROVIDER", ""),
            ("COMPRESS_EMBEDDING_MODEL", ""),
        ]))
        .unwrap();
        assert_eq!(cfg.search_provider, "");
        assert_eq!(cfg.compress_embedding_model, "");
    }

    #[test]
    fn explicit_values_override_defaults() {
        let cfg = RuntimeConfig::from_map(&map(&[
            ("SEARCH_PROVIDER", "tavily"),
            ("SCRAPER_PROVIDER", "jina"),
            ("OPENAI_BASE_URL", "http://localhost:9999/v1"),
            ("SEARCH_PROCESS_TIMEOUT", "600"),
        ]))
        .unwrap();
        assert_eq!(cfg.search_provider, "tavily");
        assert_eq!(cfg.scraper_provider, "jina");
        assert_eq!(cfg.openai_base_url, "http://localhost:9999/v1");
        assert_eq!(cfg.search_process_timeout, 600);
    }
}
