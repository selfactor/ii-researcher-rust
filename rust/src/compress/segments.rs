//! Parsing of LLM segment lists such as `"4-6,8-9"`, mirroring
//! `parse_segment_numbers` in Python.
//!
//! The input is a comma-separated list of single segment numbers and
//! inclusive `start-end` ranges, in decreasing relevance order. Ranges
//! expand inclusively in order, repeated IDs are dropped after their
//! first occurrence, and a blank (all-whitespace) input yields no
//! segments. A descending range expands to nothing, as Python's
//! `range(start, end + 1)` does. Any other malformed part is reported
//! as [`CompressError::InvalidSegment`] with the offending
//! comma-separated token, where Python raises `ValueError`.
//!
//! Numbers are parsed like Python `int`: surrounding whitespace, an
//! optional `+` or `-` sign, leading zeros, single underscores between
//! digits (`"1_0"` is 10), and Unicode decimal digits (category Nd,
//! for example `"１"` and `"٣"`) are accepted.

use std::collections::HashSet;

use super::chunks::is_python_whitespace;
use super::CompressError;

/// Parse a comma-separated segment list into segment numbers, in
/// relevance order with duplicates removed.
pub fn parse_segment_numbers(segment_list: &str) -> Result<Vec<i64>, CompressError> {
    if segment_list.trim_matches(is_python_whitespace).is_empty() {
        return Ok(Vec::new());
    }

    fn push_unique(num: i64, seen: &mut HashSet<i64>, result: &mut Vec<i64>) {
        if seen.insert(num) {
            result.push(num);
        }
    }

    let mut seen: HashSet<i64> = HashSet::new();
    let mut result: Vec<i64> = Vec::new();

    for part in segment_list.split(',') {
        if part.contains('-') {
            let mut bounds = part.split('-');
            let start_raw = bounds.next().unwrap_or("");
            let end_raw = bounds.next().unwrap_or("");
            if bounds.next().is_some() {
                return Err(CompressError::InvalidSegment {
                    token: part.to_string(),
                });
            }
            let start =
                parse_python_int(start_raw).ok_or_else(|| CompressError::InvalidSegment {
                    token: part.to_string(),
                })?;
            let end = parse_python_int(end_raw).ok_or_else(|| CompressError::InvalidSegment {
                token: part.to_string(),
            })?;
            // Inclusive ascending expansion; a descending range adds
            // nothing, matching Python `range(start, end + 1)`.
            let mut num = start;
            while num <= end {
                push_unique(num, &mut seen, &mut result);
                if num == end {
                    break;
                }
                num += 1;
            }
        } else {
            let num = parse_python_int(part).ok_or_else(|| CompressError::InvalidSegment {
                token: part.to_string(),
            })?;
            push_unique(num, &mut seen, &mut result);
        }
    }
    Ok(result)
}

/// Parse an integer the way Python `int(str)` does: optional
/// surrounding whitespace and sign, digits (including Unicode decimal
/// digits, category Nd) with single underscores between them. Returns
/// `None` for anything else, including values that overflow `i64`.
///
/// Whitespace is trimmed with Python semantics first; digit and
/// underscore normalization is delegated to the runtime config parser,
/// which already implements Python `int` digit handling. Its
/// config-keyed error is discarded here because callers report the
/// offending segment token instead.
fn parse_python_int(raw: &str) -> Option<i64> {
    let trimmed = raw.trim_matches(is_python_whitespace);
    crate::config::runtime::parse_python_int("", trimmed).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values captured from the Python baseline
    // (`parse_segment_numbers` in llm_compressor.py).

    #[test]
    fn singles_ranges_and_mixed_match_python() {
        assert_eq!(parse_segment_numbers("5").unwrap(), vec![5]);
        assert_eq!(parse_segment_numbers("1,3,7").unwrap(), vec![1, 3, 7]);
        assert_eq!(parse_segment_numbers("2-5").unwrap(), vec![2, 3, 4, 5]);
        assert_eq!(
            parse_segment_numbers("1,3-5,8").unwrap(),
            vec![1, 3, 4, 5, 8]
        );
        assert_eq!(
            parse_segment_numbers("4-6,8-9").unwrap(),
            vec![4, 5, 6, 8, 9]
        );
        assert_eq!(parse_segment_numbers("3-3").unwrap(), vec![3]);
        assert_eq!(parse_segment_numbers("0").unwrap(), vec![0]);
        assert_eq!(parse_segment_numbers("0-2").unwrap(), vec![0, 1, 2]);
        assert_eq!(
            parse_segment_numbers("  1, 3-5 , 7  ").unwrap(),
            vec![1, 3, 4, 5, 7]
        );
        assert_eq!(parse_segment_numbers("3 - 5").unwrap(), vec![3, 4, 5]);
        assert_eq!(parse_segment_numbers("1_0").unwrap(), vec![10]);
        assert_eq!(parse_segment_numbers("+4").unwrap(), vec![4]);
    }

    #[test]
    fn unicode_decimal_digits_match_python() {
        // Python int() accepts any Unicode decimal digit (category Nd):
        // fullwidth １ is 1, Arabic-Indic ٣-٥ is 3-5.
        assert_eq!(parse_segment_numbers("１,٣-٥").unwrap(), vec![1, 3, 4, 5]);
        assert_eq!(parse_segment_numbers("１").unwrap(), vec![1]);
        assert_eq!(parse_segment_numbers("٣-٥").unwrap(), vec![3, 4, 5]);
        assert_eq!(parse_segment_numbers("١٢").unwrap(), vec![12]);
        assert_eq!(parse_segment_numbers("१२").unwrap(), vec![12]);
        assert_eq!(parse_segment_numbers("𝟏𝟐").unwrap(), vec![12]);
        assert_eq!(parse_segment_numbers("𝟏-𝟑").unwrap(), vec![1, 2, 3]);
        assert_eq!(parse_segment_numbers("۰۱۲").unwrap(), vec![12]);
        // Scripts may mix freely, and underscores sit between Nd digits.
        assert_eq!(parse_segment_numbers("1٣").unwrap(), vec![13]);
        assert_eq!(parse_segment_numbers("١_٢").unwrap(), vec![12]);
        assert_eq!(parse_segment_numbers("１_２").unwrap(), vec![12]);
        // Descending Nd ranges expand to nothing, as ASCII ones do.
        assert_eq!(parse_segment_numbers("٥-٣").unwrap(), Vec::<i64>::new());
        assert_eq!(parse_segment_numbers("٥-٣,7").unwrap(), vec![7]);
    }

    #[test]
    fn duplicates_are_removed_in_relevance_order() {
        assert_eq!(parse_segment_numbers("1,3,3,5").unwrap(), vec![1, 3, 5]);
        assert_eq!(
            parse_segment_numbers("1-3,2-5").unwrap(),
            vec![1, 2, 3, 4, 5]
        );
        assert_eq!(
            parse_segment_numbers("10-12,1,11").unwrap(),
            vec![10, 11, 12, 1]
        );
        assert_eq!(parse_segment_numbers("2,2-4,3").unwrap(), vec![2, 3, 4]);
    }

    #[test]
    fn blank_and_descending_ranges_expand_to_nothing() {
        assert_eq!(parse_segment_numbers("").unwrap(), Vec::<i64>::new());
        assert_eq!(parse_segment_numbers("   ").unwrap(), Vec::<i64>::new());
        assert_eq!(parse_segment_numbers(" \t\n ").unwrap(), Vec::<i64>::new());
        // Python range(5, 3) is empty; a descending range contributes
        // nothing and does not stop later parts from parsing.
        assert_eq!(parse_segment_numbers("5-2").unwrap(), Vec::<i64>::new());
        assert_eq!(parse_segment_numbers("5-2,7").unwrap(), vec![7]);
        assert_eq!(parse_segment_numbers("9-7,1-2").unwrap(), vec![1, 2]);
    }

    #[test]
    fn malformed_ranges_are_reported_with_the_token() {
        for (input, token) in [
            ("1-", "1-"),
            ("-3", "-3"),
            ("a", "a"),
            ("1-2-3", "1-2-3"),
            ("1,,2", ""),
            ("1.5", "1.5"),
            ("1,x,3", "x"),
            ("3-a", "3-a"),
            ("1__0", "1__0"),
            ("_1", "_1"),
            ("1_", "1_"),
            // Non-decimal numerics are not Nd digits: superscript two
            // and roman numerals stay malformed, as do bad Nd tokens.
            ("²", "²"),
            ("Ⅻ", "Ⅻ"),
            ("٣-a", "٣-a"),
            ("١__٢", "١__٢"),
            ("_١", "_١"),
            ("١_", "١_"),
        ] {
            assert_eq!(
                parse_segment_numbers(input),
                Err(CompressError::InvalidSegment {
                    token: token.to_string(),
                }),
                "input {input:?}"
            );
        }
    }
}
