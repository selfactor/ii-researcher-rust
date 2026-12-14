//! Report prompt builders (R60–R63).
//!
//! Ports of the four `ReportConfig` message builders in
//! `ii_researcher/reasoning/config.py`. Each builder returns the
//! `[system, user]` [`ChatMessage`] pair the Python code returns as a
//! list of `{"role": ..., "content": ...}` dicts, with prompt text
//! preserved byte-for-byte from the baseline.
//!
//! Two Python formatting behaviors need helpers here:
//!
//! * The subtopic builder interpolates its `subtopics` list with an
//!   f-string, which renders the list's `repr` (for example
//!   `['Alpha', 'Beta']`). [`python_list_repr`] reproduces that.
//! * The introduction and subtopic builders embed the current UTC
//!   date formatted as `'%B %d, %Y'` (for example
//!   `December 13, 2026`). Builders take that formatted date as an
//!   explicit argument so tests can pin a fixed clock;
//!   [`current_utc_date`] supplies the live value.
//!
//! Message assembly needs no config state: the Python builders only
//! use their arguments (and the date), so these are free functions
//! rather than methods on `ReportConfig`.

pub mod basic;
pub mod intro;
pub mod outline;
pub mod subtopic;

use std::time::{SystemTime, UNIX_EPOCH};

/// Render `value` like Python's `repr` for a `str`.
///
/// Python prefers single quotes, switching to double quotes when the
/// string contains a single quote but no double quote, and escapes
/// the backslash, the active quote, and the common whitespace
/// controls. Non-printable characters use `\xXX` / `\uXXXX` /
/// `\UXXXXXXXX` escapes, as in CPython.
pub fn python_str_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(value.len() + 2);
    out.push(quote);
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_python_nonprintable(c) => {
                let code = c as u32;
                if code <= 0xFF {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code <= 0xFFFF {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn is_python_nonprintable(ch: char) -> bool {
    // Approximation of CPython's `str.isprintable` for the inputs this
    // port renders (report headings): C0/C1 controls and the Unicode
    // separator/space specials Python escapes in `repr`. The ASCII
    // space is printable in a Python string repr and is kept.
    if ch == ' ' {
        return false;
    }
    ch.is_control()
        || matches!(
            ch,
            '\u{00a0}'
                | '\u{1680}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
                | '\u{feff}'
        )
}

/// Render `items` like Python's `repr` for a `list[str]`, as produced
/// by interpolating the list into an f-string: `['Alpha', 'Beta']`.
pub fn python_list_repr(items: &[String]) -> String {
    let mut out = String::from("[");
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&python_str_repr(item));
    }
    out.push(']');
    out
}

/// Format `epoch_seconds` (UTC) like Python's
/// `strftime('%B %d, %Y')`, for example `December 13, 2026` or
/// `January 01, 1970`. The calendar conversion is the standard
/// proleptic Gregorian civil-from-days algorithm; no date crate is
/// needed for this single format.
pub fn format_utc_date(epoch_seconds: i64) -> String {
    const MONTH_NAMES: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let days = epoch_seconds.div_euclid(86_400);
    // Howard Hinnant's civil_from_days, with 1970-01-01 as day 0.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    format!("{} {:02}, {}", MONTH_NAMES[(month - 1) as usize], day, year)
}

/// The current UTC date formatted like [`format_utc_date`], matching
/// Python's `datetime.now(timezone.utc).strftime('%B %d, %Y')`.
pub fn current_utc_date() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    format_utc_date(seconds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_str_repr_matches_cpython_choices() {
        assert_eq!(python_str_repr("Alpha"), "'Alpha'");
        assert_eq!(python_str_repr(""), "''");
        assert_eq!(python_str_repr("O'Brien"), "\"O'Brien\"");
        assert_eq!(python_str_repr("a\"b"), "'a\"b'");
        // Both quote kinds present: single-quoted form, single escaped.
        assert_eq!(python_str_repr("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(python_str_repr("a\\b"), "'a\\\\b'");
        assert_eq!(python_str_repr("line1\nline2"), "'line1\\nline2'");
        assert_eq!(python_str_repr("tab\there"), "'tab\\there'");
        assert_eq!(python_str_repr("carriage\rreturn"), "'carriage\\rreturn'");
    }

    #[test]
    fn python_list_repr_matches_cpython() {
        assert_eq!(python_list_repr(&[]), "[]");
        assert_eq!(
            python_list_repr(&["Alpha".to_string(), "Beta".to_string()]),
            "['Alpha', 'Beta']"
        );
        assert_eq!(python_list_repr(&["O'Brien".to_string()]), "[\"O'Brien\"]");
    }

    #[test]
    fn utc_date_formatting_matches_python_strftime() {
        // 1970-01-01 00:00:00 UTC
        assert_eq!(format_utc_date(0), "January 01, 1970");
        // 2024-01-01 00:00:00 UTC
        assert_eq!(format_utc_date(1_704_067_200), "January 01, 2024");
        // 2024-02-29 00:00:00 UTC (leap day)
        assert_eq!(format_utc_date(1_709_164_800), "February 29, 2024");
        // 2026-12-13 00:00:00 UTC
        assert_eq!(format_utc_date(1_797_120_000), "December 13, 2026");
        // Negative: 1969-12-31 00:00:00 UTC
        assert_eq!(format_utc_date(-86_400), "December 31, 1969");
    }

    #[test]
    fn current_utc_date_is_a_formatted_date() {
        let today = current_utc_date();
        assert!(today.contains(", "), "{today}");
        assert!(!today.starts_with('0'), "{today}");
    }
}
