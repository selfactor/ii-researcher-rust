//! CLI Markdown report saving (R75).
//!
//! Port of the `save_report` block in `ii_researcher/cli.py` `main`:
//!
//! ```python
//! result_file = re.sub(r"[^a-zA-Z0-9]", "_", question)[:100] + ".md"
//! with open(result_file, "w") as f:
//!     f.write(result)
//! ```
//!
//! Filename rules, matching the Python exactly:
//!
//! * Every character that is not an ASCII letter or digit is
//!   replaced with `_`. Python's `re` operates on Unicode code
//!   points, so a precomposed `é` becomes one `_`, a combining
//!   sequence `e` + combining acute becomes `e_`, and each CJK
//!   character becomes one `_`.
//! * The substituted name is cut to its first 100 characters
//!   (after substitution it is pure ASCII, so characters and
//!   bytes agree) and `.md` is appended. An empty question
//!   therefore yields exactly `.md`.
//! * The report is written as UTF-8 bytes to a file with that
//!   name in the current directory (overwriting any existing
//!   file, as Python's `"w"` mode does).

use std::path::{Path, PathBuf};

use crate::error::{Result, ServiceError};

/// Maximum filename stem length before the `.md` suffix, as in
/// the Python `[:100]` slice.
pub const MAX_STEM_CHARS: usize = 100;

/// The report filename for `question`: non-ASCII-alphanumeric
/// characters replaced with `_`, cut to 100 characters, `.md`
/// appended.
pub fn report_file_name(question: &str) -> String {
    let mut name = String::with_capacity(question.len().min(MAX_STEM_CHARS) + 3);
    for ch in question.chars().take(MAX_STEM_CHARS) {
        name.push(if ch.is_ascii_alphanumeric() { ch } else { '_' });
    }
    name.push_str(".md");
    name
}

/// Save `report` for `question` in `dir`, returning the written
/// path. The file is created or truncated, as in Python.
pub fn save_report_in(dir: &Path, question: &str, report: &str) -> Result<PathBuf> {
    let path = dir.join(report_file_name(question));
    std::fs::write(&path, report.as_bytes()).map_err(|error| {
        ServiceError::config(format!(
            "failed to save report to {}: {error}",
            path.display()
        ))
    })?;
    Ok(path)
}

/// Save `report` for `question` in the current directory, as
/// the Python CLI does.
pub fn save_report(question: &str, report: &str) -> Result<PathBuf> {
    save_report_in(Path::new("."), question, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filename_replaces_every_non_ascii_alphanumeric() {
        // Cases probed against the Python baseline:
        // re.sub(r"[^a-zA-Z0-9]", "_", q)[:100] + ".md"
        assert_eq!(report_file_name("What is AI?"), "What_is_AI_.md");
        assert_eq!(
            report_file_name("Hello, World! 123"),
            "Hello__World__123.md"
        );
        assert_eq!(
            report_file_name("already_snake-case.dots/slash"),
            "already_snake_case_dots_slash.md"
        );
        assert_eq!(
            report_file_name("  leading and trailing  "),
            "__leading_and_trailing__.md"
        );
        assert_eq!(report_file_name("!!!"), "___.md");
        assert_eq!(report_file_name("ABC xyz 019"), "ABC_xyz_019.md");
    }

    #[test]
    fn filename_replaces_unicode_per_code_point() {
        // Precomposed é is one code point -> one underscore;
        // café + space + ☕ + space = four underscores in a row.
        assert_eq!(report_file_name("café ☕ test"), "caf____test.md");
        assert_eq!(report_file_name("é"), "_.md");
        // Combining sequence: 'e' kept, combining acute replaced.
        assert_eq!(report_file_name("e\u{301}"), "e_.md");
        assert_eq!(report_file_name("naïve résumé"), "na_ve_r_sum_.md");
        assert_eq!(report_file_name("日本語テスト"), "______.md");
    }

    #[test]
    fn filename_cuts_stem_to_100_characters() {
        let long = "a".repeat(150);
        let name = report_file_name(&long);
        assert_eq!(name, format!("{}.md", "a".repeat(100)));
        assert_eq!(name.len(), 103);
        // Exactly 100 characters is kept whole.
        assert_eq!(
            report_file_name(&"b".repeat(100)),
            format!("{}.md", "b".repeat(100))
        );
        // Substitution happens before the cut: position 100 of a
        // long punctuation run is still an underscore.
        let punctuated = format!("{}!", "x".repeat(99));
        assert_eq!(
            report_file_name(&punctuated),
            format!("{}_.md", "x".repeat(99))
        );
    }

    #[test]
    fn filename_for_empty_question_is_dot_md() {
        assert_eq!(report_file_name(""), ".md");
    }

    #[test]
    fn save_writes_utf8_report_bytes_in_directory() {
        let dir = tempfile::tempdir().unwrap();
        let report = "# Título ☕\n\nBody with émoji-free text.\n";
        let path = save_report_in(dir.path(), "What is AI?", report).unwrap();
        assert_eq!(path, dir.path().join("What_is_AI_.md"));
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes, report.as_bytes());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), report);
    }

    #[test]
    fn save_overwrites_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        save_report_in(dir.path(), "Q?", "first").unwrap();
        let path = save_report_in(dir.path(), "Q?", "second").unwrap();
        assert_eq!(std::fs::read_to_string(path).unwrap(), "second");
    }

    #[test]
    fn save_into_missing_directory_is_typed_error() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope");
        let error = save_report_in(&missing, "Q?", "report").unwrap_err();
        assert_eq!(error.kind(), "config");
        assert!(error.to_public_json()["error"]
            .as_str()
            .unwrap()
            .contains("failed to save report"));
    }
}
