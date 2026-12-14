//! R16/R17: decode model output and render its trace forms.
//!
//! Mirrors `ii_researcher/reasoning/models/output.py`:
//!
//! * [`ModelOutput::from_string`] extracts a tool-call candidate with
//!   [`parse_code_blobs`]; when the candidate parses as an action the
//!   output carries it, otherwise the output stays raw model text.
//! * [`clean_streamed_output`] strips a trailing complete or partial
//!   `<end_code>` marker (any non-empty prefix of the marker), which
//!   also removes a lone trailing `<`.
//! * [`ModelOutput::short_format`] truncates reasoning around an
//!   action; [`ModelOutput::full_format`] cleans the raw text and
//!   appends the end marker; [`ModelOutput::to_string`] first removes
//!   every closing think tag from the stored raw text (the Python
//!   original mutates `raw`, and so does this port).

use crate::reasoning::action::Action;
use crate::reasoning::fences::parse_code_blobs;
use crate::reasoning::prompts::{CODE_BLOCK_END, CODE_BLOCK_START, END_CODE, THINK_TAG_CLOSE};

/// One model response: an optional decoded action plus the raw text.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelOutput {
    /// The decoded tool call, when the raw text contained a valid one.
    pub action: Option<Action>,
    /// The model text exactly as received.
    pub raw: String,
    /// Whether this output closes the reasoning trace.
    pub is_last: bool,
}

impl ModelOutput {
    /// Plain output with no action and `is_last` unset.
    pub fn new(raw: impl Into<String>) -> Self {
        ModelOutput {
            action: None,
            raw: raw.into(),
            is_last: false,
        }
    }

    /// Decode `source`, extracting an action via [`parse_code_blobs`].
    /// Invalid action text leaves the output as raw model text.
    pub fn from_string(source: &str, tool_names: Option<&[&str]>) -> Self {
        let candidate = parse_code_blobs(source, tool_names);
        let action = if candidate.is_empty() {
            None
        } else {
            Action::from_string(&candidate).ok()
        };
        ModelOutput {
            action,
            raw: source.to_string(),
            is_last: false,
        }
    }

    /// Short trace form: only the action, or the raw text unchanged.
    pub fn short_format(&self) -> String {
        match &self.action {
            Some(action) => format!(
                "Truncated reasoning ....\nAction:\n{CODE_BLOCK_START}\n{}\n{CODE_BLOCK_END}{END_CODE}",
                action.to_string()
            ),
            None => self.raw.clone(),
        }
    }

    /// Full trace form: cleaned raw text plus the end marker.
    pub fn full_format(&self) -> String {
        format!("{}{END_CODE}", clean_streamed_output(self.raw.trim()))
    }

    /// Full trace form after removing closing think tags from `raw`.
    /// Like the Python original, this mutates the stored raw text.
    /// The inherent name is deliberate Python-API parity for callers.
    #[allow(clippy::inherent_to_string)]
    pub fn to_string(&mut self) -> String {
        if self.raw.contains(THINK_TAG_CLOSE) {
            self.raw = self.raw.replace(THINK_TAG_CLOSE, "");
        }
        self.full_format()
    }
}

/// Remove a trailing complete or partial `<end_code>` marker from
/// `text`, after trimming surrounding whitespace. Only the longest
/// matching marker suffix is removed, and whitespace that preceded
/// the marker is left in place.
pub fn clean_streamed_output(text: &str) -> String {
    let stripped = text.trim();
    for i in (1..=END_CODE.len()).rev() {
        if stripped.ends_with(&END_CODE[..i]) {
            return stripped[..stripped.len() - i].to_string();
        }
    }
    stripped.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning::literals::LiteralValue;

    fn search_action() -> Action {
        Action::new(
            "search",
            vec![(
                "query".to_string(),
                LiteralValue::String("test query".to_string()),
            )],
        )
    }

    #[test]
    fn from_string_without_action() {
        let out = ModelOutput::from_string("This is a regular output with no action.", None);
        assert!(out.action.is_none());
        assert_eq!(out.raw, "This is a regular output with no action.");
        assert!(!out.is_last);
    }

    #[test]
    fn from_string_with_fenced_action() {
        let text = "Some reasoning\n```py\nsearch(query=\"test query\")\n```\nMore text";
        let out = ModelOutput::from_string(text, Some(&["search"]));
        let action = out.action.expect("action decoded");
        assert_eq!(action.name, "search");
        assert_eq!(
            action.get("query"),
            Some(&LiteralValue::String("test query".to_string()))
        );
        assert_eq!(out.raw, text);
    }

    #[test]
    fn from_string_with_bare_call() {
        let out = ModelOutput::from_string("search(query=\"q\")", Some(&["search"]));
        assert_eq!(out.action.expect("bare call decoded").name, "search");
    }

    #[test]
    fn invalid_action_text_stays_raw() {
        let text = "Some reasoning\n```py\ninvalid action syntax\n```\nMore text";
        let out = ModelOutput::from_string(text, Some(&["search"]));
        assert!(out.action.is_none());
        assert_eq!(out.raw, text);

        // The ```python fence quirk leaves `thon` in the candidate,
        // which is not a call, so the output also stays raw.
        let text = "```python\nsearch(query=\"q\")\n```";
        let out = ModelOutput::from_string(text, Some(&["search"]));
        assert!(out.action.is_none());
        assert_eq!(out.raw, text);

        let out = ModelOutput::from_string("x = 1", None);
        assert!(out.action.is_none());
    }

    #[test]
    fn short_format_forms() {
        let out = ModelOutput {
            action: Some(search_action()),
            raw: "Original raw content".to_string(),
            is_last: false,
        };
        assert_eq!(
            out.short_format(),
            "Truncated reasoning ....\nAction:\n```py\nsearch(query=\"test query\")\n```<end_code>"
        );
        let plain = ModelOutput::new("Original raw content");
        assert_eq!(plain.short_format(), "Original raw content");
    }

    #[test]
    fn full_format_forms() {
        let out = ModelOutput::new("  Raw content with spaces  ");
        assert_eq!(out.full_format(), "Raw content with spaces<end_code>");
        let out = ModelOutput::new("Raw content with END_CODE<end_code>");
        assert_eq!(out.full_format(), "Raw content with END_CODE<end_code>");
    }

    #[test]
    fn to_string_removes_think_tags_from_raw() {
        let mut out = ModelOutput::new("Regular output");
        assert_eq!(out.to_string(), "Regular output<end_code>");

        let mut out = ModelOutput::new("Some thinking</think>Final answer");
        assert_eq!(out.to_string(), "Some thinkingFinal answer<end_code>");
        assert_eq!(out.raw, "Some thinkingFinal answer");
        assert_eq!(out.to_string(), "Some thinkingFinal answer<end_code>");

        let mut out = ModelOutput::new("a</think>b</think>c");
        assert_eq!(out.to_string(), "abc<end_code>");
    }

    #[test]
    fn clean_complete_partial_and_multiple_markers() {
        assert_eq!(
            clean_streamed_output("This is normal text"),
            "This is normal text"
        );
        assert_eq!(
            clean_streamed_output("Text with end code<end_code>"),
            "Text with end code"
        );
        for i in 1..END_CODE.len() {
            let text = format!("Text with partial end code{}", &END_CODE[..i]);
            assert_eq!(clean_streamed_output(&text), "Text with partial end code");
        }
        assert_eq!(
            clean_streamed_output("First part<end_code> Second part<end_code>"),
            "First part<end_code> Second part"
        );
        assert_eq!(clean_streamed_output("abc<"), "abc");
        assert_eq!(clean_streamed_output("a<b"), "a<b");
        assert_eq!(clean_streamed_output(""), "");
        assert_eq!(clean_streamed_output("<"), "");
        assert_eq!(clean_streamed_output("<end_code>"), "");
    }

    #[test]
    fn clean_preserves_whitespace_before_marker() {
        assert_eq!(
            clean_streamed_output("  Text with whitespace  <end_code>  "),
            "Text with whitespace  "
        );
    }
}
