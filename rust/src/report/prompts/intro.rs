//! Introduction prompt (R62).
//!
//! Port of `ReportConfig.generate_introduction_messages` in
//! `ii_researcher/reasoning/config.py`. The system message sets the
//! professional-writer role; the user message prefixes the rendered
//! research trace and asks for a succinct, H1-led, citation-bearing
//! introduction in the main topic's language. Python embeds the
//! current UTC date (`strftime('%B %d, %Y')`); here the formatted
//! date is an explicit argument so tests pin a fixed clock, with
//! [`generate_introduction_messages_now`] for the live value.

use super::current_utc_date;
use crate::model::transport::ChatMessage;

/// System prompt for introduction generation, byte-for-byte from
/// `generate_introduction_messages` in the Python baseline.
pub const SYSTEM_PROMPT: &str =
    "You are a professional writer. Please write a detailed report introduction on the topic.";

/// Build the `[system, user]` messages for a report introduction on
/// `query` from the rendered research `trace`, with `current_date`
/// formatted as Python's `'%B %d, %Y'` (for example
/// `December 13, 2026`). Mirrors `generate_introduction_messages`.
pub fn generate_introduction_messages(
    trace: &str,
    query: &str,
    current_date: &str,
) -> Vec<ChatMessage> {
    let user = format!(
        "{trace}\n \nUsing the above latest information, Prepare a detailed report introduction on the topic -- {query}.\n- The introduction should be succinct, well-structured, informative with markdown syntax.\n- As this introduction will be part of a larger report, do NOT include any other sections, which are generally present in a report.\n- The introduction should be preceded by an H1 heading with a suitable topic for the entire report.\n- You must use in-text citation references in apa format and make it with markdown hyperlink placed at the end of the sentence or paragraph that references them like this: ([in-text citation](url)).\nAssume that the current date is {current_date} if required.\n- The output must be written in the same language as the main topic.\n"
    );
    vec![
        ChatMessage::new("system", SYSTEM_PROMPT),
        ChatMessage::new("user", user),
    ]
}

/// [`generate_introduction_messages`] with the current UTC date,
/// matching the Python builder's internal `datetime.now(timezone.utc)`.
pub fn generate_introduction_messages_now(trace: &str, query: &str) -> Vec<ChatMessage> {
    generate_introduction_messages(trace, query, &current_utc_date())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRACE: &str = "TRACE_CONTENT";
    const QUERY: &str = "QUERY_X";
    const DATE: &str = "December 13, 2026";

    #[test]
    fn system_prompt_matches_python_baseline() {
        assert_eq!(
            SYSTEM_PROMPT,
            "You are a professional writer. Please write a detailed report introduction on the topic."
        );
        assert_eq!(SYSTEM_PROMPT.len(), 88);
    }

    #[test]
    fn messages_snapshot_with_fixed_trace_query_and_date() {
        let messages = generate_introduction_messages(TRACE, QUERY, DATE);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content, SYSTEM_PROMPT);
        assert_eq!(messages[1].role, "user");
        let expected_user = "TRACE_CONTENT\n \nUsing the above latest information, Prepare a detailed report introduction on the topic -- QUERY_X.\n- The introduction should be succinct, well-structured, informative with markdown syntax.\n- As this introduction will be part of a larger report, do NOT include any other sections, which are generally present in a report.\n- The introduction should be preceded by an H1 heading with a suitable topic for the entire report.\n- You must use in-text citation references in apa format and make it with markdown hyperlink placed at the end of the sentence or paragraph that references them like this: ([in-text citation](url)).\nAssume that the current date is December 13, 2026 if required.\n- The output must be written in the same language as the main topic.\n";
        assert_eq!(messages[1].content, expected_user);
        assert_eq!(messages[1].content.len(), 769);
    }

    #[test]
    fn roles_and_interpolated_instructions() {
        let messages = generate_introduction_messages(TRACE, QUERY, DATE);
        let user = &messages[1].content;
        // Trace comes first, verbatim, followed by the space-only line.
        assert!(user.starts_with("TRACE_CONTENT\n \nUsing the above latest information,"));
        assert!(user.contains("introduction on the topic -- QUERY_X."));
        assert!(user.contains("preceded by an H1 heading"));
        assert!(user.contains("do NOT include any other sections"));
        assert!(
            user.contains("- The output must be written in the same language as the main topic.")
        );
        assert!(user.ends_with("main topic.\n"));
        // A different fixed date changes only the date line.
        let other = generate_introduction_messages(TRACE, QUERY, "January 01, 1970");
        assert!(other[1]
            .content
            .contains("Assume that the current date is January 01, 1970 if required."));
        assert_eq!(
            other[1].content.len(),
            user.len() - DATE.len() + "January 01, 1970".len()
        );
    }

    #[test]
    fn now_variant_uses_current_utc_date() {
        let messages = generate_introduction_messages_now(TRACE, QUERY);
        let expected = generate_introduction_messages(TRACE, QUERY, &current_utc_date());
        assert_eq!(messages, expected);
    }
}
