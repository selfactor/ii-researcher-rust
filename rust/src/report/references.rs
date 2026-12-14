//! Report references section (R65).
//!
//! Port of `ReportBuilder._generate_references` and
//! `_generate_references_stream` in
//! `ii_researcher/reasoning/builders/report.py`.
//!
//! Both variants start with the same header and emit one
//! `- [<url>](<url>)` Markdown line per entry, but they group
//! entries differently, exactly as in Python:
//!
//! * Non-streaming ([`generate_references`]) keeps the two
//!   [`ToolHistory`] collections as separate groups: every visited
//!   URL first, then every discovered search URL. A URL present in
//!   both collections therefore appears twice.
//! * Streaming ([`generate_references_stream`]) takes the union of
//!   the two collections, so each distinct URL appears once. It
//!   first emits a `writing_report` update carrying the header
//!   alone, then, per reference line, calls the token callback
//!   with that line and emits a `writing_report` update carrying
//!   the cumulative markdown.
//!
//! Python iterates hash sets, so its line order is not stable.
//! Per the port contract, each group (and the streaming union) is
//! sorted here, which makes the output deterministic while
//! preserving the grouping and deduplication behavior above.

use std::collections::BTreeSet;

use serde_json::{json, Value};

use crate::tools::history::ToolHistory;

/// Header that prefixes every references section.
pub const REFERENCES_HEADER: &str = "\n\n\n## References\n\n";

/// One reference line for `url`: `- [<url>](<url>)\n`.
pub fn reference_line(url: &str) -> String {
    format!("- [{url}]({url})\n")
}

fn sorted<'a>(urls: impl Iterator<Item = &'a String>) -> Vec<&'a str> {
    let mut sorted_urls: Vec<&str> = urls.map(String::as_str).collect();
    sorted_urls.sort_unstable();
    sorted_urls
}

/// Visited URLs in sorted order (stable rendering of the set).
pub fn sorted_visited_urls(history: &ToolHistory) -> Vec<&str> {
    sorted(history.get_visited_urls().iter())
}

/// Discovered search URLs in sorted order.
pub fn sorted_searched_queries(history: &ToolHistory) -> Vec<&str> {
    sorted(history.get_searched_queries().iter())
}

/// The deduplicated union of visited and discovered URLs, sorted.
///
/// This is the entry set (in stable order) used by the streaming
/// variant; a URL in both collections appears exactly once.
pub fn union_references_sorted(history: &ToolHistory) -> Vec<String> {
    history
        .get_visited_urls()
        .iter()
        .chain(history.get_searched_queries().iter())
        .cloned()
        .collect::<BTreeSet<String>>()
        .into_iter()
        .collect()
}

/// Non-streaming references markdown.
///
/// Mirrors `_generate_references`: the header, then one line per
/// visited URL, then one line per discovered search URL. The two
/// groups are kept separate, so a URL recorded in both histories
/// is listed twice. Entries are sorted within each group.
pub fn generate_references(history: &ToolHistory) -> String {
    let mut markdown = String::from(REFERENCES_HEADER);
    for url in sorted_visited_urls(history) {
        markdown.push_str(&reference_line(url));
    }
    for query in sorted_searched_queries(history) {
        markdown.push_str(&reference_line(query));
    }
    markdown
}

/// Cumulative `writing_report` payloads for the streaming variant,
/// in emission order: the header alone first, then the markdown
/// extended by each unioned reference line.
pub fn streaming_reference_updates(history: &ToolHistory) -> Vec<String> {
    let mut updates = vec![REFERENCES_HEADER.to_string()];
    let mut markdown = String::from(REFERENCES_HEADER);
    for url in union_references_sorted(history) {
        markdown.push_str(&reference_line(&url));
        updates.push(markdown.clone());
    }
    updates
}

/// Streaming references markdown.
///
/// Mirrors `_generate_references_stream`: the union of both
/// histories (each URL once, sorted) is appended line by line.
/// When `stream_event` is present it receives
/// `("writing_report", {"final_report": <cumulative>})` first with
/// the header alone and then after every line; when `callback`
/// is present it receives each new reference line as it is added,
/// before that line's cumulative stream update. The callback
/// runs before the stream update for each line, as in Python.
///
/// Python awaits the stream callable and yields to the event
/// loop (`asyncio.sleep(0)`) after each event; queueing through
/// the synchronous closures here has no equivalent yield and
/// needs none.
pub fn generate_references_stream<C, E>(
    history: &ToolHistory,
    mut callback: Option<C>,
    mut stream_event: Option<E>,
) -> String
where
    C: FnMut(&str),
    E: FnMut(&str, Value),
{
    let mut markdown = String::from(REFERENCES_HEADER);
    if let Some(emit) = stream_event.as_mut() {
        emit("writing_report", json!({ "final_report": markdown }));
    }
    for url in union_references_sorted(history) {
        let line = reference_line(&url);
        markdown.push_str(&line);
        if let Some(on_token) = callback.as_mut() {
            on_token(&line);
        }
        if let Some(emit) = stream_event.as_mut() {
            emit("writing_report", json!({ "final_report": markdown }));
        }
    }
    markdown
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history_with(visited: &[&str], searched: &[&str]) -> ToolHistory {
        let mut history = ToolHistory::new();
        history.add_visited_urls(visited.iter().copied());
        history.add_searched_queries(searched.iter().copied());
        history
    }

    #[test]
    fn header_and_line_shape_match_python() {
        assert_eq!(REFERENCES_HEADER, "\n\n\n## References\n\n");
        assert_eq!(
            reference_line("https://example.com"),
            "- [https://example.com](https://example.com)\n"
        );
    }

    #[test]
    fn non_streaming_keeps_separate_groups_sorted() {
        // Insertion order differs from sorted order on purpose.
        let history = history_with(
            &["https://b.example", "https://a.example"],
            &["https://c.example", "https://a.example"],
        );
        // Visited group first, searched group second; the shared
        // URL appears in both groups (Python does not dedupe
        // across groups in the non-streaming variant).
        assert_eq!(
            generate_references(&history),
            "\n\n\n## References\n\n\
             - [https://a.example](https://a.example)\n\
             - [https://b.example](https://b.example)\n\
             - [https://a.example](https://a.example)\n\
             - [https://c.example](https://c.example)\n"
        );
    }

    #[test]
    fn non_streaming_empty_history_is_header_only() {
        assert_eq!(
            generate_references(&ToolHistory::new()),
            "\n\n\n## References\n\n"
        );
    }

    #[test]
    fn streaming_union_dedupes_across_groups_sorted() {
        let history = history_with(
            &["https://b.example", "https://a.example"],
            &["https://c.example", "https://a.example"],
        );
        assert_eq!(
            union_references_sorted(&history),
            vec![
                "https://a.example".to_string(),
                "https://b.example".to_string(),
                "https://c.example".to_string(),
            ]
        );
        assert_eq!(
            generate_references_stream::<fn(&str), fn(&str, Value)>(&history, None, None),
            "\n\n\n## References\n\n\
             - [https://a.example](https://a.example)\n\
             - [https://b.example](https://b.example)\n\
             - [https://c.example](https://c.example)\n"
        );
    }

    #[test]
    fn streaming_updates_start_with_header_then_grow_by_one_line() {
        let history = history_with(
            &["https://b.example", "https://a.example"],
            &["https://a.example"],
        );
        let updates = streaming_reference_updates(&history);
        assert_eq!(
            updates,
            vec![
                "\n\n\n## References\n\n".to_string(),
                "\n\n\n## References\n\n\
                 - [https://a.example](https://a.example)\n"
                    .to_string(),
                "\n\n\n## References\n\n\
                 - [https://a.example](https://a.example)\n\
                 - [https://b.example](https://b.example)\n"
                    .to_string(),
            ]
        );
        // Empty history streams exactly one update: the header.
        assert_eq!(
            streaming_reference_updates(&ToolHistory::new()),
            vec!["\n\n\n## References\n\n".to_string()]
        );
    }

    #[test]
    fn streaming_emits_header_event_first_then_line_then_cumulative() {
        let history = history_with(
            &["https://b.example", "https://a.example"],
            &["search query 1", "https://a.example"],
        );
        use std::cell::RefCell;
        use std::rc::Rc;
        let calls = Rc::new(RefCell::new(Vec::new()));
        let calls_for_event = calls.clone();
        let calls_for_callback = calls.clone();
        let result = generate_references_stream(
            &history,
            Some(move |line: &str| {
                calls_for_callback
                    .borrow_mut()
                    .push(format!("callback:{line}"))
            }),
            Some(move |event_type: &str, data: Value| {
                calls_for_event.borrow_mut().push(format!(
                    "event:{event_type}:{}",
                    data["final_report"].as_str().unwrap()
                ))
            }),
        );
        let calls = calls.borrow().clone();

        let header = "\n\n\n## References\n\n";
        let a_line = "- [https://a.example](https://a.example)\n";
        let b_line = "- [https://b.example](https://b.example)\n";
        let q_line = "- [search query 1](search query 1)\n";
        // Sorted union: https://a... < https://b... < search query 1.
        assert_eq!(
            calls,
            vec![
                format!("event:writing_report:{header}"),
                format!("callback:{a_line}"),
                format!("event:writing_report:{header}{a_line}"),
                format!("callback:{b_line}"),
                format!("event:writing_report:{header}{a_line}{b_line}"),
                format!("callback:{q_line}"),
                format!("event:writing_report:{header}{a_line}{b_line}{q_line}"),
            ]
        );
        assert_eq!(result, format!("{header}{a_line}{b_line}{q_line}"));
    }

    #[test]
    fn streaming_without_event_or_callback_still_returns_union_markdown() {
        let history = history_with(&["https://example.com"], &["https://example.com"]);
        let mut lines: Vec<String> = Vec::new();
        let result = generate_references_stream(
            &history,
            Some(|line: &str| lines.push(line.to_string())),
            None::<fn(&str, Value)>,
        );
        assert_eq!(
            result,
            "\n\n\n## References\n\n- [https://example.com](https://example.com)\n"
        );
        assert_eq!(
            lines,
            vec!["- [https://example.com](https://example.com)\n"]
        );
    }

    #[test]
    fn streaming_empty_history_emits_only_the_header_event() {
        let mut events: Vec<Value> = Vec::new();
        let mut callbacks = 0usize;
        let result = generate_references_stream(
            &ToolHistory::new(),
            Some(|_line: &str| callbacks += 1),
            Some(|event_type: &str, data: Value| {
                assert_eq!(event_type, "writing_report");
                events.push(data);
            }),
        );
        assert_eq!(result, "\n\n\n## References\n\n");
        assert_eq!(callbacks, 0);
        assert_eq!(
            events,
            vec![json!({ "final_report": "\n\n\n## References\n\n" })]
        );
    }
}
