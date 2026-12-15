//! Run-local tool history ported from
//! `ii_researcher/reasoning/tools/tool_history.py`.
//!
//! A `ToolHistory` is created per research run and tracks two separate,
//! deduplicated collections:
//!
//! * URLs of pages actually visited (via `add_visited_urls`), and
//! * URLs discovered in search results (via `add_searched_queries` — the
//!   Python baseline stores result URLs, not query text, in this set).

use std::collections::HashSet;

/// Tracks visited URLs and discovered search URLs for one run.
/// Two instances share no state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolHistory {
    visited_urls: HashSet<String>,
    searched_queries: HashSet<String>,
    pub(crate) search_pass: Option<SearchPass>,
}

/// Evidence from fresh provider requests within a single deeper pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SearchPass {
    pub(crate) succeeded: usize,
    pub(crate) failed: usize,
}

impl ToolHistory {
    /// Create an empty history.
    pub fn new() -> Self {
        ToolHistory::default()
    }

    /// Add URLs to the set of visited URLs. Duplicates are ignored.
    pub fn add_visited_urls<I, S>(&mut self, urls: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.visited_urls.extend(urls.into_iter().map(Into::into));
    }

    /// Add discovered search URLs to the searched set. Duplicates are
    /// ignored. (Despite the Python name, callers pass result URLs here.)
    pub fn add_searched_queries<I, S>(&mut self, queries: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.searched_queries
            .extend(queries.into_iter().map(Into::into));
    }

    /// All visited URLs recorded so far.
    pub fn get_visited_urls(&self) -> &HashSet<String> {
        &self.visited_urls
    }

    /// All discovered search URLs recorded so far.
    pub fn get_searched_queries(&self) -> &HashSet<String> {
        &self.searched_queries
    }

    /// Whether this exact URL has been recorded as visited.
    pub fn is_visited(&self, url: &str) -> bool {
        self.visited_urls.contains(url)
    }

    /// Whether this exact URL has been recorded as discovered by search.
    pub fn was_searched(&self, url: &str) -> bool {
        self.searched_queries.contains(url)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_history_is_empty() {
        let history = ToolHistory::new();
        assert!(history.get_visited_urls().is_empty());
        assert!(history.get_searched_queries().is_empty());
        assert_eq!(ToolHistory::default(), history);
    }

    #[test]
    fn visited_urls_are_deduped() {
        let mut history = ToolHistory::new();
        history.add_visited_urls(["https://example.com"]);
        assert!(history.get_visited_urls().contains("https://example.com"));

        history.add_visited_urls(["https://test1.com", "https://test2.com"]);
        assert!(history.get_visited_urls().contains("https://test1.com"));
        assert!(history.get_visited_urls().contains("https://test2.com"));

        let count = history.get_visited_urls().len();
        history.add_visited_urls(["https://example.com", "https://test1.com"]);
        assert_eq!(history.get_visited_urls().len(), count);
        assert!(history.is_visited("https://example.com"));
        assert!(!history.is_visited("https://other.com"));
    }

    #[test]
    fn searched_queries_are_deduped() {
        let mut history = ToolHistory::new();
        history.add_searched_queries(["python unittest"]);
        assert!(history.get_searched_queries().contains("python unittest"));

        history.add_searched_queries(["data structures", "algorithms"]);
        assert!(history.get_searched_queries().contains("data structures"));
        assert!(history.get_searched_queries().contains("algorithms"));

        let count = history.get_searched_queries().len();
        history.add_searched_queries(["python unittest"]);
        assert_eq!(history.get_searched_queries().len(), count);
        assert!(history.was_searched("algorithms"));
        assert!(!history.was_searched("rust"));
    }

    #[test]
    fn visited_and_searched_collections_are_separate() {
        let mut history = ToolHistory::new();
        history.add_visited_urls(["https://visited.example.com"]);
        history.add_searched_queries(["https://found.example.com"]);

        assert!(history
            .get_visited_urls()
            .contains("https://visited.example.com"));
        assert!(!history
            .get_visited_urls()
            .contains("https://found.example.com"));
        assert!(history
            .get_searched_queries()
            .contains("https://found.example.com"));
        assert!(!history
            .get_searched_queries()
            .contains("https://visited.example.com"));

        // The same string in both collections stays independent per set.
        history.add_searched_queries(["https://visited.example.com"]);
        assert_eq!(history.get_visited_urls().len(), 1);
        assert_eq!(history.get_searched_queries().len(), 2);
    }

    #[test]
    fn two_histories_have_independent_state() {
        let mut first = ToolHistory::new();
        let mut second = ToolHistory::new();

        first.add_visited_urls(["https://example.com"]);
        first.add_searched_queries(["https://search.example.com"]);

        assert_eq!(first.get_visited_urls().len(), 1);
        assert_eq!(first.get_searched_queries().len(), 1);
        assert!(second.get_visited_urls().is_empty());
        assert!(second.get_searched_queries().is_empty());

        second.add_visited_urls(["https://second.example.com"]);
        assert!(!first
            .get_visited_urls()
            .contains("https://second.example.com"));
        assert_eq!(second.get_visited_urls().len(), 1);
    }

    #[test]
    fn accepts_owned_and_borrowed_strings() {
        let mut history = ToolHistory::new();
        history.add_visited_urls(vec![String::from("https://owned.example.com")]);
        history.add_visited_urls(["https://borrowed.example.com"]);
        history.add_searched_queries(vec!["https://found.example.com".to_string()]);
        assert_eq!(history.get_visited_urls().len(), 2);
        assert_eq!(history.get_searched_queries().len(), 1);
    }
}
