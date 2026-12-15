//! Web search tool ported from
//! `ii_researcher/reasoning/tools/web_search.py` (`WebSearchTool`).
//!
//! The tool caps the queries in one call to
//! `AgentConfig.tool.max_search_queries`, passes
//! `max_search_results` and `search_provider` from the run config to a
//! fresh [`SearchClient`] per query, tracks queries already searched
//! (answering repeats with the duplicate-query template instead of
//! searching again), formats each result as a numbered
//! title/URL/snippet block, and records every result URL in the
//! run's [`ToolHistory`] searched set — exactly like the Python tool.
//!
//! Differences from the Python baseline, following the port PRD's
//! per-run state rule: Python keeps `_searched_queries` as class-level
//! state shared by every run, while here the seen-query set lives on
//! the tool instance, so separate runs (and tests) never leak into
//! each other. [`WebSearchTool::reset`] mirrors the Python
//! `reset()` classmethod for one instance.
//!
//! Failure handling matches Python's user-visible output. Provider
//! failures return empty result lists from the adapters, so the
//! tool emits a bare `Query: <q>` line. An unknown configured
//! provider is a typed error at the Rust client layer, but Python's
//! `search()` prints an error and returns an empty dict, which the
//! tool renders as the same bare `Query: <q>` line with no result
//! blocks — never as an error line. Either way the query stays
//! marked as searched, as Python marks it before searching.

use std::collections::HashSet;

use crate::config::settings::AgentConfig;
use crate::reasoning::literals::LiteralValue;
use crate::reasoning::prompts;
use crate::search::SearchClient;

use super::history::ToolHistory;

/// Tool name, matching `WebSearchTool.name`.
pub const NAME: &str = "web_search";

/// Tool description shown to the model, matching
/// `WebSearchTool.description` byte-for-byte.
pub const DESCRIPTION: &str = "Performs a google web search based on your queries (think a Google search) then returns the top search results but only the title, url and a short snippet of the search results. To get the full content of the search results, you MUST use the page_visit tool.";

/// Argument schema description for the `queries` argument, matching
/// `WebSearchTool.argument_schema`.
pub const QUERIES_ARGUMENT_DESCRIPTION: &str =
    "The list of queries to perform. Max 2 queries in style of google search.";

/// Tool return type, matching `WebSearchTool.return_type`. The tool
/// returns text only.
pub const RETURN_TYPE: &str = "string";

/// Suffix the agent appends after search results, matching
/// `WebSearchTool.suffix` (`ConfigConstants.SEARCH_SUFFIX`).
/// [`WebSearchTool::execute`] itself does not append it; dispatch
/// does, as in Python's `agent.execute_action`.
pub const SUFFIX: &str = prompts::SEARCH_SUFFIX;

/// Message returned when a call provides no queries, matching the
/// Python tool's early return.
pub const NO_QUERIES_MESSAGE: &str = "No search queries provided.";

/// Separator line emitted after every result (35 hyphens, as in the
/// Python baseline).
const SEPARATOR: &str = "-----------------------------------";

/// The `queries` argument schema as JSON, mirroring
/// `WebSearchTool.argument_schema`.
pub fn argument_schema() -> serde_json::Value {
    serde_json::json!({
        "queries": {
            "type": "list",
            "description": QUERIES_ARGUMENT_DESCRIPTION,
        }
    })
}

/// Render the tool description block exactly as Python's
/// `BaseTool.format_description` does for this tool, including the
/// single-quoted dict rendering of the argument schema.
pub fn format_description() -> String {
    format!(
        "- {NAME}: {DESCRIPTION}\n    Takes inputs: {{'queries': {{'type': 'list', 'description': '{QUERIES_ARGUMENT_DESCRIPTION}'}}}}\n    Returns an output of type: {RETURN_TYPE}"
    )
}

/// Convert a signed config cap to the non-negative count used for
/// provider result limits. Negative values behave as zero (for
/// SerpAPI that is also Python's visible outcome: its loop breaks
/// immediately). Query caps do not use this helper; they follow
/// Python slice semantics instead (see [`slice_end`]).
fn cap(value: i64) -> usize {
    usize::try_from(value).unwrap_or(0)
}

/// End index of `queries[:cap]` under Python slice semantics:
/// a non-negative cap keeps the first `cap` items, while a
/// negative cap drops that many items from the end (clamped at
/// zero). E.g. cap `-1` over three queries keeps the first two.
fn slice_end(len: usize, cap: i64) -> usize {
    if cap >= 0 {
        usize::try_from(cap).unwrap_or(usize::MAX).min(len)
    } else {
        let drop = usize::try_from(cap.unsigned_abs()).unwrap_or(usize::MAX);
        len.saturating_sub(drop)
    }
}

/// Normalize a raw `queries` argument value the way Python's
/// `kwargs.get("queries", [])` plus slicing and iteration treats
/// it:
///
/// * missing or `None` yields no queries;
/// * a string yields one query per character (`"ab"` searches
///   `"a"` then `"b"`, and the query cap slices the string first);
/// * bytes yield one query per byte value, as Python iterating
///   `bytes` produces ints (rendered here in decimal);
/// * a list/tuple yields its items, strings as-is and other items
///   in their Python string spelling (what Python's f-strings
///   would print);
/// * any other value (dict, set, number, bool, ...) yields no
///   queries. Python would raise `TypeError` slicing those; the
///   port takes the graceful no-queries path instead.
pub fn normalize_queries(value: Option<&LiteralValue>) -> Vec<String> {
    match value {
        None | Some(LiteralValue::None) => Vec::new(),
        Some(LiteralValue::String(s)) => s.chars().map(|c| c.to_string()).collect(),
        Some(LiteralValue::Bytes(bytes)) => bytes.iter().map(|b| b.to_string()).collect(),
        Some(LiteralValue::List(items)) | Some(LiteralValue::Tuple(items)) => items
            .iter()
            .map(|item| match item {
                LiteralValue::String(s) => s.clone(),
                other => other.to_python_string(),
            })
            .collect(),
        Some(_) => Vec::new(),
    }
}

/// The web search tool. Holds the queries already searched in this
/// run and a [`SearchClient`] template; each query clones the
/// template and applies the run config's provider and result cap,
/// mirroring Python's per-query `SearchClient` construction while
/// preserving any injected transport (base URLs, credentials) on the
/// template.
#[derive(Debug, Clone)]
pub struct WebSearchTool {
    searched_queries: HashSet<String>,
    client: SearchClient,
}

impl Default for WebSearchTool {
    /// A tool with a default [`SearchClient`] (provider `tavily`,
    /// limit 10); per-query config values override both at call time.
    fn default() -> Self {
        WebSearchTool::new(SearchClient::new())
    }
}

impl WebSearchTool {
    /// Create a tool searching through `client` (with per-query
    /// config applied on top) and an empty seen-query set.
    pub fn new(client: SearchClient) -> Self {
        WebSearchTool {
            searched_queries: HashSet::new(),
            client,
        }
    }

    /// The client template this tool clones per query.
    pub fn client(&self) -> &SearchClient {
        &self.client
    }

    /// Queries already searched by this tool instance.
    pub fn searched_queries(&self) -> &HashSet<String> {
        &self.searched_queries
    }

    /// Whether this exact query was already searched by this
    /// instance (and would be answered with the duplicate message).
    pub fn has_searched(&self, query: &str) -> bool {
        self.searched_queries.contains(query)
    }

    /// Forget every searched query, mirroring Python's `reset()`.
    /// The next call searches previously seen queries again.
    pub fn reset(&mut self) {
        self.searched_queries.clear();
    }

    /// Execute one search call, mirroring `WebSearchTool.execute`.
    ///
    /// * No queries returns [`NO_QUERIES_MESSAGE`] without searching.
    /// * `config.tool.max_search_queries` caps the call with Python
    ///   slice semantics (`queries[:cap]`): a non-negative cap keeps
    ///   that many leading queries, a negative cap drops that many
    ///   from the end, and a zero cap therefore yields an empty
    ///   string (the emptiness check happens before slicing).
    /// * A query already searched by this instance yields the
    ///   duplicate-query template line and no new search.
    /// * Each new query is marked searched before searching, so a
    ///   failing query is still tracked, as in Python.
    /// * Results are formatted as numbered blocks under a
    ///   `Query: <q>` line and their URLs are added to
    ///   `tool_history`'s searched set when a history is supplied.
    ///   An unknown configured provider renders as a bare
    ///   `Query: <q>` line with no blocks (Python returns `{}`),
    ///   matching the module docs; the typed client error stays
    ///   internal to this layer.
    ///
    /// For raw model arguments (where `queries` may be a string,
    /// which Python slices and iterates per character), callers
    /// should use [`WebSearchTool::execute_literal`] instead.
    pub async fn execute(
        &mut self,
        mut tool_history: Option<&mut ToolHistory>,
        queries: &[String],
        config: &AgentConfig,
    ) -> String {
        if queries.is_empty() {
            return NO_QUERIES_MESSAGE.to_string();
        }

        let take = slice_end(queries.len(), config.tool.max_search_queries);
        let max_results = cap(config.tool.max_search_results);

        let mut result = String::new();
        let deeper = tool_history
            .as_ref()
            .is_some_and(|history| history.search_pass.is_some());
        for query in queries.iter().take(take) {
            let query_key = if deeper {
                query
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase()
            } else {
                query.clone()
            };
            if deeper && query_key.is_empty() {
                continue;
            }
            if self.searched_queries.contains(&query_key) {
                result.push_str(&prompts::duplicate_query_message(query));
                result.push('\n');
                continue;
            }

            // Mark before searching: Python adds the query inside
            // its try block ahead of the search, so failures still
            // count as searched.
            self.searched_queries.insert(query_key);

            let client = self
                .client
                .clone()
                .with_query(query.clone())
                .with_max_results(max_results)
                .with_provider(config.tool.search_provider.clone());

            // Unknown provider: the typed client error stays
            // internal. Python's search() returns {} there, so the
            // user-visible output is a bare Query line with no
            // result blocks and no recorded URLs.
            let response = client.search_checked(None, None).await.ok().flatten();
            if let Some(pass) = tool_history
                .as_deref_mut()
                .and_then(|history| history.search_pass.as_mut())
            {
                if response.is_some() {
                    pass.succeeded += 1;
                } else {
                    pass.failed += 1;
                }
            }
            result.push_str(&format!("Query: {query}\n"));
            if deeper && response.is_none() {
                result.push_str("Search provider failed to return usable results.\n");
            }
            let results = response.unwrap_or_default();
            for (index, item) in results.iter().enumerate() {
                result.push_str(&format!(
                    "Output {}:\nTitle: {}\nURL: {}\nSnippet: {}\n{SEPARATOR}\n",
                    index + 1,
                    item.title,
                    item.url,
                    item.content,
                ));
            }
            if let Some(history) = tool_history.as_deref_mut() {
                history.add_searched_queries(results.iter().map(|item| item.url.clone()));
            }
        }
        result
    }

    /// Execute one search call from a raw model `queries` argument,
    /// normalizing it with [`normalize_queries`] first. This is the
    /// entry point for argument-driven callers (registry/dispatch):
    /// a string argument such as `"ab"` searches `"a"` then `"b"`
    /// (sliced by the query cap before iteration), exactly like
    /// Python. A missing argument behaves like Python's
    /// `kwargs.get("queries", [])`.
    pub async fn execute_literal(
        &mut self,
        tool_history: Option<&mut ToolHistory>,
        queries: Option<&LiteralValue>,
        config: &AgentConfig,
    ) -> String {
        let normalized = normalize_queries(queries);
        self.execute(tool_history, &normalized, config).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::test_support::StubServer;

    /// Tavily body carrying the same two results the Python test
    /// suite mocks (`test_web_search.py`).
    const RESULTS_BODY: &str = r#"{"results":[{"title":"Test Title 1","url":"https://test1.com","content":"Test content 1"},{"title":"Test Title 2","url":"https://test2.com","content":"Test content 2"}]}"#;

    const SINGLE_RESULT_OUTPUT: &str = "Query: test query\n\
        Output 1:\n\
        Title: Test Title 1\n\
        URL: https://test1.com\n\
        Snippet: Test content 1\n\
        -----------------------------------\n\
        Output 2:\n\
        Title: Test Title 2\n\
        URL: https://test2.com\n\
        Snippet: Test content 2\n\
        -----------------------------------\n";

    fn tavily_config() -> AgentConfig {
        let mut config = AgentConfig::default();
        config.tool.search_provider = "tavily".to_string();
        config
    }

    fn tool_for(stub: &StubServer) -> WebSearchTool {
        WebSearchTool::new(
            SearchClient::new()
                .with_tavily_base_url(stub.base_url.clone())
                .with_tavily_api_key("test-tavily-key"),
        )
    }

    fn queries(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[tokio::test]
    async fn depth_search_distinguishes_empty_results_from_failure() {
        use crate::tools::history::SearchPass;

        for (status, body, expected) in [
            (
                200,
                r#"{"results":[]}"#,
                SearchPass {
                    succeeded: 1,
                    failed: 0,
                },
            ),
            (
                503,
                "unavailable",
                SearchPass {
                    succeeded: 0,
                    failed: 1,
                },
            ),
        ] {
            let stub = StubServer::start(status, body).await;
            let mut tool = tool_for(&stub);
            let mut history = ToolHistory::new();
            history.search_pass = Some(SearchPass::default());
            for query in ["  depth Search  ", "depth search"] {
                tool.execute(Some(&mut history), &[query.into()], &tavily_config())
                    .await;
            }
            assert_eq!(stub.hits(), 1);
            assert_eq!(history.search_pass, Some(expected));
            assert!(history.get_searched_queries().is_empty());
        }
    }

    #[test]
    fn metadata_matches_python_tool() {
        assert_eq!(NAME, "web_search");
        assert_eq!(
            DESCRIPTION,
            "Performs a google web search based on your queries (think a Google search) then returns the top search results but only the title, url and a short snippet of the search results. To get the full content of the search results, you MUST use the page_visit tool."
        );
        assert_eq!(RETURN_TYPE, "string");
        assert_eq!(SUFFIX, prompts::SEARCH_SUFFIX);
        assert_eq!(SEPARATOR.len(), 35);
        let schema = argument_schema();
        assert_eq!(schema["queries"]["type"], "list");
        assert_eq!(
            schema["queries"]["description"],
            "The list of queries to perform. Max 2 queries in style of google search."
        );
    }

    #[test]
    fn format_description_matches_python_rendering() {
        let expected = "- web_search: Performs a google web search based on your queries (think a Google search) then returns the top search results but only the title, url and a short snippet of the search results. To get the full content of the search results, you MUST use the page_visit tool.\n    Takes inputs: {'queries': {'type': 'list', 'description': 'The list of queries to perform. Max 2 queries in style of google search.'}}\n    Returns an output of type: string";
        assert_eq!(format_description(), expected);
    }

    #[tokio::test]
    async fn no_queries_returns_message_without_searching() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let result = tool.execute(None, &[], &tavily_config()).await;
        assert_eq!(result, "No search queries provided.");
        assert_eq!(stub.hits(), 0);
        assert!(tool.searched_queries().is_empty());
        stub.stop();
    }

    #[tokio::test]
    async fn single_query_formats_numbered_results() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let result = tool
            .execute(None, &queries(&["test query"]), &tavily_config())
            .await;
        assert_eq!(result, SINGLE_RESULT_OUTPUT);
        assert_eq!(stub.hits(), 1);
        // The run config's result cap (default 4) reaches the provider.
        let captured = stub.captured();
        assert_eq!(captured.len(), 1);
        assert!(captured[0].contains("\"max_results\":4"), "{}", captured[0]);
        assert!(tool.has_searched("test query"));
        stub.stop();
    }

    #[tokio::test]
    async fn multiple_queries_each_produce_a_block() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let result = tool
            .execute(
                None,
                &queries(&["test query 1", "test query 2"]),
                &tavily_config(),
            )
            .await;
        assert!(result.contains("Query: test query 1\n"), "{result}");
        assert!(result.contains("Query: test query 2\n"), "{result}");
        assert_eq!(stub.hits(), 2);
        assert!(tool.has_searched("test query 1"));
        assert!(tool.has_searched("test query 2"));
        stub.stop();
    }

    #[tokio::test]
    async fn query_cap_drops_excess_queries() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        // Default cap is 2; pass cap + 3 queries like the Python test.
        let excess = queries(&["query0", "query1", "query2", "query3", "query4"]);
        let result = tool.execute(None, &excess, &tavily_config()).await;
        assert!(result.contains("Query: query0\n"), "{result}");
        assert!(result.contains("Query: query1\n"), "{result}");
        assert!(!result.contains("query2"), "{result}");
        assert_eq!(stub.hits(), 2);
        assert!(tool.has_searched("query0"));
        assert!(tool.has_searched("query1"));
        assert!(!tool.has_searched("query2"));
        assert!(!tool.has_searched("query3"));
        assert!(!tool.has_searched("query4"));
        stub.stop();
    }

    #[tokio::test]
    async fn zero_query_cap_yields_empty_result() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let mut config = tavily_config();
        config.tool.max_search_queries = 0;
        let result = tool.execute(None, &queries(&["test query"]), &config).await;
        // Python checks emptiness before slicing, so a zero cap
        // returns the empty accumulated string, not the no-queries
        // message.
        assert_eq!(result, "");
        assert_eq!(stub.hits(), 0);
        assert!(tool.searched_queries().is_empty());
        stub.stop();
    }

    #[tokio::test]
    async fn duplicate_query_in_later_call_skips_search() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let config = tavily_config();
        let first = tool.execute(None, &queries(&["test query"]), &config).await;
        assert_eq!(first, SINGLE_RESULT_OUTPUT);

        let second = tool.execute(None, &queries(&["test query"]), &config).await;
        assert_eq!(
            second,
            "I have already searched for this query: test query. Please don't search for it again.\n"
        );
        assert_eq!(stub.hits(), 1);
        stub.stop();
    }

    #[tokio::test]
    async fn duplicate_query_within_one_call_skips_second_search() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let result = tool
            .execute(
                None,
                &queries(&["test query", "test query"]),
                &tavily_config(),
            )
            .await;
        let expected = format!(
            "{SINGLE_RESULT_OUTPUT}I have already searched for this query: test query. Please don't search for it again.\n"
        );
        assert_eq!(result, expected);
        assert_eq!(stub.hits(), 1);
        stub.stop();
    }

    #[tokio::test]
    async fn result_urls_are_recorded_in_tool_history() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let mut history = ToolHistory::new();
        let _ = tool
            .execute(
                Some(&mut history),
                &queries(&["test query"]),
                &tavily_config(),
            )
            .await;
        assert!(history.get_searched_queries().contains("https://test1.com"));
        assert!(history.get_searched_queries().contains("https://test2.com"));
        assert_eq!(history.get_searched_queries().len(), 2);
        assert!(history.get_visited_urls().is_empty());
        stub.stop();
    }

    #[tokio::test]
    async fn empty_results_yield_query_line_only() {
        let stub = StubServer::start(200, r#"{"results":[]}"#).await;
        let mut tool = tool_for(&stub);
        let mut history = ToolHistory::new();
        let result = tool
            .execute(
                Some(&mut history),
                &queries(&["test query"]),
                &tavily_config(),
            )
            .await;
        assert_eq!(result, "Query: test query\n");
        assert!(history.get_searched_queries().is_empty());
        assert!(tool.has_searched("test query"));
        stub.stop();
    }

    #[tokio::test]
    async fn provider_failure_yields_empty_results_not_error_line() {
        // Provider failures (e.g. HTTP 500) return an empty list from
        // the adapter, so the tool emits the query line with no
        // blocks, exactly as Python's providers return [].
        let stub = StubServer::start(500, r#"{"error":"boom"}"#).await;
        let mut tool = tool_for(&stub);
        let result = tool
            .execute(None, &queries(&["test query"]), &tavily_config())
            .await;
        assert_eq!(result, "Query: test query\n");
        assert!(tool.has_searched("test query"));
        stub.stop();
    }

    #[tokio::test]
    async fn unknown_provider_renders_query_line_without_results() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let mut config = tavily_config();
        config.tool.search_provider = "bogus".to_string();
        let mut history = ToolHistory::new();
        let result = tool
            .execute(Some(&mut history), &queries(&["test query"]), &config)
            .await;
        // Python's search() returns {} for an unknown provider, so
        // the tool-visible output is a bare Query line — the typed
        // client error must not leak into the result text.
        assert_eq!(result, "Query: test query\n");
        assert_eq!(stub.hits(), 0);
        // Python marks the query before searching, so the failure
        // still counts as searched; history gains no URLs.
        assert!(tool.has_searched("test query"));
        assert!(history.get_searched_queries().is_empty());
        stub.stop();
    }

    #[tokio::test]
    async fn result_cap_from_config_reaches_provider() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let mut config = tavily_config();
        config.tool.max_search_results = 7;
        let _ = tool.execute(None, &queries(&["test query"]), &config).await;
        let captured = stub.captured();
        assert_eq!(captured.len(), 1);
        assert!(captured[0].contains("\"max_results\":7"), "{}", captured[0]);
        stub.stop();
    }

    #[tokio::test]
    async fn reset_clears_seen_queries() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let config = tavily_config();
        let _ = tool.execute(None, &queries(&["test query"]), &config).await;
        assert_eq!(tool.searched_queries().len(), 1);

        tool.reset();
        assert!(tool.searched_queries().is_empty());

        let second = tool.execute(None, &queries(&["test query"]), &config).await;
        assert_eq!(second, SINGLE_RESULT_OUTPUT);
        assert_eq!(stub.hits(), 2);
        stub.stop();
    }

    #[tokio::test]
    async fn two_instances_have_independent_seen_queries() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let config = tavily_config();
        let mut first = tool_for(&stub);
        let mut second = tool_for(&stub);

        let _ = first
            .execute(None, &queries(&["test query"]), &config)
            .await;
        assert!(first.has_searched("test query"));
        assert!(!second.has_searched("test query"));

        // The second instance searches again instead of answering
        // with the duplicate message (per-run state, unlike
        // Python's class-level set).
        let result = second
            .execute(None, &queries(&["test query"]), &config)
            .await;
        assert_eq!(result, SINGLE_RESULT_OUTPUT);
        assert_eq!(stub.hits(), 2);
        stub.stop();
    }

    #[tokio::test]
    async fn negative_query_cap_drops_from_the_end() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let mut config = tavily_config();
        // Python slice semantics: queries[:-1] over three items
        // keeps the first two and drops the last.
        config.tool.max_search_queries = -1;
        let result = tool
            .execute(None, &queries(&["q1", "q2", "q3"]), &config)
            .await;
        assert!(result.contains("Query: q1\n"), "{result}");
        assert!(result.contains("Query: q2\n"), "{result}");
        assert!(!result.contains("q3"), "{result}");
        assert_eq!(stub.hits(), 2);
        assert!(tool.has_searched("q1"));
        assert!(tool.has_searched("q2"));
        assert!(!tool.has_searched("q3"));
        stub.stop();
    }

    #[tokio::test]
    async fn negative_query_cap_beyond_length_yields_empty_result() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let mut config = tavily_config();
        config.tool.max_search_queries = -9;
        let result = tool.execute(None, &queries(&["q1", "q2"]), &config).await;
        assert_eq!(result, "");
        assert_eq!(stub.hits(), 0);
        assert!(tool.searched_queries().is_empty());
        stub.stop();
    }

    #[test]
    fn normalize_queries_matches_python_iteration() {
        // Missing / None -> no queries (Python kwargs.get default
        // plus the falsiness check).
        assert!(normalize_queries(None).is_empty());
        assert!(normalize_queries(Some(&LiteralValue::None)).is_empty());
        // String -> one query per character.
        assert_eq!(
            normalize_queries(Some(&LiteralValue::String("ab".to_string()))),
            ["a", "b"]
        );
        assert!(normalize_queries(Some(&LiteralValue::String(String::new()))).is_empty());
        // Bytes -> one decimal query per byte value.
        assert_eq!(
            normalize_queries(Some(&LiteralValue::Bytes(b"ab".to_vec()))),
            ["97", "98"]
        );
        // List/tuple -> items; strings as-is, others in Python
        // string spelling.
        assert_eq!(
            normalize_queries(Some(&LiteralValue::List(vec![
                LiteralValue::String("a".to_string()),
                LiteralValue::Int(5),
                LiteralValue::Bool(true),
                LiteralValue::None,
                LiteralValue::Float(1.5),
            ]))),
            ["a", "5", "True", "None", "1.5"]
        );
        assert_eq!(
            normalize_queries(Some(&LiteralValue::Tuple(vec![LiteralValue::String(
                "x".to_string()
            )]))),
            ["x"]
        );
        // Other types: Python raises TypeError slicing; the port
        // yields no queries.
        assert!(normalize_queries(Some(&LiteralValue::Int(5))).is_empty());
        assert!(normalize_queries(Some(&LiteralValue::Bool(true))).is_empty());
        assert!(normalize_queries(Some(&LiteralValue::Dict(vec![]))).is_empty());
    }

    #[tokio::test]
    async fn execute_literal_string_argument_searches_each_character() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        // Python: queries="ab" slices to "ab" and iterates "a", "b".
        let argument = LiteralValue::String("ab".to_string());
        let result = tool
            .execute_literal(None, Some(&argument), &tavily_config())
            .await;
        let blocks = SINGLE_RESULT_OUTPUT
            .strip_prefix("Query: test query\n")
            .unwrap();
        assert_eq!(result, format!("Query: a\n{blocks}Query: b\n{blocks}"));
        assert_eq!(stub.hits(), 2);
        assert!(tool.has_searched("a"));
        assert!(tool.has_searched("b"));
        stub.stop();
    }

    #[tokio::test]
    async fn execute_literal_string_argument_respects_query_cap_slice() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        // Default cap 2: "abc"[:2] == "ab", so "c" is never searched.
        let argument = LiteralValue::String("abc".to_string());
        let result = tool
            .execute_literal(None, Some(&argument), &tavily_config())
            .await;
        assert!(result.contains("Query: a\n"), "{result}");
        assert!(result.contains("Query: b\n"), "{result}");
        assert!(!result.contains("Query: c"), "{result}");
        assert_eq!(stub.hits(), 2);
        assert!(tool.has_searched("a"));
        assert!(tool.has_searched("b"));
        assert!(!tool.has_searched("c"));
        stub.stop();
    }

    #[tokio::test]
    async fn execute_literal_missing_argument_reports_no_queries() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let result = tool.execute_literal(None, None, &tavily_config()).await;
        assert_eq!(result, "No search queries provided.");
        assert_eq!(stub.hits(), 0);
        stub.stop();
    }

    #[tokio::test]
    async fn execute_literal_list_argument_searches_items() {
        let stub = StubServer::start(200, RESULTS_BODY).await;
        let mut tool = tool_for(&stub);
        let argument = LiteralValue::List(vec![LiteralValue::String("test query".to_string())]);
        let result = tool
            .execute_literal(None, Some(&argument), &tavily_config())
            .await;
        assert_eq!(result, SINGLE_RESULT_OUTPUT);
        assert_eq!(stub.hits(), 1);
        stub.stop();
    }
}
