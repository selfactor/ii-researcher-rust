//! Page-visit tool ported from
//! `ii_researcher/reasoning/tools/web_scraper.py`
//! (`WebScraperTool`, registered as `page_visit`).
//!
//! The tool caps the URLs in one call to
//! `AgentConfig.tool.max_urls_to_visit`, answers URLs this run has
//! already visited with the duplicate-URL template instead of
//! visiting again, visits the remaining URLs concurrently through
//! a fresh [`ScrapeClient`] per URL (Python constructs
//! `ScrapeClient(query=question)` inside every `_scrape_url`),
//! formats each visit as a `Title:`/`URL:`/`Content:` block, and
//! records every visited URL in the run's [`ToolHistory`] —
//! exactly like the Python tool.
//!
//! Differences from the Python baseline, following the port PRD's
//! per-run state rule: Python keeps `_visited_urls` as class-level
//! state shared by every run, while here the visited set lives on
//! the tool instance, so separate runs (and tests) never leak into
//! each other. [`PageVisitTool::reset`] mirrors the Python
//! `reset()` classmethod for one instance.
//!
//! Output ordering matches Python's `asyncio.gather` shape
//! precisely: duplicate-URL lines are appended first (in input
//! order, during the pre-scan), then visit results in input order
//! of the non-duplicate URLs, however the concurrent visits
//! finish. A URL is marked visited before its visit starts, so a
//! failed visit still counts as visited, as in Python.
//!
//! Failure handling matches Python's user-visible strings: the
//! per-visit error categories render as `Network error while
//! scraping URL '<url>': <msg>`, `Invalid URL '<url>': <msg>`, or
//! `Unexpected error while scraping URL '<url>': <msg>`, and a
//! visit task that itself fails (Python's `return_exceptions`
//! gather branch) renders as `Error scraping URL: <msg>`. The
//! production [`PageVisitScraper`] is [`ScrapeClient`], whose
//! `scrape` already maps fetch/compression failures to the
//! unavailable-page fallback page; the error categories serve
//! injected visitors and mirror `_scrape_url`'s `except` arms.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use crate::config::settings::AgentConfig;
use crate::reasoning::literals::LiteralValue;
use crate::reasoning::prompts;
use crate::scrape::client::ScrapeClient;
use crate::scrape::CompressedPageData;

use super::history::ToolHistory;
use super::web_search;

/// Tool name, matching `WebScraperTool.name`.
pub const NAME: &str = "page_visit";

/// Tool description shown to the model, matching
/// `WebScraperTool.description` byte-for-byte.
pub const DESCRIPTION: &str = "Retrieves the content of a webpage by accessing the specified URL. This tool simulates a visit to the website and returns the full HTML source code of the page as a string";

/// Argument schema description for the `urls` argument, matching
/// `WebScraperTool.argument_schema`.
pub const URLS_ARGUMENT_DESCRIPTION: &str = "The list of urls to visit. Max 3 urls.";

/// Tool return type, matching `WebScraperTool.return_type`. The
/// tool returns text only.
pub const RETURN_TYPE: &str = "string";

/// Suffix the agent appends after visit results, matching
/// `WebScraperTool.suffix`. Python sets it to
/// `ConfigConstants.SEARCH_SUFFIX` (not `PAGE_VISIT_SUFFIX`), and
/// the port preserves that baseline behavior.
/// [`PageVisitTool::execute`] itself does not append it; dispatch
/// does, as in Python's `agent.execute_action`.
pub const SUFFIX: &str = prompts::SEARCH_SUFFIX;

/// Message returned when a call provides no URLs, matching the
/// Python tool's early return.
pub const NO_URLS_MESSAGE: &str = "No URLs provided.";

/// Separator line emitted after every visit (35 hyphens, as in
/// the Python baseline).
const SEPARATOR: &str = "-----------------------------------";

/// The `urls` argument schema as JSON, mirroring
/// `WebScraperTool.argument_schema`.
pub fn argument_schema() -> serde_json::Value {
    serde_json::json!({
        "urls": {
            "type": "list",
            "description": URLS_ARGUMENT_DESCRIPTION,
        }
    })
}

/// Render the tool description block exactly as Python's
/// `BaseTool.format_description` does for this tool, including
/// the single-quoted dict rendering of the argument schema.
pub fn format_description() -> String {
    format!(
        "- {NAME}: {DESCRIPTION}\n    Takes inputs: {{'urls': {{'type': 'list', 'description': '{URLS_ARGUMENT_DESCRIPTION}'}}}}\n    Returns an output of type: {RETURN_TYPE}"
    )
}

/// End index of `urls[:cap]` under Python slice semantics: a
/// non-negative cap keeps the first `cap` items, while a negative
/// cap drops that many items from the end (clamped at zero). Same
/// rule as the web-search tool's query cap.
fn slice_end(len: usize, cap: i64) -> usize {
    if cap >= 0 {
        usize::try_from(cap).unwrap_or(usize::MAX).min(len)
    } else {
        let drop = usize::try_from(cap.unsigned_abs()).unwrap_or(usize::MAX);
        len.saturating_sub(drop)
    }
}

/// One failed visit, categorized the way `_scrape_url`'s `except`
/// arms categorize Python exceptions. The payload is the inner
/// error message (Python's `str(e)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScrapeVisitError {
    /// `ConnectionError` / `TimeoutError` in Python.
    Network(String),
    /// `ValueError` (invalid URL) in Python.
    InvalidUrl(String),
    /// Any other exception in Python.
    Unexpected(String),
}

impl ScrapeVisitError {
    /// The inner error message.
    pub fn message(&self) -> &str {
        match self {
            ScrapeVisitError::Network(message)
            | ScrapeVisitError::InvalidUrl(message)
            | ScrapeVisitError::Unexpected(message) => message,
        }
    }
}

impl fmt::Display for ScrapeVisitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message())
    }
}

impl std::error::Error for ScrapeVisitError {}

/// Performs one page visit for the tool: fetch and compress `url`
/// in the context of `question`. The production implementation is
/// [`ScrapeClient`] (cloned with the question per visit, as
/// Python constructs a fresh client per URL); tests inject fakes
/// returning fixed pages or categorized failures.
#[async_trait::async_trait]
pub trait PageVisitScraper: Send + Sync {
    /// Visit `url` for `question`, returning the compressed page
    /// with raw content, title, and content.
    async fn visit(
        &self,
        url: &str,
        question: &str,
    ) -> Result<CompressedPageData, ScrapeVisitError>;
}

#[async_trait::async_trait]
impl PageVisitScraper for ScrapeClient {
    async fn visit(
        &self,
        url: &str,
        question: &str,
    ) -> Result<CompressedPageData, ScrapeVisitError> {
        // `ScrapeClient::scrape` never fails: fetch/compression
        // problems arrive as the unavailable-page fallback page,
        // which formats like any other visit result below.
        Ok(self.clone().with_query(question).scrape(url).await)
    }
}

/// Normalize a raw `question` argument the way Python's
/// `kwargs.get("question", "")` reaches `ScrapeClient(query=...)`:
/// a string is taken as-is, any other present value uses its
/// Python string spelling, and a missing/`None` value is empty.
pub fn normalize_question(value: Option<&LiteralValue>) -> String {
    match value {
        None | Some(LiteralValue::None) => String::new(),
        Some(LiteralValue::String(s)) => s.clone(),
        Some(other) => other.to_python_string(),
    }
}

/// Format one successful visit exactly as `_scrape_url` does:
/// a `Title:` line only when the title is non-empty, then `URL:`,
/// `Content:`, and the separator line. Raw content is dropped.
pub fn format_scrape_result(page: &CompressedPageData) -> String {
    let mut result = String::new();
    if !page.title.is_empty() {
        result.push_str(&format!("Title: {}\n", page.title));
    }
    result.push_str(&format!("URL: {}\n", page.url));
    result.push_str(&format!("Content: {}\n", page.content));
    result.push_str(SEPARATOR);
    result.push('\n');
    result
}

/// Format one failed visit exactly as `_scrape_url`'s `except`
/// arms do.
pub fn format_scrape_error(url: &str, error: &ScrapeVisitError) -> String {
    match error {
        ScrapeVisitError::Network(message) => {
            format!("Network error while scraping URL '{url}': {message}\n")
        }
        ScrapeVisitError::InvalidUrl(message) => {
            format!("Invalid URL '{url}': {message}\n")
        }
        ScrapeVisitError::Unexpected(message) => {
            format!("Unexpected error while scraping URL '{url}': {message}\n")
        }
    }
}

/// Visit one URL through `scraper` and format the outcome (success
/// or categorized failure) as `_scrape_url` returns it.
async fn scrape_url(scraper: &Arc<dyn PageVisitScraper>, url: &str, question: &str) -> String {
    match scraper.visit(url, question).await {
        Ok(page) => format_scrape_result(&page),
        Err(error) => format_scrape_error(url, &error),
    }
}

/// The page-visit tool. Holds the URLs already visited in this
/// run and the visitor used for new ones; each new URL visits
/// through a fresh question-scoped clone of the visitor, mirroring
/// Python's per-URL `ScrapeClient(query=question)`.
pub struct PageVisitTool {
    visited_urls: HashSet<String>,
    scraper: Arc<dyn PageVisitScraper>,
}

impl Default for PageVisitTool {
    /// A tool visiting through a default [`ScrapeClient`] template
    /// (compressor assembled from the environment/defaults).
    fn default() -> Self {
        Self::from_scrape_client(ScrapeClient::default_template())
    }
}

impl PageVisitTool {
    /// Create a tool visiting through `scraper`, with no URLs
    /// visited yet.
    pub fn new(scraper: Arc<dyn PageVisitScraper>) -> Self {
        PageVisitTool {
            visited_urls: HashSet::new(),
            scraper,
        }
    }

    /// Create a tool visiting through the `template` scrape
    /// client (cloned with the run question per URL).
    pub fn from_scrape_client(template: ScrapeClient) -> Self {
        Self::new(Arc::new(template))
    }

    /// URLs already visited by this tool instance.
    pub fn visited_urls(&self) -> &HashSet<String> {
        &self.visited_urls
    }

    /// Whether this exact URL was already visited by this
    /// instance (and would be answered with the duplicate
    /// message).
    pub fn has_visited(&self, url: &str) -> bool {
        self.visited_urls.contains(url)
    }

    /// Forget every visited URL, mirroring Python's `reset()`.
    /// The next call visits previously seen URLs again.
    pub fn reset(&mut self) {
        self.visited_urls.clear();
    }

    /// Execute one visit call, mirroring `WebScraperTool.execute`.
    ///
    /// * No URLs returns [`NO_URLS_MESSAGE`] without visiting.
    /// * `config.tool.max_urls_to_visit` caps the call with Python
    ///   slice semantics (`urls[:cap]`): a non-negative cap keeps
    ///   that many leading URLs, a negative cap drops that many
    ///   from the end, and a zero cap therefore yields an empty
    ///   string (the emptiness check happens before slicing).
    /// * A URL already visited by this instance yields the
    ///   duplicate-URL template line and no new visit.
    /// * Each new URL is marked visited before visiting, so a
    ///   failing visit is still tracked, as in Python.
    /// * Remaining URLs are visited concurrently; their formatted
    ///   results are appended after any duplicate lines, in input
    ///   order. Every visited URL (cumulative for this instance)
    ///   is recorded in `tool_history` when one is supplied.
    ///
    /// For raw model arguments (where `urls` may be a string,
    /// which Python slices and iterates per character), callers
    /// should use [`PageVisitTool::execute_literal`] instead.
    pub async fn execute(
        &mut self,
        tool_history: Option<&mut ToolHistory>,
        urls: &[String],
        question: &str,
        config: &AgentConfig,
    ) -> String {
        if urls.is_empty() {
            return NO_URLS_MESSAGE.to_string();
        }

        let take = slice_end(urls.len(), config.tool.max_urls_to_visit);

        let mut result = String::new();
        let mut pending: Vec<String> = Vec::new();
        for url in urls.iter().take(take) {
            if self.visited_urls.contains(url) {
                result.push_str(&prompts::duplicate_url_message(url));
                result.push('\n');
                continue;
            }
            // Mark before visiting: Python adds the URL ahead of
            // creating its scrape task, so failures (and repeats
            // within this same call) still count as visited.
            self.visited_urls.insert(url.clone());
            pending.push(url.clone());
        }

        if !pending.is_empty() {
            // Visit concurrently like `asyncio.gather`; handles
            // stay in input order so output order is preserved
            // however visits finish. A panicked task lands in its
            // own slot as Python's `return_exceptions` branch
            // (`Error scraping URL: <msg>`).
            let mut handles = Vec::with_capacity(pending.len());
            for url in &pending {
                let scraper = self.scraper.clone();
                let url = url.clone();
                let question = question.to_string();
                handles.push(tokio::spawn(async move {
                    scrape_url(&scraper, &url, &question).await
                }));
            }
            for handle in handles {
                match handle.await {
                    Ok(formatted) => result.push_str(&formatted),
                    Err(error) => result.push_str(&format!("Error scraping URL: {error}\n")),
                }
            }
        }

        if let Some(history) = tool_history {
            history.add_visited_urls(self.visited_urls.iter().cloned());
        }
        result
    }

    /// Execute one visit call from raw model arguments,
    /// normalizing `urls` with [`web_search::normalize_queries`]
    /// and `question` with [`normalize_question`] first. This is
    /// the entry point for argument-driven callers
    /// (registry/dispatch): a string `urls` argument such as
    /// `"ab"` visits `"a"` then `"b"` (sliced by the URL cap
    /// before iteration), exactly like Python. A missing `urls`
    /// argument behaves like Python's `kwargs.get("urls", [])`.
    pub async fn execute_literal(
        &mut self,
        tool_history: Option<&mut ToolHistory>,
        urls: Option<&LiteralValue>,
        question: Option<&LiteralValue>,
        config: &AgentConfig,
    ) -> String {
        let normalized_urls = web_search::normalize_queries(urls);
        let normalized_question = normalize_question(question);
        self.execute(tool_history, &normalized_urls, &normalized_question, config)
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;
    use crate::scrape::client::unavailable_page;

    type VisitCalls = Arc<Mutex<Vec<(String, String)>>>;

    type VisitResponder =
        dyn Fn(&str) -> Result<CompressedPageData, ScrapeVisitError> + Send + Sync;

    /// Visitor recording every `(url, question)` call and answering
    /// through a fixed responder, optionally delaying per URL.
    struct FakeVisitor {
        calls: VisitCalls,
        responder: Arc<VisitResponder>,
        delay: Arc<dyn Fn(&str) -> Duration + Send + Sync>,
    }

    impl FakeVisitor {
        fn new(
            responder: impl Fn(&str) -> Result<CompressedPageData, ScrapeVisitError>
                + Send
                + Sync
                + 'static,
        ) -> Self {
            FakeVisitor {
                calls: Arc::new(Mutex::new(Vec::new())),
                responder: Arc::new(responder),
                delay: Arc::new(|_| Duration::ZERO),
            }
        }

        fn with_delay(mut self, delay: impl Fn(&str) -> Duration + Send + Sync + 'static) -> Self {
            self.delay = Arc::new(delay);
            self
        }
    }

    #[async_trait::async_trait]
    impl PageVisitScraper for FakeVisitor {
        async fn visit(
            &self,
            url: &str,
            question: &str,
        ) -> Result<CompressedPageData, ScrapeVisitError> {
            self.calls
                .lock()
                .expect("calls")
                .push((url.to_string(), question.to_string()));
            let delay = (self.delay)(url);
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            (self.responder)(url)
        }
    }

    fn ok_page(url: &str) -> CompressedPageData {
        CompressedPageData {
            url: url.to_string(),
            raw_content: "<html><body>raw</body></html>".to_string(),
            title: "Example Domain".to_string(),
            content: "This domain is for use in illustrative examples.".to_string(),
        }
    }

    fn tool_with(
        responder: impl Fn(&str) -> Result<CompressedPageData, ScrapeVisitError> + Send + Sync + 'static,
    ) -> (PageVisitTool, VisitCalls) {
        let visitor = FakeVisitor::new(responder);
        let calls = visitor.calls.clone();
        (PageVisitTool::new(Arc::new(visitor)), calls)
    }

    fn tool() -> (PageVisitTool, VisitCalls) {
        tool_with(|url| Ok(ok_page(url)))
    }

    fn urls(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    fn block(url: &str) -> String {
        format!(
            "Title: Example Domain\nURL: {url}\n\
             Content: This domain is for use in illustrative examples.\n\
             {SEPARATOR}\n"
        )
    }

    #[test]
    fn metadata_matches_python_tool() {
        assert_eq!(NAME, "page_visit");
        assert_eq!(
            DESCRIPTION,
            "Retrieves the content of a webpage by accessing the specified URL. This tool simulates a visit to the website and returns the full HTML source code of the page as a string"
        );
        assert_eq!(RETURN_TYPE, "string");
        assert_eq!(SUFFIX, prompts::SEARCH_SUFFIX);
        assert_ne!(SUFFIX, prompts::PAGE_VISIT_SUFFIX);
        assert_eq!(SEPARATOR.len(), 35);
        let schema = argument_schema();
        assert_eq!(schema["urls"]["type"], "list");
        assert_eq!(
            schema["urls"]["description"],
            "The list of urls to visit. Max 3 urls."
        );
    }

    #[test]
    fn format_description_matches_python_rendering() {
        let expected = "- page_visit: Retrieves the content of a webpage by accessing the specified URL. This tool simulates a visit to the website and returns the full HTML source code of the page as a string\n    Takes inputs: {'urls': {'type': 'list', 'description': 'The list of urls to visit. Max 3 urls.'}}\n    Returns an output of type: string";
        assert_eq!(format_description(), expected);
    }

    #[tokio::test]
    async fn no_urls_returns_message_without_visiting() {
        let (mut tool, calls) = tool();
        let result = tool.execute(None, &[], "", &AgentConfig::default()).await;
        assert_eq!(result, "No URLs provided.");
        assert!(calls.lock().expect("calls").is_empty());
        assert!(tool.visited_urls().is_empty());
    }

    #[tokio::test]
    async fn single_url_formats_title_url_content_block() {
        let (mut tool, calls) = tool();
        let result = tool
            .execute(
                None,
                &urls(&["https://example.com"]),
                "",
                &AgentConfig::default(),
            )
            .await;
        assert_eq!(result, block("https://example.com"));
        assert!(!result.contains("raw"), "raw content leaked: {result}");
        assert_eq!(
            calls.lock().expect("calls").clone(),
            vec![("https://example.com".to_string(), String::new())]
        );
        assert!(tool.has_visited("https://example.com"));
    }

    #[tokio::test]
    async fn question_is_passed_to_the_visitor() {
        let (mut tool, calls) = tool();
        let _ = tool
            .execute(
                None,
                &urls(&["https://example.com"]),
                "What is an example domain?",
                &AgentConfig::default(),
            )
            .await;
        assert_eq!(
            calls.lock().expect("calls").clone(),
            vec![(
                "https://example.com".to_string(),
                "What is an example domain?".to_string()
            )]
        );
    }

    #[tokio::test]
    async fn multiple_urls_each_produce_a_block_in_order() {
        let (mut tool, calls) = tool();
        let result = tool
            .execute(
                None,
                &urls(&["https://example.com", "https://test.com"]),
                "",
                &AgentConfig::default(),
            )
            .await;
        assert_eq!(
            result,
            format!(
                "{}{}",
                block("https://example.com"),
                block("https://test.com")
            )
        );
        assert_eq!(calls.lock().expect("calls").len(), 2);
        assert!(tool.has_visited("https://example.com"));
        assert!(tool.has_visited("https://test.com"));
    }

    #[tokio::test]
    async fn url_cap_drops_excess_urls() {
        let (mut tool, calls) = tool();
        let mut config = AgentConfig::default();
        config.tool.max_urls_to_visit = 2;
        let excess = urls(&[
            "https://example0.com",
            "https://example1.com",
            "https://example2.com",
            "https://example3.com",
            "https://example4.com",
        ]);
        let result = tool.execute(None, &excess, "", &config).await;
        assert_eq!(calls.lock().expect("calls").len(), 2);
        assert!(tool.has_visited("https://example0.com"));
        assert!(tool.has_visited("https://example1.com"));
        assert!(!tool.has_visited("https://example2.com"));
        assert!(!result.contains("example2"));
    }

    #[tokio::test]
    async fn zero_url_cap_yields_empty_result() {
        let (mut tool, calls) = tool();
        let mut config = AgentConfig::default();
        config.tool.max_urls_to_visit = 0;
        let result = tool
            .execute(None, &urls(&["https://example.com"]), "", &config)
            .await;
        // Python checks emptiness before slicing, so a zero cap
        // returns the empty accumulated string.
        assert_eq!(result, "");
        assert!(calls.lock().expect("calls").is_empty());
        assert!(tool.visited_urls().is_empty());
    }

    #[tokio::test]
    async fn negative_url_cap_drops_from_the_end() {
        let (mut tool, calls) = tool();
        let mut config = AgentConfig::default();
        config.tool.max_urls_to_visit = -1;
        let _ = tool
            .execute(
                None,
                &urls(&["https://a.test", "https://b.test", "https://c.test"]),
                "",
                &config,
            )
            .await;
        assert_eq!(calls.lock().expect("calls").len(), 2);
        assert!(tool.has_visited("https://a.test"));
        assert!(tool.has_visited("https://b.test"));
        assert!(!tool.has_visited("https://c.test"));
    }

    #[tokio::test]
    async fn duplicate_url_in_later_call_skips_the_visit() {
        let (mut tool, calls) = tool();
        let config = AgentConfig::default();
        let first = tool
            .execute(None, &urls(&["https://example.com"]), "", &config)
            .await;
        assert_eq!(first, block("https://example.com"));

        let second = tool
            .execute(None, &urls(&["https://example.com"]), "", &config)
            .await;
        assert_eq!(
            second,
            "I have already visited this url: https://example.com. Please don't visit it again.\n"
        );
        assert_eq!(calls.lock().expect("calls").len(), 1);
    }

    #[tokio::test]
    async fn duplicate_lines_precede_visit_results() {
        let (mut tool, calls) = tool();
        let config = AgentConfig::default();
        // Within one call: the repeat is marked during the
        // pre-scan, so its line lands before the visit block.
        let result = tool
            .execute(
                None,
                &urls(&["https://example.com", "https://example.com"]),
                "",
                &config,
            )
            .await;
        assert_eq!(
            result,
            format!(
                "I have already visited this url: https://example.com. Please don't visit it again.\n{}",
                block("https://example.com")
            )
        );
        assert_eq!(calls.lock().expect("calls").len(), 1);

        // Mixed call: duplicate first, then the new visit.
        let mixed = tool
            .execute(
                None,
                &urls(&["https://other.test", "https://example.com"]),
                "",
                &config,
            )
            .await;
        assert_eq!(
            mixed,
            format!(
                "I have already visited this url: https://example.com. Please don't visit it again.\n{}",
                block("https://other.test")
            )
        );
    }

    #[tokio::test]
    async fn visited_urls_are_recorded_in_tool_history() {
        let (mut tool, _) = tool();
        let mut history = ToolHistory::new();
        let _ = tool
            .execute(
                Some(&mut history),
                &urls(&["https://example.com"]),
                "",
                &AgentConfig::default(),
            )
            .await;
        assert!(history.get_visited_urls().contains("https://example.com"));
        assert!(history.get_searched_queries().is_empty());
    }

    #[tokio::test]
    async fn unexpected_error_formats_and_still_marks_visited() {
        let (mut tool, _) =
            tool_with(|_url| Err(ScrapeVisitError::Unexpected("Scraping error".to_string())));
        let result = tool
            .execute(
                None,
                &urls(&["https://example.com"]),
                "",
                &AgentConfig::default(),
            )
            .await;
        assert_eq!(
            result,
            "Unexpected error while scraping URL 'https://example.com': Scraping error\n"
        );
        assert!(tool.has_visited("https://example.com"));
    }

    #[tokio::test]
    async fn network_and_invalid_url_errors_format_like_python() {
        let (mut network_tool, _) =
            tool_with(|_url| Err(ScrapeVisitError::Network("timed out".to_string())));
        let network = network_tool
            .execute(
                None,
                &urls(&["https://example.com"]),
                "",
                &AgentConfig::default(),
            )
            .await;
        assert_eq!(
            network,
            "Network error while scraping URL 'https://example.com': timed out\n"
        );

        let (mut invalid_tool, _) =
            tool_with(|_url| Err(ScrapeVisitError::InvalidUrl("bad scheme".to_string())));
        let invalid = invalid_tool
            .execute(None, &urls(&["nonsense"]), "", &AgentConfig::default())
            .await;
        assert_eq!(invalid, "Invalid URL 'nonsense': bad scheme\n");
    }

    #[tokio::test]
    async fn missing_title_omits_the_title_line() {
        let (mut tool, _) = tool_with(|url| {
            Ok(CompressedPageData {
                title: String::new(),
                ..ok_page(url)
            })
        });
        let result = tool
            .execute(
                None,
                &urls(&["https://example.com"]),
                "",
                &AgentConfig::default(),
            )
            .await;
        assert_eq!(
            result,
            format!(
                "URL: https://example.com\n\
                 Content: This domain is for use in illustrative examples.\n\
                 {SEPARATOR}\n"
            )
        );
        assert!(!result.contains("Title:"));
    }

    #[tokio::test]
    async fn unavailable_fallback_page_formatting() {
        let (mut tool, _) = tool_with(|url| Ok(unavailable_page(url)));
        let result = tool
            .execute(
                None,
                &urls(&["https://example.com"]),
                "",
                &AgentConfig::default(),
            )
            .await;
        assert_eq!(
            result,
            format!(
                "URL: https://example.com\n\
                 Content: Unable to access the content at https://example.com. \
                 Please consider exploring alternative sources to find the \
                 information you need.\n\
                 {SEPARATOR}\n"
            )
        );
    }

    #[tokio::test]
    async fn concurrent_visits_preserve_input_order() {
        let visitor = FakeVisitor::new(|url| Ok(ok_page(url))).with_delay(|url| {
            if url.contains("slow") {
                Duration::from_millis(60)
            } else {
                Duration::ZERO
            }
        });
        let mut tool = PageVisitTool::new(Arc::new(visitor));
        let result = tool
            .execute(
                None,
                &urls(&["https://slow.test", "https://fast.test"]),
                "",
                &AgentConfig::default(),
            )
            .await;
        assert_eq!(
            result,
            format!(
                "{}{}",
                block("https://slow.test"),
                block("https://fast.test")
            )
        );
    }

    #[tokio::test]
    async fn reset_clears_visited_urls() {
        let (mut tool, calls) = tool();
        let config = AgentConfig::default();
        let _ = tool
            .execute(None, &urls(&["https://example.com"]), "", &config)
            .await;
        tool.reset();
        assert!(tool.visited_urls().is_empty());
        let again = tool
            .execute(None, &urls(&["https://example.com"]), "", &config)
            .await;
        assert_eq!(again, block("https://example.com"));
        assert_eq!(calls.lock().expect("calls").len(), 2);
    }

    #[tokio::test]
    async fn execute_literal_string_urls_visit_per_character() {
        let (mut tool, calls) = tool();
        let config = AgentConfig::default();
        let result = tool
            .execute_literal(
                None,
                Some(&LiteralValue::String("ab".to_string())),
                Some(&LiteralValue::String("the question".to_string())),
                &config,
            )
            .await;
        assert_eq!(result, format!("{}{}", block("a"), block("b")));
        assert_eq!(
            calls.lock().expect("calls").clone(),
            vec![
                ("a".to_string(), "the question".to_string()),
                ("b".to_string(), "the question".to_string()),
            ]
        );

        // Missing arguments behave like Python's kwargs defaults.
        let missing = tool.execute_literal(None, None, None, &config).await;
        assert_eq!(missing, "No URLs provided.");
    }

    #[tokio::test]
    async fn two_tools_have_independent_visited_state() {
        let (mut first, _) = tool();
        let (mut second, second_calls) = tool();
        let config = AgentConfig::default();
        let _ = first
            .execute(None, &urls(&["https://example.com"]), "", &config)
            .await;
        assert!(first.has_visited("https://example.com"));
        assert!(!second.has_visited("https://example.com"));

        // The second tool still visits the URL itself.
        let result = second
            .execute(None, &urls(&["https://example.com"]), "", &config)
            .await;
        assert_eq!(result, block("https://example.com"));
        assert_eq!(second_calls.lock().expect("calls").len(), 1);
    }

    #[test]
    fn error_display_is_the_inner_message() {
        let error = ScrapeVisitError::Network("timed out".to_string());
        assert_eq!(error.to_string(), "timed out");
        assert_eq!(error.message(), "timed out");
    }
}
