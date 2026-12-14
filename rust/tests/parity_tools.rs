//! R85 — tool test-case parity.
//!
//! Each test maps one Python baseline test method to the Rust
//! public API that ports it. Python sources:
//!
//! * `tests/reasoning/tools/test_registry.py` (`TestToolRegistry`)
//! * `tests/reasoning/tools/test_tool_history.py` (`TestToolHistory`)
//! * `tests/reasoning/tools/test_web_search.py` (`TestWebSearchTool`)
//! * `tests/reasoning/tools/test_web_scraper.py` (`TestWebScraperTool`)
//!
//! Rust dispositions where the Python shape has no counterpart:
//!
//! * The process-global singleton registry (`registry._tools`,
//!   `ToolRegistry()` identity, class-level `_searched_queries` /
//!   `_visited_urls` sets, and the `reset()` classmethods seeding
//!   those sets directly) has no Rust counterpart: a
//!   [`ToolRegistry`] is an owned per-run value and the seen-query /
//!   visited sets live on each tool instance (PRD per-run state
//!   rule). Tests seed duplicate state by executing once for real
//!   instead of poking a class set, and `reset()` is the instance
//!   method. The `register_tool` decorator maps to registering an
//!   `Arc<dyn Tool>`; the module-level `get_tool` / `list_tools` /
//!   `get_all_tools` / `format_tool_descriptions` functions map to
//!   the same-named registry methods (there is no global registry).
//! * `mock.patch` of `SearchClient` / `ScrapeClient` becomes a
//!   loopback HTTP stub (search) or an injected
//!   [`PageVisitScraper`] fake (visits). Python's constructor-call
//!   assertions (`SearchClient(query=…, max_results=…,
//!   search_provider=…)`) map to the wire request the stub
//!   captures and to the `(url, question)` pairs the fake records.
//! * Python's `test_execute_search_error` makes the mocked search
//!   raise, producing an `Error searching for '…': …` line. In
//!   Rust every provider adapter already converts failures to an
//!   empty result list at the same public boundary, so the tool
//!   emits a bare `Query: <q>` line with no error text (the query
//!   still counts as searched, as in Python). The parity test
//!   pins that deliberate difference instead of the Python line.
//! * Python `dict` results compare through the exact formatted
//!   strings the tools return; expected blocks below are stronger
//!   (exact equality) than the Python `in` checks.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use ii_researcher::config::settings::AgentConfig;
use ii_researcher::error::ServiceError;
use ii_researcher::reasoning::literals::LiteralValue;
use ii_researcher::scrape::CompressedPageData;
use ii_researcher::search::SearchClient;
use ii_researcher::tools::history::ToolHistory;
use ii_researcher::tools::page_visit::{PageVisitScraper, PageVisitTool, ScrapeVisitError};
use ii_researcher::tools::registry::{
    MetadataTool, Tool, ToolArguments, ToolMetadata, ToolRegistry,
};
use ii_researcher::tools::web_search::WebSearchTool;

// ---------------------------------------------------------------------------
// Loopback HTTP stub for the Tavily search endpoint (the crate's
// `test_support` stub is crate-private, so integration tests serve
// their own).
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct StubServer {
    base_url: String,
    captured: Arc<Mutex<Vec<String>>>,
    hits: Arc<AtomicUsize>,
    handle: JoinHandle<()>,
}

impl StubServer {
    async fn start(status: u16, body: &str) -> StubServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
        let port = listener.local_addr().expect("stub addr").port();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let hits = Arc::new(AtomicUsize::new(0));
        let reason = match status {
            200 => "OK",
            401 => "Unauthorized",
            _ => "Internal Server Error",
        };
        let response = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let (cap, hit) = (Arc::clone(&captured), Arc::clone(&hits));
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let (cap, hit, response) = (Arc::clone(&cap), Arc::clone(&hit), response.clone());
                tokio::spawn(async move {
                    let mut buf: Vec<u8> = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
                    loop {
                        match tokio::time::timeout_at(deadline, socket.read(&mut chunk)).await {
                            Ok(Ok(0)) | Err(_) => break,
                            Ok(Ok(n)) => {
                                buf.extend_from_slice(&chunk[..n]);
                                if request_complete(&buf) {
                                    break;
                                }
                            }
                            Ok(Err(_)) => break,
                        }
                    }
                    cap.lock()
                        .expect("captured")
                        .push(String::from_utf8_lossy(&buf).into_owned());
                    hit.fetch_add(1, Ordering::SeqCst);
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        StubServer {
            base_url: format!("http://127.0.0.1:{port}"),
            captured,
            hits,
            handle,
        }
    }

    fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }

    fn captured(&self) -> Vec<String> {
        self.captured.lock().expect("captured").clone()
    }

    fn stop(&self) {
        self.handle.abort();
    }
}

fn request_complete(buf: &[u8]) -> bool {
    let text = String::from_utf8_lossy(buf);
    let Some(header_end) = text.find("\r\n\r\n") else {
        return false;
    };
    let mut content_length = 0usize;
    for line in text[..header_end].lines() {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    header_end + 4 + content_length <= buf.len()
}

// ---------------------------------------------------------------------------
// tests/reasoning/tools/test_registry.py — TestToolRegistry
// ---------------------------------------------------------------------------

/// The Python `MockTool` (`name="mock_tool"`, one string argument)
/// as a Rust [`Tool`] returning `"mock result"`.
struct MockTool {
    metadata: ToolMetadata,
}

impl MockTool {
    fn new() -> MockTool {
        MockTool {
            metadata: ToolMetadata::new("mock_tool")
                .with_description("Mock tool for testing")
                .with_argument(
                    "arg1",
                    vec![(
                        "type".to_string(),
                        LiteralValue::String("string".to_string()),
                    )],
                )
                .with_return_type("string"),
        }
    }
}

#[async_trait]
impl Tool for MockTool {
    fn metadata(&self) -> &ToolMetadata {
        &self.metadata
    }

    async fn execute(
        &self,
        _tool_history: Option<&mut ToolHistory>,
        _arguments: &ToolArguments,
        _config: &AgentConfig,
    ) -> Result<String, ServiceError> {
        Ok("mock result".to_string())
    }
}

fn metadata_tool(name: &str, description: &str) -> Arc<MetadataTool> {
    Arc::new(MetadataTool::new(
        ToolMetadata::new(name)
            .with_description(description)
            .with_return_type("string"),
    ))
}

/// Python: `TestToolRegistry.test_singleton_pattern`.
///
/// Disposition: Rust registries are owned per-run values, not a
/// singleton — two registries never share entries. That is the
/// observable Rust equivalent of "one registry per run".
#[test]
fn registry_singleton_pattern_is_per_run_ownership() {
    let mut first = ToolRegistry::new();
    let second = ToolRegistry::new();
    first
        .register(Arc::new(MockTool::new()))
        .expect("register mock_tool");
    assert_eq!(first.list_tools(), vec!["mock_tool"]);
    assert!(second.is_empty());
    assert!(second.get_tool("mock_tool").is_none());
}

/// Python: `TestToolRegistry.test_register_tool`.
#[test]
fn registry_register_tool() {
    let mut registry = ToolRegistry::new();
    registry
        .register(Arc::new(MockTool::new()))
        .expect("register mock_tool");
    assert_eq!(registry.list_tools(), vec!["mock_tool"]);
    assert_eq!(
        registry
            .get_metadata("mock_tool")
            .expect("metadata")
            .description,
        "Mock tool for testing"
    );
}

/// Python: `TestToolRegistry.test_register_tool_decorator`.
///
/// Disposition: there is no decorator in Rust; registration is the
/// explicit `register` call the decorator desugars to in Python.
#[test]
fn registry_register_tool_decorator_equivalent() {
    let mut registry = ToolRegistry::new();
    registry
        .register(metadata_tool("test_tool", "Test tool"))
        .expect("register test_tool");
    assert!(registry.get_tool("test_tool").is_some());
    assert_eq!(registry.list_tools(), vec!["test_tool"]);
}

/// Python: `TestToolRegistry.test_register_tool_without_name`
/// (raises `ValueError`).
#[test]
fn registry_register_tool_without_name() {
    let mut registry = ToolRegistry::new();
    let error = registry
        .register(metadata_tool("", "Tool without name"))
        .expect_err("empty name is rejected");
    assert_eq!(error.kind(), "input");
    assert!(error.public_message().contains("must have a name"));
    assert!(registry.is_empty());
}

/// Python: `TestToolRegistry.test_get_tool` (method and module
/// function; Rust has only the method — see header).
#[test]
fn registry_get_tool() {
    let mut registry = ToolRegistry::new();
    registry
        .register(Arc::new(MockTool::new()))
        .expect("register mock_tool");
    let tool = registry.get_tool("mock_tool").expect("mock_tool present");
    assert_eq!(tool.name(), "mock_tool");
    assert!(registry.get_tool("nonexistent_tool").is_none());
}

/// Python: `TestToolRegistry.test_list_tools`.
#[test]
fn registry_list_tools() {
    let mut registry = ToolRegistry::new();
    registry
        .register(Arc::new(MockTool::new()))
        .expect("register mock_tool");
    registry
        .register(metadata_tool("another_tool", "Another test tool"))
        .expect("register another_tool");
    let tool_list = registry.list_tools();
    assert!(tool_list.contains(&"mock_tool".to_string()));
    assert!(tool_list.contains(&"another_tool".to_string()));
    assert_eq!(tool_list.len(), 2);
}

/// Python: `TestToolRegistry.test_get_all_tools`.
///
/// Disposition: Python returns the name→class dict; Rust returns
/// the tools in insertion order, so names are read back through
/// each tool's metadata.
#[test]
fn registry_get_all_tools() {
    let mut registry = ToolRegistry::new();
    registry
        .register(Arc::new(MockTool::new()))
        .expect("register mock_tool");
    let tools = registry.get_all_tools();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name(), "mock_tool");
    assert_eq!(
        tools[0].metadata(),
        registry.get_metadata("mock_tool").expect("metadata")
    );
}

/// Python: `TestToolRegistry.test_format_tool_descriptions`.
#[test]
fn registry_format_tool_descriptions() {
    let mut registry = ToolRegistry::new();
    registry
        .register(Arc::new(MockTool::new()))
        .expect("register mock_tool");
    let expected_description = "- mock_tool: Mock tool for testing\n    Takes inputs: {'arg1': {'type': 'string'}}\n    Returns an output of type: string";
    assert_eq!(
        registry.format_tool_descriptions(),
        format!("*You only have access to these tools:\n{expected_description}")
    );
}

/// Python: `TestToolRegistry.test_tool_sorting_in_descriptions`.
#[test]
fn registry_tool_sorting_in_descriptions() {
    let mut registry = ToolRegistry::new();
    // Register in the Python test's scrambled order on purpose.
    registry
        .register(metadata_tool("z_tool", "Z tool"))
        .expect("z");
    registry
        .register(metadata_tool("page_visit", "Page visit tool"))
        .expect("page_visit");
    registry
        .register(metadata_tool("web_search", "Web search tool"))
        .expect("web_search");
    registry
        .register(metadata_tool("a_tool", "A tool"))
        .expect("a");

    let description = registry.format_tool_descriptions();
    let web_search = description.find("web_search").expect("web_search");
    let page_visit = description.find("page_visit").expect("page_visit");
    let a_tool = description.find("a_tool").expect("a_tool");
    let z_tool = description.find("z_tool").expect("z_tool");
    assert!(web_search < page_visit);
    assert!(page_visit < a_tool);
    assert!(page_visit < z_tool);
    // Listing keeps registration order; only rendering sorts.
    assert_eq!(
        registry.list_tools(),
        vec!["z_tool", "page_visit", "web_search", "a_tool"]
    );
}

// ---------------------------------------------------------------------------
// tests/reasoning/tools/test_tool_history.py — TestToolHistory
// ---------------------------------------------------------------------------

/// Python: `TestToolHistory.test_initialization`.
#[test]
fn tool_history_initialization() {
    let history = ToolHistory::new();
    assert!(history.get_visited_urls().is_empty());
    assert!(history.get_searched_queries().is_empty());
}

/// Python: `TestToolHistory.test_add_visited_urls` (incl. duplicate).
#[test]
fn tool_history_add_visited_urls() {
    let mut history = ToolHistory::new();
    history.add_visited_urls(["https://example.com"]);
    assert!(history.get_visited_urls().contains("https://example.com"));

    history.add_visited_urls(["https://test1.com", "https://test2.com"]);
    assert!(history.get_visited_urls().contains("https://test1.com"));
    assert!(history.get_visited_urls().contains("https://test2.com"));

    let initial_count = history.get_visited_urls().len();
    history.add_visited_urls(["https://example.com"]);
    assert_eq!(history.get_visited_urls().len(), initial_count);
}

/// Python: `TestToolHistory.test_add_searched_queries` (incl. duplicate).
#[test]
fn tool_history_add_searched_queries() {
    let mut history = ToolHistory::new();
    history.add_searched_queries(["python unittest"]);
    assert!(history.get_searched_queries().contains("python unittest"));

    history.add_searched_queries(["data structures", "algorithms"]);
    assert!(history.get_searched_queries().contains("data structures"));
    assert!(history.get_searched_queries().contains("algorithms"));

    let initial_count = history.get_searched_queries().len();
    history.add_searched_queries(["python unittest"]);
    assert_eq!(history.get_searched_queries().len(), initial_count);
}

/// Python: `TestToolHistory.test_get_visited_urls`.
#[test]
fn tool_history_get_visited_urls() {
    let mut history = ToolHistory::new();
    let urls = ["https://example.com", "https://test.com"];
    history.add_visited_urls(urls);
    for url in urls {
        assert!(history.get_visited_urls().contains(url));
    }
}

/// Python: `TestToolHistory.test_get_searched_queries`.
#[test]
fn tool_history_get_searched_queries() {
    let mut history = ToolHistory::new();
    let queries = ["python tools", "testing frameworks"];
    history.add_searched_queries(queries);
    for query in queries {
        assert!(history.get_searched_queries().contains(query));
    }
}

// ---------------------------------------------------------------------------
// tests/reasoning/tools/test_web_search.py — TestWebSearchTool
// ---------------------------------------------------------------------------

/// Tavily body carrying the same two results the Python suite mocks.
const SEARCH_RESULTS_BODY: &str = r#"{"results":[{"title":"Test Title 1","url":"https://test1.com","content":"Test content 1"},{"title":"Test Title 2","url":"https://test2.com","content":"Test content 2"}]}"#;

fn search_blocks() -> String {
    let separator = "-".repeat(35);
    format!(
        "Output 1:\nTitle: Test Title 1\nURL: https://test1.com\nSnippet: Test content 1\n{separator}\n\
         Output 2:\nTitle: Test Title 2\nURL: https://test2.com\nSnippet: Test content 2\n{separator}\n"
    )
}

fn tavily_config() -> AgentConfig {
    let mut config = AgentConfig::default();
    config.tool.search_provider = "tavily".to_string();
    config
}

fn web_search_tool(stub: &StubServer) -> WebSearchTool {
    WebSearchTool::new(
        SearchClient::new()
            .with_tavily_base_url(stub.base_url.clone())
            .with_tavily_api_key("test-tavily-key"),
    )
}

fn queries(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| value.to_string()).collect()
}

/// Python: `TestWebSearchTool.test_execute_no_queries`.
#[tokio::test]
async fn web_search_execute_no_queries() {
    let stub = StubServer::start(200, SEARCH_RESULTS_BODY).await;
    let mut tool = web_search_tool(&stub);
    let result = tool.execute(None, &[], &tavily_config()).await;
    assert_eq!(result, "No search queries provided.");
    assert_eq!(stub.hits(), 0);
    stub.stop();
}

/// Python: `TestWebSearchTool.test_execute_single_query`.
///
/// Python asserts the `SearchClient(query=…, max_results=…,
/// search_provider=…)` construction against the mocked class;
/// Rust asserts the equivalent wire request captured by the stub
/// (query, config result cap, bearer auth) plus the exact output.
#[tokio::test]
async fn web_search_execute_single_query() {
    let stub = StubServer::start(200, SEARCH_RESULTS_BODY).await;
    let mut tool = web_search_tool(&stub);
    let config = tavily_config();
    let result = tool.execute(None, &queries(&["test query"]), &config).await;

    let expected = format!("Query: test query\n{}", search_blocks());
    assert_eq!(result, expected);
    assert!(result.contains("Query: test query"));
    assert!(result.contains("Test Title 1"));
    assert!(result.contains("https://test1.com"));
    assert!(result.contains("Test content 1"));
    assert!(result.contains("Test Title 2"));

    assert_eq!(stub.hits(), 1);
    let captured = stub.captured();
    assert_eq!(captured.len(), 1);
    let body: serde_json::Value =
        serde_json::from_str(captured[0].split("\r\n\r\n").nth(1).expect("body")).expect("json");
    assert_eq!(body["query"], "test query");
    assert_eq!(body["max_results"], config.tool.max_search_results);
    assert!(
        captured[0]
            .to_lowercase()
            .contains("authorization: bearer test-tavily-key"),
        "bearer auth missing: {}",
        captured[0]
    );
    assert!(tool.has_searched("test query"));
    stub.stop();
}

/// Python: `TestWebSearchTool.test_execute_multiple_queries`.
#[tokio::test]
async fn web_search_execute_multiple_queries() {
    let stub = StubServer::start(200, SEARCH_RESULTS_BODY).await;
    let mut tool = web_search_tool(&stub);
    let result = tool
        .execute(
            None,
            &queries(&["test query 1", "test query 2"]),
            &tavily_config(),
        )
        .await;
    let expected = format!(
        "Query: test query 1\n{}Query: test query 2\n{}",
        search_blocks(),
        search_blocks()
    );
    assert_eq!(result, expected);
    assert_eq!(stub.hits(), 2);
    assert!(tool.has_searched("test query 1"));
    assert!(tool.has_searched("test query 2"));
    stub.stop();
}

/// Python: `TestWebSearchTool.test_execute_max_queries_limit`
/// (cap + 3 queries; only the first `cap` are searched).
#[tokio::test]
async fn web_search_execute_max_queries_limit() {
    let stub = StubServer::start(200, SEARCH_RESULTS_BODY).await;
    let mut tool = web_search_tool(&stub);
    let config = tavily_config();
    let max_queries = config.tool.max_search_queries;
    assert_eq!(max_queries, 2);
    let excess: Vec<String> = (0..max_queries + 3).map(|i| format!("query{i}")).collect();

    let result = tool.execute(None, &excess, &config).await;

    assert_eq!(stub.hits() as i64, max_queries);
    for i in 0..max_queries {
        assert!(
            tool.has_searched(&excess[i as usize]),
            "{}",
            excess[i as usize]
        );
        assert!(result.contains(&format!("Query: {}\n", excess[i as usize])));
    }
    for item in excess.iter().skip(max_queries as usize) {
        assert!(!tool.has_searched(item), "{item}");
        assert!(!result.contains(item), "{result}");
    }
    stub.stop();
}

/// Python: `TestWebSearchTool.test_execute_duplicate_query`.
///
/// Python pre-seeds `WebSearchTool._searched_queries`; Rust seeds
/// the same state by executing the query once for real.
#[tokio::test]
async fn web_search_execute_duplicate_query() {
    let stub = StubServer::start(200, SEARCH_RESULTS_BODY).await;
    let mut tool = web_search_tool(&stub);
    let config = tavily_config();
    let first = tool.execute(None, &queries(&["test query"]), &config).await;
    assert!(first.contains("Query: test query\n"));

    let result = tool.execute(None, &queries(&["test query"]), &config).await;
    assert_eq!(
        result,
        "I have already searched for this query: test query. Please don't search for it again.\n"
    );
    assert_eq!(stub.hits(), 1);
    stub.stop();
}

/// Python: `TestWebSearchTool.test_execute_with_tool_history`.
#[tokio::test]
async fn web_search_execute_with_tool_history() {
    let stub = StubServer::start(200, SEARCH_RESULTS_BODY).await;
    let mut tool = web_search_tool(&stub);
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

/// Python: `TestWebSearchTool.test_execute_search_error`.
///
/// Deliberate difference (see file header): the Python mock raises
/// inside `search()`, so the tool emits
/// `Error searching for 'test query': Search error`. The Rust
/// provider boundary converts the 500 to an empty result list, so
/// the output is the bare query line — still with the query marked
/// searched, exactly as Python marks it before searching.
#[tokio::test]
async fn web_search_execute_search_error() {
    let stub = StubServer::start(500, r#"{"error":"boom"}"#).await;
    let mut tool = web_search_tool(&stub);
    let result = tool
        .execute(None, &queries(&["test query"]), &tavily_config())
        .await;
    assert_eq!(result, "Query: test query\n");
    assert!(!result.contains("Error searching for"));
    assert!(tool.has_searched("test query"));
    assert_eq!(stub.hits(), 1);
    stub.stop();
}

/// Python: `TestWebSearchTool.test_reset` (instance `reset()` in Rust).
#[tokio::test]
async fn web_search_reset() {
    let stub = StubServer::start(200, SEARCH_RESULTS_BODY).await;
    let mut tool = web_search_tool(&stub);
    let config = tavily_config();
    let _ = tool.execute(None, &queries(&["test query"]), &config).await;
    assert_eq!(tool.searched_queries().len(), 1);

    tool.reset();
    assert!(tool.searched_queries().is_empty());

    let again = tool.execute(None, &queries(&["test query"]), &config).await;
    assert_eq!(again, format!("Query: test query\n{}", search_blocks()));
    assert_eq!(stub.hits(), 2);
    stub.stop();
}

// ---------------------------------------------------------------------------
// tests/reasoning/tools/test_web_scraper.py — TestWebScraperTool
// ---------------------------------------------------------------------------

/// Visitor recording every `(url, question)` call and answering
/// through a fixed responder — the Rust stand-in for Python's
/// patched `ScrapeClient` (whose `query=` construction argument is
/// the recorded question).
type VisitCalls = Arc<Mutex<Vec<(String, String)>>>;

type VisitResponder = dyn Fn(&str) -> Result<CompressedPageData, ScrapeVisitError> + Send + Sync;

struct FakeVisitor {
    calls: VisitCalls,
    responder: Arc<VisitResponder>,
}

impl FakeVisitor {
    fn new(
        responder: impl Fn(&str) -> Result<CompressedPageData, ScrapeVisitError> + Send + Sync + 'static,
    ) -> FakeVisitor {
        FakeVisitor {
            calls: Arc::new(Mutex::new(Vec::new())),
            responder: Arc::new(responder),
        }
    }
}

#[async_trait]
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
        (self.responder)(url)
    }
}

fn example_page(url: &str) -> CompressedPageData {
    CompressedPageData {
        url: url.to_string(),
        raw_content: "<html><body>This domain is for use in illustrative examples.</body></html>"
            .to_string(),
        title: "Example Domain".to_string(),
        content: "This domain is for use in illustrative examples.".to_string(),
    }
}

fn page_visit_tool() -> (PageVisitTool, VisitCalls) {
    let visitor = FakeVisitor::new(|url| Ok(example_page(url)));
    let calls = visitor.calls.clone();
    (PageVisitTool::new(Arc::new(visitor)), calls)
}

fn page_block(url: &str) -> String {
    format!(
        "Title: Example Domain\nURL: {url}\nContent: This domain is for use in illustrative examples.\n{}\n",
        "-".repeat(35)
    )
}

/// Python: `TestWebScraperTool.test_execute_no_urls`.
#[tokio::test]
async fn page_visit_execute_no_urls() {
    let (mut tool, calls) = page_visit_tool();
    let result = tool.execute(None, &[], "", &AgentConfig::default()).await;
    assert_eq!(result, "No URLs provided.");
    assert!(calls.lock().expect("calls").is_empty());
    assert!(tool.visited_urls().is_empty());
}

/// Python: `TestWebScraperTool.test_execute_single_url`.
#[tokio::test]
async fn page_visit_execute_single_url() {
    let (mut tool, calls) = page_visit_tool();
    let result = tool
        .execute(
            None,
            &queries(&["https://example.com"]),
            "",
            &AgentConfig::default(),
        )
        .await;
    assert_eq!(result, page_block("https://example.com"));
    assert!(result.contains("Title: Example Domain"));
    // Python's `ScrapeClient(query="")` construction maps to the
    // empty question the visitor receives.
    assert_eq!(
        calls.lock().expect("calls").clone(),
        vec![("https://example.com".to_string(), String::new())]
    );
    assert!(tool.has_visited("https://example.com"));
}

/// Python: `TestWebScraperTool.test_execute_with_question`.
#[tokio::test]
async fn page_visit_execute_with_question() {
    let (mut tool, calls) = page_visit_tool();
    let _ = tool
        .execute(
            None,
            &queries(&["https://example.com"]),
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

/// Python: `TestWebScraperTool.test_execute_multiple_urls`.
#[tokio::test]
async fn page_visit_execute_multiple_urls() {
    let (mut tool, calls) = page_visit_tool();
    let result = tool
        .execute(
            None,
            &queries(&["https://example.com", "https://test.com"]),
            "",
            &AgentConfig::default(),
        )
        .await;
    assert_eq!(
        result,
        format!(
            "{}{}",
            page_block("https://example.com"),
            page_block("https://test.com")
        )
    );
    assert_eq!(calls.lock().expect("calls").len(), 2);
    assert!(tool.has_visited("https://example.com"));
    assert!(tool.has_visited("https://test.com"));
}

/// Python: `TestWebScraperTool.test_execute_max_urls_limit`
/// (config cap patched to 2, five URLs offered).
#[tokio::test]
async fn page_visit_execute_max_urls_limit() {
    let (mut tool, calls) = page_visit_tool();
    let mut config = AgentConfig::default();
    config.tool.max_urls_to_visit = 2;
    let excess = queries(&[
        "https://example0.com",
        "https://example1.com",
        "https://example2.com",
        "https://example3.com",
        "https://example4.com",
    ]);
    let result = tool.execute(None, &excess, "", &config).await;

    assert_eq!(calls.lock().expect("calls").len(), 2);
    for url in &excess[..2] {
        assert!(tool.has_visited(url), "{url}");
    }
    for url in &excess[2..] {
        assert!(!tool.has_visited(url), "{url}");
        assert!(!result.contains(url.as_str()), "{result}");
    }
}

/// Python: `TestWebScraperTool.test_execute_duplicate_url`.
///
/// Python pre-seeds `WebScraperTool._visited_urls`; Rust seeds the
/// same state by executing the visit once for real.
#[tokio::test]
async fn page_visit_execute_duplicate_url() {
    let (mut tool, calls) = page_visit_tool();
    let config = AgentConfig::default();
    let first = tool
        .execute(None, &queries(&["https://example.com"]), "", &config)
        .await;
    assert_eq!(first, page_block("https://example.com"));

    let result = tool
        .execute(None, &queries(&["https://example.com"]), "", &config)
        .await;
    assert_eq!(
        result,
        "I have already visited this url: https://example.com. Please don't visit it again.\n"
    );
    assert_eq!(calls.lock().expect("calls").len(), 1);
}

/// Python: `TestWebScraperTool.test_execute_with_tool_history`.
#[tokio::test]
async fn page_visit_execute_with_tool_history() {
    let (mut tool, _) = page_visit_tool();
    let mut history = ToolHistory::new();
    let _ = tool
        .execute(
            Some(&mut history),
            &queries(&["https://example.com"]),
            "",
            &AgentConfig::default(),
        )
        .await;
    assert!(history.get_visited_urls().contains("https://example.com"));
    assert!(history.get_searched_queries().is_empty());
}

/// Python: `TestWebScraperTool.test_execute_scrape_error`.
///
/// Python's generic `Exception("Scraping error")` lands in the
/// `Unexpected` arm of `_scrape_url`; the fake returns exactly
/// that category, and the URL still counts as visited.
#[tokio::test]
async fn page_visit_execute_scrape_error() {
    let visitor =
        FakeVisitor::new(|_url| Err(ScrapeVisitError::Unexpected("Scraping error".to_string())));
    let mut tool = PageVisitTool::new(Arc::new(visitor));
    let result = tool
        .execute(
            None,
            &queries(&["https://example.com"]),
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

/// Python: `TestWebScraperTool.test_reset` (instance `reset()` in Rust).
#[tokio::test]
async fn page_visit_reset() {
    let (mut tool, calls) = page_visit_tool();
    let config = AgentConfig::default();
    let _ = tool
        .execute(
            None,
            &queries(&["https://example1.com", "https://example2.com"]),
            "",
            &config,
        )
        .await;
    assert_eq!(tool.visited_urls().len(), 2);

    tool.reset();
    assert!(tool.visited_urls().is_empty());

    let again = tool
        .execute(None, &queries(&["https://example1.com"]), "", &config)
        .await;
    assert_eq!(again, page_block("https://example1.com"));
    assert_eq!(calls.lock().expect("calls").len(), 3);
}
