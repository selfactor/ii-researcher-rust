//! R86 — search and scrape test-case parity.
//!
//! Each test maps one Python baseline test method to the Rust
//! public API that ports it. Python sources:
//!
//! * `tests/tool_clients/test_search_client.py` (`TestSearchClient`)
//! * `tests/tool_clients/test_scrape_client.py` (`TestScrapeClient`
//!   plus the module-level `test_scrape_*` pytest functions)
//! * `tests/tool_clients/scraper/test_scraper.py`
//!   (`TestMarkdownToText`, `TestScraper`)
//! * `tests/tool_clients/scraper/test_scraper_utils.py`
//!   (`TestExtractTitle`, `TestCleanSoup`, `TestGetTextFromSoup`,
//!   `TestIsPdfUrl`)
//!
//! Rust dispositions where the Python shape has no counterpart:
//!
//! * `unittest.mock.patch` of `requests.get`, `TavilyClient`,
//!   `Scraper`, compressor classes, and module globals
//!   (`COMPRESS_*`, `USE_LLM_COMPRESSOR`) becomes loopback HTTP
//!   stubs, injected adapters/factories, and explicit
//!   [`RuntimeConfig`] values. Constructor-call assertions map to
//!   captured wire requests (auth headers, query params, JSON
//!   bodies) or to the assembled pipeline's observable shape
//!   (compressor names in order, word budgets).
//! * `test_serpapi_search_missing_api_key` never mocks HTTP in
//!   Python: the real request with an empty key fails at the
//!   provider and the broad `except` returns `[]`. Rust preserves
//!   the wire encoding instead (missing key → `api_key=None`,
//!   empty key → `api_key=`); the `[]` outcome is asserted against
//!   a failing stub, and the encoding against a succeeding one.
//! * `test_invalid_search_provider`: Python prints an error and
//!   returns `{}`; Rust returns the typed
//!   [`SearchError::UnknownProvider`] (PRD R25). The parity test
//!   pins the typed error and its Python-worded message.
//! * `TestScraper.test_check_pkg_*` and the `_check_pkg` call in
//!   `test_init_tavily` assert Python package auto-installation
//!   (`importlib.util.find_spec` / `subprocess.check_call`). The
//!   Rust adapters are compiled in, so there is no install check
//!   to observe; those cases map to "the `tavily_extract` kind
//!   resolves and routes with no setup step" (see
//!   `scraper_init_tavily` / `scraper_check_pkg_*` below).
//! * `test_extract_data_from_url_success` mocks the
//!   `markdown_to_text` / `clean` helpers to return canned
//!   strings. Rust has no such seam; the equivalent pipeline is
//!   asserted end-to-end (adapter output → `raw_content`), which
//!   for the Python fixture text is the identity string.
//! * `clean_soup` assertions on `find_all(tag) == 0` map to the
//!   extracted readable text: Rust exposes no soup object, so
//!   removed elements are asserted absent from the text and kept
//!   elements present.
//! * `test_pdf_url_true` asserts `requests.head(..., timeout=5,
//!   allow_redirects=True)`. Rust sends a HEAD request (asserted
//!   on the wire) with a 5-second timeout and default redirect
//!   following in `route::is_pdf_url`; only the method/path are
//!   observable offline.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use ii_researcher::compress::{
    build_context_compressor, CompressError, Compressor, ContextCompressor, FnCompressor,
};
use ii_researcher::config::RuntimeConfig;
use ii_researcher::error::ServiceError;
use ii_researcher::model::transport::{ModelTransport, TransportConfig};
use ii_researcher::scrape::clean::markdown_to_text;
use ii_researcher::scrape::client::{handle_github_link, ScrapeClient, ScraperFactory};
use ii_researcher::scrape::html::{extract_readable_text, extract_title};
use ii_researcher::scrape::route::{is_pdf_url, route_kind_for_key, ScraperKind};
use ii_researcher::scrape::{
    FixedPdfUrlProbe, PdfUrlProbe, RawPageData, ScrapeAdapter, ScrapeError, ScrapedContent, Scraper,
};
use ii_researcher::search::serpapi;
use ii_researcher::search::tavily;
use ii_researcher::search::{SearchClient, SearchError, SearchResult};
use ii_researcher::text::remove_all_line_breaks;
use std::future::Future;
use std::pin::Pin;

// ---------------------------------------------------------------------------
// Loopback HTTP stub (own copy: the crate's `test_support` stubs are
// crate-private, so integration tests serve their own).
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
        StubServer::start_with_headers(status, &[], body).await
    }

    async fn start_with_headers(status: u16, headers: &[(&str, &str)], body: &str) -> StubServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
        let port = listener.local_addr().expect("stub addr").port();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let hits = Arc::new(AtomicUsize::new(0));
        let reason = match status {
            200 => "OK",
            401 => "Unauthorized",
            500 => "Internal Server Error",
            _ => "Status",
        };
        let mut response = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\n",
            body.len()
        );
        for (name, value) in headers {
            response.push_str(&format!("{name}: {value}\r\n"));
        }
        response.push_str("Connection: close\r\n\r\n");
        response.push_str(body);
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

fn request_body(raw: &str) -> serde_json::Value {
    serde_json::from_str(raw.split("\r\n\r\n").nth(1).expect("request body"))
        .expect("request body is JSON")
}

fn closed_port_url(path: &str) -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    drop(listener);
    format!("http://{addr}{path}")
}

// ---------------------------------------------------------------------------
// tests/tool_clients/test_search_client.py — TestSearchClient
// ---------------------------------------------------------------------------

/// Python: `TestSearchClient.test_init_default_values`.
#[test]
fn search_init_default_values() {
    let client = SearchClient::new();
    assert_eq!(client.query(), None);
    assert_eq!(client.max_results(), 10);
    assert_eq!(client.provider(), "tavily");
}

/// Python: `TestSearchClient.test_init_custom_values`.
#[test]
fn search_init_custom_values() {
    let client = SearchClient::new()
        .with_query("test query")
        .with_max_results(3)
        .with_provider("serpapi");
    assert_eq!(client.query(), Some("test query"));
    assert_eq!(client.max_results(), 3);
    assert_eq!(client.provider(), "serpapi");
}

/// Python: `TestSearchClient.test_jina_search`.
#[tokio::test]
async fn search_jina_search() {
    let stub = StubServer::start(
        200,
        r#"{"data":[{"title":"Test1","url":"http://test1.com","description":"Content 1"},{"title":"Test2","url":"http://test2.com","description":"Content 2"}]}"#,
    )
    .await;
    let client = SearchClient::new()
        .with_provider("jina")
        .with_jina_base_url(format!("{}/", stub.base_url))
        .with_jina_api_key("test-jina-key");

    let results = client
        .search(Some("test query"), Some(3))
        .await
        .expect("search");

    let expected = [
        SearchResult::new("Test1", "http://test1.com", "Content 1"),
        SearchResult::new("Test2", "http://test2.com", "Content 2"),
    ];
    // Python compares against `expected[:max_results]`; the stub
    // returns two rows and the request carries `num=3`.
    assert_eq!(results, expected[..3.min(expected.len())]);
    assert_eq!(stub.hits(), 1);
    let raw = &stub.captured()[0];
    let request_line = raw.lines().next().expect("request line");
    assert!(request_line.contains("q=test+query"), "{request_line}");
    assert!(request_line.contains("num=3"), "{request_line}");
    let lower = raw.to_lowercase();
    assert!(
        lower.contains("authorization: bearer test-jina-key"),
        "{raw}"
    );
    assert!(lower.contains("x-respond-with: no-content"), "{raw}");
    assert!(lower.contains("accept: application/json"), "{raw}");
    stub.stop();
}

/// Python: `TestSearchClient.test_tavily_search`.
#[tokio::test]
async fn search_tavily_search() {
    let stub = StubServer::start(
        200,
        r#"{"results":[{"title":"Test1","url":"http://test1.com","content":"Content 1"},{"title":"Test2","url":"http://test2.com","content":"Content 2"}]}"#,
    )
    .await;
    let client = SearchClient::new()
        .with_provider("tavily")
        .with_tavily_base_url(stub.base_url.clone())
        .with_tavily_api_key("test-tavily-key");

    let results = client
        .search(Some("test query"), Some(3))
        .await
        .expect("search");

    assert_eq!(
        results,
        vec![
            SearchResult::new("Test1", "http://test1.com", "Content 1"),
            SearchResult::new("Test2", "http://test2.com", "Content 2"),
        ]
    );
    assert_eq!(stub.hits(), 1);
    let raw = &stub.captured()[0];
    // Python asserts `TavilyClient("test-tavily-key")` construction
    // and `search(query=…, max_results=3, include_raw_content=True)`;
    // the Rust wire equivalents are the bearer header and JSON body.
    assert!(
        raw.to_lowercase()
            .contains("authorization: bearer test-tavily-key"),
        "{raw}"
    );
    let body = request_body(raw);
    assert_eq!(body["query"], "test query");
    assert_eq!(body["max_results"], 3);
    assert_eq!(body["include_raw_content"], true);
    stub.stop();
}

/// Python: `TestSearchClient.test_tavily_search_missing_api_key`.
///
/// Python mocks `TavilyClient` construction to raise
/// `MissingAPIKeyError`; Rust has no construction-time failure —
/// the adapter returns `[]` without sending a request.
#[tokio::test]
async fn search_tavily_search_missing_api_key() {
    let stub = StubServer::start(200, r#"{"results":[]}"#).await;
    let client = SearchClient::new()
        .with_provider("tavily")
        .with_tavily_base_url(stub.base_url.clone())
        .with_tavily_api_key("");
    assert_eq!(client.search(Some("test query"), None).await, Ok(vec![]));
    // Direct adapter form (no key at all) behaves identically.
    assert_eq!(
        tavily::search(
            "test query",
            10,
            &reqwest::Client::new(),
            None,
            &stub.base_url
        )
        .await,
        vec![]
    );
    assert_eq!(stub.hits(), 0);
    stub.stop();
}

/// Python: `TestSearchClient.test_tavily_search_invalid_api_key`.
#[tokio::test]
async fn search_tavily_search_invalid_api_key() {
    let stub = StubServer::start(
        401,
        r#"{"detail":"Unauthorized: missing or invalid API key."}"#,
    )
    .await;
    let client = SearchClient::new()
        .with_provider("tavily")
        .with_tavily_base_url(stub.base_url.clone())
        .with_tavily_api_key("invalid-key");
    assert_eq!(client.search(Some("test query"), None).await, Ok(vec![]));
    assert_eq!(stub.hits(), 1);
    assert!(
        stub.captured()[0]
            .to_lowercase()
            .contains("authorization: bearer invalid-key"),
        "{}",
        stub.captured()[0]
    );
    stub.stop();
}

/// Python: `TestSearchClient.test_serpapi_search`.
#[tokio::test]
async fn search_serpapi_search() {
    let stub = StubServer::start(
        200,
        r#"{"organic_results":[{"title":"Test1","link":"http://test1.com","snippet":"Content 1"},{"title":"Test2","link":"http://test2.com","snippet":"Content 2"}]}"#,
    )
    .await;
    let client = SearchClient::new()
        .with_provider("serpapi")
        .with_serpapi_base_url(stub.base_url.clone())
        .with_serpapi_api_key("test-serp-key");

    let results = client
        .search(Some("test query"), Some(3))
        .await
        .expect("search");

    let expected = [
        SearchResult::new("Test1", "http://test1.com", "Content 1"),
        SearchResult::new("Test2", "http://test2.com", "Content 2"),
    ];
    assert_eq!(results, expected[..3.min(expected.len())]);
    assert_eq!(stub.hits(), 1);
    let request_line = stub.captured()[0]
        .lines()
        .next()
        .expect("request line")
        .to_string();
    assert!(
        request_line.contains("api_key=test-serp-key"),
        "{request_line}"
    );
    assert!(request_line.contains("q=test+query"), "{request_line}");
    stub.stop();
}

/// Python: `TestSearchClient.test_serpapi_search_error`
/// (mocked `requests.get` raises; Rust transport failure → `[]`).
#[tokio::test]
async fn search_serpapi_search_error() {
    let client = SearchClient::new()
        .with_provider("serpapi")
        .with_serpapi_base_url(closed_port_url("/search.json"))
        .with_serpapi_api_key("test-serp-key");
    assert_eq!(client.search(Some("test query"), None).await, Ok(vec![]));
}

/// Python: `TestSearchClient.test_serpapi_search_missing_api_key`.
///
/// See the file header: the Python `[]` comes from the live
/// provider rejecting the empty key. Rust pins (a) the exact wire
/// encoding for missing vs empty keys against a succeeding stub,
/// and (b) the `[]` outcome when the provider fails.
#[tokio::test]
async fn search_serpapi_search_missing_api_key() {
    let ok_stub = StubServer::start(
        200,
        r#"{"organic_results":[{"title":"T","link":"http://t","snippet":"C"}]}"#,
    )
    .await;
    let missing = serpapi::search("q", 10, &reqwest::Client::new(), None, &ok_stub.base_url).await;
    assert_eq!(missing, vec![SearchResult::new("T", "http://t", "C")]);
    let empty = serpapi::search(
        "q",
        10,
        &reqwest::Client::new(),
        Some(""),
        &ok_stub.base_url,
    )
    .await;
    assert_eq!(empty, vec![SearchResult::new("T", "http://t", "C")]);
    let captured = ok_stub.captured();
    let missing_line = captured[0].lines().next().expect("request line");
    assert!(missing_line.contains("api_key=None"), "{missing_line}");
    let empty_line = captured[1].lines().next().expect("request line");
    assert!(empty_line.contains("api_key= HTTP/1.1"), "{empty_line}");
    ok_stub.stop();

    // Provider failure with an explicitly empty key → [].
    let failing = StubServer::start(500, r#"{"error":"Invalid API key"}"#).await;
    let client = SearchClient::new()
        .with_provider("serpapi")
        .with_serpapi_base_url(failing.base_url.clone())
        .with_serpapi_api_key("");
    assert_eq!(client.search(Some("test query"), None).await, Ok(vec![]));
    failing.stop();
}

/// Python: `TestSearchClient.test_invalid_search_provider`.
///
/// Python returns `{}`; Rust returns the typed error (see header).
#[tokio::test]
async fn search_invalid_search_provider() {
    let stub = StubServer::start(200, r#"{}"#).await;
    let client = SearchClient::new()
        .with_provider("invalid")
        .with_tavily_base_url(stub.base_url.clone())
        .with_serpapi_base_url(stub.base_url.clone())
        .with_jina_base_url(stub.base_url.clone());
    let error = client
        .search(Some("test query"), None)
        .await
        .expect_err("unknown provider");
    assert_eq!(error, SearchError::UnknownProvider("invalid".to_string()));
    assert_eq!(
        error.to_string(),
        "Error: Invalid search provider specified invalid"
    );
    assert_eq!(stub.hits(), 0);
    stub.stop();
}

/// Python: `TestSearchClient.test_empty_query`.
#[tokio::test]
async fn search_empty_query() {
    let stub = StubServer::start(200, r#"{"results":[]}"#).await;
    let client = SearchClient::new()
        .with_tavily_base_url(stub.base_url.clone())
        .with_tavily_api_key("test-tavily-key");
    assert_eq!(client.search(None, None).await, Ok(vec![]));
    assert_eq!(client.search(Some(""), None).await, Ok(vec![]));
    assert_eq!(stub.hits(), 0);
    stub.stop();
}

/// Python: `TestSearchClient.test_remove_all_line_breaks`
/// (imported from `search_client` in Python; the Rust canonical
/// home is `ii_researcher::text`, also ported once for R08).
#[test]
fn search_remove_all_line_breaks() {
    let cases = [
        ("Hello\nWorld", "Hello World"),
        ("Hello\r\nWorld", "Hello World"),
        ("Hello\rWorld", "Hello World"),
        ("Hello World", "Hello World"),
        ("Hello\n\nWorld", "Hello  World"),
    ];
    for (input, expected) in cases {
        assert_eq!(remove_all_line_breaks(input), expected, "{input:?}");
    }
}

// ---------------------------------------------------------------------------
// tests/tool_clients/test_scrape_client.py — TestScrapeClient +
// module-level test_scrape_*
// ---------------------------------------------------------------------------

/// Adapter recording visited URLs and answering through a fixed
/// responder — the injectable stand-in for Python's patched
/// `Scraper` leaf classes.
type ScrapeResponder = dyn Fn(&str) -> Result<ScrapedContent, ScrapeError> + Send + Sync;

struct RecordingAdapter {
    calls: Arc<Mutex<Vec<String>>>,
    responder: Arc<ScrapeResponder>,
}

impl RecordingAdapter {
    fn new(
        responder: impl Fn(&str) -> Result<ScrapedContent, ScrapeError> + Send + Sync + 'static,
    ) -> RecordingAdapter {
        RecordingAdapter {
            calls: Arc::new(Mutex::new(Vec::new())),
            responder: Arc::new(responder),
        }
    }
}

#[async_trait]
impl ScrapeAdapter for RecordingAdapter {
    fn name(&self) -> &'static str {
        "BeautifulSoupScraper"
    }

    async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
        self.calls.lock().expect("calls").push(url.to_string());
        (self.responder)(url)
    }
}

fn long_content(marker: &str) -> String {
    format!(
        "{marker} content with enough plain text to pass the one hundred \
         character minimum length check easily and more words here"
    )
}

/// Compressor pipeline keeping every chunk and recording the
/// `(title, query)` pairs it was asked to compress for — the
/// stand-in for Python's mock `ContextCompressor`.
type SeenPairs = Arc<Mutex<Vec<(String, String)>>>;

fn recording_pipeline() -> (Arc<ContextCompressor>, SeenPairs) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorded = seen.clone();
    let compressor = FnCompressor(move |chunks: &[String], title: &str, query: &str| {
        recorded
            .lock()
            .expect("seen")
            .push((title.to_string(), query.to_string()));
        (0..chunks.len()).collect()
    });
    let pipeline =
        ContextCompressor::with_compressors(vec![Arc::new(compressor)], 6500, 32000, 1000, 0)
            .expect("pipeline");
    (Arc::new(pipeline), seen)
}

struct FailingCompressor;

impl Compressor for FailingCompressor {
    fn name(&self) -> &'static str {
        "failing"
    }

    fn acompress<'a>(
        &'a self,
        _chunks: &'a [String],
        _title: &'a str,
        _query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<usize>, CompressError>> + Send + 'a>> {
        Box::pin(async {
            Err(CompressError::Service(ServiceError::upstream(
                None,
                None,
                "compressor boom",
            )))
        })
    }
}

fn failing_pipeline() -> Arc<ContextCompressor> {
    Arc::new(
        ContextCompressor::with_compressors(
            vec![Arc::new(FailingCompressor)],
            6500,
            32000,
            1000,
            0,
        )
        .expect("pipeline"),
    )
}

type FactoryCallLog = Arc<Mutex<Vec<(Vec<String>, String, String)>>>;

/// Client whose scraper factory builds a `bs` scraper over
/// `adapter`, recording every `(urls, user_agent, provider)`
/// triple the factory was asked for (Python patches the `Scraper`
/// class and asserts on its construction + `run`).
fn client_with_adapter(
    query: &str,
    compressor: Arc<ContextCompressor>,
    adapter: Arc<dyn ScrapeAdapter>,
) -> (ScrapeClient, FactoryCallLog) {
    let factory_calls = Arc::new(Mutex::new(Vec::new()));
    let recorded = factory_calls.clone();
    let factory: ScraperFactory = Arc::new(move |urls, user_agent, provider| {
        recorded.lock().expect("factory calls").push((
            urls.clone(),
            user_agent.clone(),
            provider.clone(),
        ));
        Scraper::new(urls, user_agent, provider)
            .with_adapter(ScraperKind::Bs, adapter.clone())
            .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)))
    });
    let client = ScrapeClient::new(query, compressor)
        .with_scraper_provider("bs")
        .with_scraper_factory(factory);
    (client, factory_calls)
}

fn echo_adapter(title: &str) -> (Arc<RecordingAdapter>, Arc<Mutex<Vec<String>>>) {
    let title = title.to_string();
    let adapter = Arc::new(RecordingAdapter::new(move |url| {
        Ok(ScrapedContent::new(
            format!(
                "Content for {url} with enough plain text to pass the one \
                 hundred character minimum length check easily and more words"
            ),
            title.clone(),
        ))
    }));
    let calls = adapter.calls.clone();
    (adapter, calls)
}

fn stub_transport() -> Arc<ModelTransport> {
    Arc::new(
        ModelTransport::new(TransportConfig::new("http://localhost:4000", "empty"))
            .expect("transport"),
    )
}

/// Python: `TestScrapeClient.test_init_with_defaults`
/// (module globals patched to embedding model set, threshold 0.8,
/// LLM compressor on, budgets 1000/500).
///
/// Python asserts the compressor *constructor calls*; Rust asserts
/// the assembled pipeline they produce: both compressors in order
/// (embedding first, LLM second) with the patched word budgets.
#[test]
fn scrape_client_init_with_defaults() {
    let runtime = RuntimeConfig {
        compress_embedding_model: "test-embedding-model".to_string(),
        compress_similarity_threshold: 0.8,
        use_llm_compressor: true,
        compress_max_input_words: 1000,
        compress_max_output_words: 500,
        ..RuntimeConfig::default()
    };
    let client = ScrapeClient::from_runtime(
        "test query",
        &runtime,
        stub_transport(),
        Some("test-fast-model".to_string()),
    )
    .expect("client");
    assert_eq!(client.query(), "test query");
    assert_eq!(
        client.compressor().compressor_names(),
        vec!["embedding", "llm"]
    );
    assert_eq!(client.compressor().max_input_words(), 1000);
    assert_eq!(client.compressor().max_output_words(), 500);
    assert_eq!(client.compressor().chunk_size(), 1000);
    assert_eq!(client.compressor().chunk_overlap(), 0);

    // The builder underneath the client shows the same shape.
    let pipeline = build_context_compressor(
        &runtime,
        stub_transport(),
        Some("test-fast-model".to_string()),
    )
    .expect("pipeline");
    assert_eq!(pipeline.compressor_names(), vec!["embedding", "llm"]);
}

/// Python: `TestScrapeClient.test_init_with_only_llm_compressor`
/// (embedding model patched to `""`).
#[test]
fn scrape_client_init_with_only_llm_compressor() {
    let runtime = RuntimeConfig {
        compress_embedding_model: String::new(),
        use_llm_compressor: true,
        compress_max_input_words: 1000,
        compress_max_output_words: 500,
        ..RuntimeConfig::default()
    };
    let client = ScrapeClient::from_runtime(
        "test query",
        &runtime,
        stub_transport(),
        Some("test-fast-model".to_string()),
    )
    .expect("client");
    assert_eq!(client.compressor().compressor_names(), vec!["llm"]);
}

/// Python: `TestScrapeClient.test_init_with_only_embedding_compressor`
/// (`USE_LLM_COMPRESSOR` patched to `False`).
#[test]
fn scrape_client_init_with_only_embedding_compressor() {
    let runtime = RuntimeConfig {
        compress_embedding_model: "test-embedding-model".to_string(),
        compress_similarity_threshold: 0.8,
        use_llm_compressor: false,
        compress_max_input_words: 1000,
        compress_max_output_words: 500,
        ..RuntimeConfig::default()
    };
    let client =
        ScrapeClient::from_runtime("test query", &runtime, stub_transport(), None).expect("client");
    assert_eq!(client.compressor().compressor_names(), vec!["embedding"]);
    assert_eq!(client.compressor().max_input_words(), 1000);
    assert_eq!(client.compressor().max_output_words(), 500);
}

/// Python: `TestScrapeClient.test_init_with_no_compressors`
/// (raises `ValueError: No compressors available…`).
#[test]
fn scrape_client_init_with_no_compressors() {
    let runtime = RuntimeConfig {
        compress_embedding_model: String::new(),
        use_llm_compressor: false,
        ..RuntimeConfig::default()
    };
    let error = ScrapeClient::from_runtime("test query", &runtime, stub_transport(), None)
        .err()
        .expect("no compressors is an error");
    assert_eq!(error, CompressError::NoCompressorsAvailable);
    assert!(
        error.to_string().contains("No compressors available"),
        "{error}"
    );
}

/// Python: `TestScrapeClient.test_init_with_provided_context_compressor`.
#[test]
fn scrape_client_init_with_provided_context_compressor() {
    let provided = Arc::new(ContextCompressor::default());
    let client = ScrapeClient::new("test query", provided.clone());
    assert!(Arc::ptr_eq(client.compressor(), &provided));
    assert_eq!(client.query(), "test query");
}

/// Python: `TestScrapeClient.test_handle_github_link`.
#[test]
fn scrape_client_handle_github_link() {
    assert_eq!(
        handle_github_link("https://github.com/user/repo/blob/master/file.py"),
        "https://raw.githubusercontent.com/user/repo/master/file.py"
    );
    assert_eq!(
        handle_github_link("https://example.com/page"),
        "https://example.com/page"
    );
    assert_eq!(
        handle_github_link("https://github.com/user/repo"),
        "https://github.com/user/repo"
    );
}

/// Python: `TestScrapeClient.test_scrape_urls`.
///
/// Python's mock `Scraper.run` returns dicts without a `url` key;
/// Rust `RawPageData` always carries the URL, and `raw_content`
/// is the real cleaned adapter text rather than a canned string.
#[tokio::test]
async fn scrape_client_scrape_urls() {
    let (compressor, _) = recording_pipeline();
    let (adapter, adapter_calls) = echo_adapter("Test Title");
    let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
    let (client, factory_calls) = client_with_adapter("test query", compressor, adapter_dyn);

    let result = client
        .scrape_urls(vec!["https://example.com".to_string()])
        .await;

    assert_eq!(factory_calls.lock().expect("factory calls").len(), 1);
    let (urls, _user_agent, provider) = &factory_calls.lock().expect("factory calls")[0];
    assert_eq!(
        urls.as_slice(),
        ["https://example.com".to_string()].as_slice()
    );
    assert_eq!(provider, "bs");
    assert_eq!(
        adapter_calls.lock().expect("calls").clone(),
        vec!["https://example.com".to_string()]
    );
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].url, "https://example.com");
    assert_eq!(result[0].title, "Test Title");
    assert!(
        result[0]
            .raw_content
            .as_deref()
            .expect("raw content")
            .contains("Content for"),
        "{:?}",
        result[0].raw_content
    );
}

/// Python: `TestScrapeClient.test_scrape_urls_error`
/// (mocked `Scraper.run` raises → `_scrape_urls` returns `[]`).
///
/// Rust `Scraper::run` never raises; a failing adapter omits the
/// page, so `scrape_urls` returns the empty survivors list.
#[tokio::test]
async fn scrape_client_scrape_urls_error() {
    let (compressor, _) = recording_pipeline();
    let adapter = Arc::new(RecordingAdapter::new(|_url| {
        Err(ScrapeError::MissingApiKey("test key missing".to_string()))
    }));
    let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
    let (client, factory_calls) = client_with_adapter("test query", compressor, adapter_dyn);

    let result = client
        .scrape_urls(vec!["https://example.com".to_string()])
        .await;
    assert_eq!(factory_calls.lock().expect("factory calls").len(), 1);
    assert_eq!(result, Vec::<RawPageData>::new());
}

/// Python: module-level `test_scrape_success`.
///
/// Python's mock compressor returns the canned string
/// `"compressed content"`; the Rust recording pipeline keeps every
/// chunk, so `content` equals the single raw chunk's text. The
/// `(content, title=…, query=…)` call assertion maps to the
/// recorded `(title, query)` pair.
#[tokio::test]
async fn scrape_client_scrape_success() {
    let (compressor, seen) = recording_pipeline();
    let (adapter, _) = echo_adapter("Test Title");
    let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
    let (client, factory_calls) = client_with_adapter("test query", compressor, adapter_dyn);

    let result = client.scrape("https://example.com").await;

    assert_eq!(
        factory_calls.lock().expect("factory calls")[0].0,
        vec!["https://example.com"]
    );
    assert_eq!(
        seen.lock().expect("seen").clone(),
        vec![("Test Title".to_string(), "test query".to_string())]
    );
    assert_eq!(result.url, "https://example.com");
    assert_eq!(result.title, "Test Title");
    assert!(
        result.raw_content.contains("Content for"),
        "{}",
        result.raw_content
    );
    assert_eq!(result.content, result.raw_content);
}

/// Python: module-level `test_scrape_error`
/// (`_scrape_urls` raises → fallback page).
///
/// Rust equivalent failure: the adapter fails, the page is
/// omitted, and `scrape` returns the unavailable-page fallback.
#[tokio::test]
async fn scrape_client_scrape_error() {
    let adapter = Arc::new(RecordingAdapter::new(|_url| {
        Err(ScrapeError::MissingApiKey("test key missing".to_string()))
    }));
    let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
    let (client, _) = client_with_adapter("test query", failing_pipeline(), adapter_dyn);

    let result = client.scrape("https://example.com").await;
    assert_eq!(result.url, "https://example.com");
    assert_eq!(result.raw_content, "");
    assert_eq!(result.title, "");
    assert!(
        result.content.contains("Unable to access the content"),
        "{}",
        result.content
    );
    assert_eq!(
        result.content,
        "Unable to access the content at https://example.com. Please consider \
         exploring alternative sources to find the information you need."
    );
}

/// Python: module-level `test_scrape_with_missing_title`.
///
/// Python's scraped dict has no `title` key, so the compressor
/// title falls back to the query. Rust `RawPageData` always
/// carries a title, so an empty title plays the missing role.
#[tokio::test]
async fn scrape_client_scrape_with_missing_title() {
    let (compressor, seen) = recording_pipeline();
    let (adapter, _) = echo_adapter("");
    let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
    let (client, _) = client_with_adapter("test query", compressor, adapter_dyn);

    let result = client.scrape("https://example.com").await;
    assert_eq!(
        seen.lock().expect("seen").clone(),
        vec![("test query".to_string(), "test query".to_string())]
    );
    assert_eq!(result.title, "");
    assert!(result.content.contains("Content for"), "{}", result.content);
}

// ---------------------------------------------------------------------------
// tests/tool_clients/scraper/test_scraper.py — TestMarkdownToText,
// TestScraper
// ---------------------------------------------------------------------------

/// Python: `TestMarkdownToText.test_markdown_to_text`.
#[test]
fn scraper_markdown_to_text() {
    let result =
        markdown_to_text("# Header\n\nThis is **bold** text with a [link](https://example.com)");
    assert!(result.contains("Header"), "{result}");
    assert!(result.contains("This is bold text with a link"), "{result}");
    assert!(!result.contains("https://example.com"), "{result}");
}

/// Python: `TestScraper.test_init` (urls/user-agent/scraper key
/// stored; session `User-Agent` header set).
///
/// The header assertion maps to the wire request made with
/// [`ii_researcher::scrape::http_client`], the client `Scraper`
/// builds from its stored user agent.
#[tokio::test]
async fn scraper_init() {
    let urls = vec![
        "https://example.com".to_string(),
        "https://example.com/doc.pdf".to_string(),
        "https://arxiv.org/abs/1234.5678".to_string(),
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ".to_string(),
    ];
    let scraper = Scraper::new(urls.clone(), "Mozilla/5.0", "bs");
    assert_eq!(scraper.urls(), urls.as_slice());
    assert_eq!(scraper.user_agent(), "Mozilla/5.0");
    assert_eq!(scraper.scraper(), "bs");
    assert_eq!(scraper.max_workers(), 20);

    let stub = StubServer::start(200, "ok").await;
    let client = ii_researcher::scrape::http_client("Mozilla/5.0").expect("client");
    let _ = client.get(&stub.base_url).send().await.expect("get");
    let raw = &stub.captured()[0];
    assert!(
        raw.to_lowercase().contains("user-agent: mozilla/5.0"),
        "{raw}"
    );
    stub.stop();
}

/// Python: `TestScraper.test_init_tavily` — asserts
/// `_check_pkg("tavily_extract")` runs at construction.
///
/// Disposition (see file header): the Python package auto-install
/// check is skipped in Rust because the adapter is compiled in.
/// The observable Rust equivalent is that the `tavily_extract`
/// key is stored and routes with no setup step.
#[tokio::test]
async fn scraper_init_tavily() {
    let scraper = Scraper::new(
        vec!["https://example.com".to_string()],
        "Mozilla/5.0",
        "tavily_extract",
    )
    .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)));
    assert_eq!(scraper.scraper(), "tavily_extract");
    assert_eq!(
        scraper.get_scraper_kind("https://example.com/page").await,
        Ok(ScraperKind::TavilyExtract)
    );
}

/// Python: `TestScraper.test_run` (executor results with `None`
/// raw content filtered, order preserved).
///
/// Python mocks `extract_data_from_url` and the thread-pool
/// executor; Rust runs the real bounded-concurrency `run` over an
/// injected adapter whose third page is too short (the `None`
/// case). URLs are plain pages so routing cannot intervene (the
/// Python fixture's `.pdf`/arXiv/YouTube entries are covered by
/// the routing tests below).
#[tokio::test]
async fn scraper_run() {
    let adapter = Arc::new(RecordingAdapter::new(|url| {
        if url.ends_with("/c") {
            Ok(ScrapedContent::new("Short", "title3"))
        } else {
            let marker = if url.ends_with("/a") {
                "content1"
            } else if url.ends_with("/b") {
                "content2"
            } else {
                "content4"
            };
            Ok(ScrapedContent::new(long_content(marker), "title"))
        }
    }));
    let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
    let urls = vec![
        "https://example.com/a".to_string(),
        "https://example.com/b".to_string(),
        "https://example.com/c".to_string(),
        "https://example.com/d".to_string(),
    ];
    let scraper = Scraper::new(urls, "Mozilla/5.0", "bs")
        .with_adapter(ScraperKind::Bs, adapter_dyn)
        .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)));

    let result = scraper.run().await;
    assert_eq!(result.len(), 3);
    assert!(result[0]
        .raw_content
        .as_deref()
        .expect("raw")
        .contains("content1"));
    assert!(result[1]
        .raw_content
        .as_deref()
        .expect("raw")
        .contains("content2"));
    assert!(result[2]
        .raw_content
        .as_deref()
        .expect("raw")
        .contains("content4"));
    assert_eq!(result[0].url, "https://example.com/a");
    assert_eq!(result[2].url, "https://example.com/d");
}

/// Python: `TestScraper.test_check_pkg_already_installed` and
/// `TestScraper.test_check_pkg_needs_install`.
///
/// Both assert the Python auto-install machinery
/// (`importlib.util.find_spec("tavily")` + `subprocess.check_call`
/// pip install). That is Python-specific setup with no Rust
/// counterpart: adapters are compiled into the binary, so the
/// check is skipped by construction and the `tavily_extract`
/// kind resolves directly (see `scraper_init_tavily`).
#[test]
fn scraper_check_pkg_tests_are_python_specific() {
    assert_eq!(
        ScraperKind::from_key("tavily_extract"),
        Ok(ScraperKind::TavilyExtract)
    );
    assert_eq!(ScraperKind::TavilyExtract.class_name(), "TavilyExtract");
}

/// Python: `TestScraper.test_extract_data_from_url_success`.
///
/// See the file header for the `markdown_to_text`/`clean` mock
/// disposition: the adapter returns the Python fixture's long
/// plain-text content, which survives the real normalization
/// unchanged.
#[tokio::test]
async fn scraper_extract_data_from_url_success() {
    let content = "This is a long content with more than 100 characters to pass the \
                   length check in extract_data_from_url. It needs to be quite verbose.";
    let adapter = Arc::new(RecordingAdapter::new(move |_url| {
        Ok(ScrapedContent::new(content, "Title"))
    }));
    let calls = adapter.calls.clone();
    let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
    let scraper = Scraper::new(vec!["https://example.com".to_string()], "Mozilla/5.0", "bs")
        .with_adapter(ScraperKind::Bs, adapter_dyn)
        .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)));

    let result = scraper.extract_data_from_url("https://example.com").await;
    assert_eq!(
        calls.lock().expect("calls").clone(),
        vec!["https://example.com"]
    );
    assert_eq!(result.url, "https://example.com");
    assert_eq!(result.title, "Title");
    assert_eq!(result.raw_content.as_deref(), Some(content));
}

/// Python: `TestScraper.test_extract_data_from_url_arxiv`.
#[tokio::test]
async fn scraper_extract_data_from_url_arxiv() {
    let adapter = Arc::new(RecordingAdapter::new(|_url| {
        Ok(ScrapedContent::new(long_content("Long content"), "Title"))
    }));
    let calls = adapter.calls.clone();
    let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
    let scraper = Scraper::new(
        vec!["https://arxiv.org/abs/1234.5678".to_string()],
        "Mozilla/5.0",
        "bs",
    )
    .with_adapter(ScraperKind::Bs, adapter_dyn)
    .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)));

    let result = scraper
        .extract_data_from_url("https://arxiv.org/abs/1234.5678")
        .await;
    assert_eq!(
        calls.lock().expect("calls").clone(),
        vec!["https://arxiv.org/html/1234.5678"]
    );
    assert_eq!(result.url, "https://arxiv.org/html/1234.5678");
}

/// Python: `TestScraper.test_extract_data_from_url_content_too_short`.
#[tokio::test]
async fn scraper_extract_data_from_url_content_too_short() {
    let adapter = Arc::new(RecordingAdapter::new(|_url| {
        Ok(ScrapedContent::new("Short", "Title"))
    }));
    let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
    let scraper = Scraper::new(vec!["https://example.com".to_string()], "Mozilla/5.0", "bs")
        .with_adapter(ScraperKind::Bs, adapter_dyn)
        .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)));

    let result = scraper.extract_data_from_url("https://example.com").await;
    assert_eq!(result.url, "https://example.com");
    assert_eq!(result.raw_content, None);
    assert_eq!(result.title, "Title");
}

/// Python: `TestScraper.test_extract_data_from_url_exception`.
#[tokio::test]
async fn scraper_extract_data_from_url_exception() {
    let adapter = Arc::new(RecordingAdapter::new(|_url| {
        Err(ScrapeError::MissingApiKey("test key missing".to_string()))
    }));
    let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
    let scraper = Scraper::new(vec!["https://example.com".to_string()], "Mozilla/5.0", "bs")
        .with_adapter(ScraperKind::Bs, adapter_dyn)
        .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)));

    let result = scraper.extract_data_from_url("https://example.com").await;
    assert_eq!(result.url, "https://example.com");
    assert_eq!(result.raw_content, None);
    assert_eq!(result.title, "");
}

/// Probe recording every consulted URL, standing in for Python's
/// mocked `is_pdf_url`.
struct RecordingProbe {
    result: bool,
    calls: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl PdfUrlProbe for RecordingProbe {
    async fn is_pdf_url(&self, url: &str) -> bool {
        self.calls
            .lock()
            .expect("probe calls")
            .push(url.to_string());
        self.result
    }
}

/// Python: `TestScraper.test_get_scraper_pdf`.
#[tokio::test]
async fn scraper_get_scraper_pdf() {
    // Pure routing: extension wins, HEAD verdict wins for the rest.
    assert_eq!(
        route_kind_for_key("https://example.com/document.pdf", "bs", false),
        Ok(ScraperKind::Pdf)
    );
    assert_eq!(
        route_kind_for_key("https://example.com/document", "bs", true),
        Ok(ScraperKind::Pdf)
    );

    // Through the dispatcher: the `.pdf` suffix short-circuits the
    // probe (Python's `or` does the same); other URLs consult it.
    let probe = Arc::new(RecordingProbe {
        result: true,
        calls: Arc::new(Mutex::new(Vec::new())),
    });
    let probe_calls = probe.calls.clone();
    let scraper = Scraper::new(vec!["https://example.com".to_string()], "Mozilla/5.0", "bs")
        .with_pdf_probe(probe);
    assert_eq!(
        scraper
            .get_scraper_kind("https://example.com/document.pdf")
            .await,
        Ok(ScraperKind::Pdf)
    );
    assert!(probe_calls.lock().expect("probe calls").is_empty());
    assert_eq!(
        scraper
            .get_scraper_kind("https://example.com/document")
            .await,
        Ok(ScraperKind::Pdf)
    );
    assert_eq!(
        probe_calls.lock().expect("probe calls").clone(),
        vec!["https://example.com/document"]
    );
}

/// Python: `TestScraper.test_get_scraper_youtube`.
#[tokio::test]
async fn scraper_get_scraper_youtube() {
    let youtube_urls = [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
    ];
    for url in youtube_urls {
        assert_eq!(
            route_kind_for_key(url, "bs", false),
            Ok(ScraperKind::Youtube),
            "{url}"
        );
    }
    let scraper = Scraper::new(vec!["https://example.com".to_string()], "Mozilla/5.0", "bs")
        .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)));
    for url in youtube_urls {
        assert_eq!(
            scraper.get_scraper_kind(url).await,
            Ok(ScraperKind::Youtube)
        );
    }
}

/// Python: `TestScraper.test_get_scraper_default`.
#[test]
fn scraper_get_scraper_default() {
    let cases = [
        ("bs", ScraperKind::Bs),
        ("browser", ScraperKind::Browser),
        ("tavily_extract", ScraperKind::TavilyExtract),
        ("firecrawl", ScraperKind::Firecrawl),
        ("jina", ScraperKind::Jina),
    ];
    for (key, expected) in cases {
        assert_eq!(
            route_kind_for_key("https://example.com/page", key, false),
            Ok(expected),
            "{key}"
        );
    }
}

/// Python: `TestScraper.test_get_scraper_invalid`
/// (raises `Exception` matching "Scraper not found").
#[tokio::test]
async fn scraper_get_scraper_invalid() {
    let scraper = Scraper::new(
        vec!["https://example.com".to_string()],
        "Mozilla/5.0",
        "invalid_scraper",
    )
    .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)));

    let error = scraper
        .get_scraper_kind("https://example.com/page")
        .await
        .expect_err("invalid scraper key");
    assert_eq!(error, ScrapeError::ScraperNotFound);
    assert!(error.to_string().contains("Scraper not found"), "{error}");

    // The dispatcher's exception page for the same failure.
    let page = scraper
        .extract_data_from_url("https://example.com/page")
        .await;
    assert_eq!(
        page,
        RawPageData {
            url: "https://example.com/page".to_string(),
            raw_content: None,
            title: String::new(),
        }
    );
}

// ---------------------------------------------------------------------------
// tests/tool_clients/scraper/test_scraper_utils.py
// ---------------------------------------------------------------------------

/// Python: `TestExtractTitle.test_extract_title_with_title`.
#[test]
fn scraper_utils_extract_title_with_title() {
    let html = "<html><head><title>Test Title</title></head><body></body></html>";
    assert_eq!(extract_title(html), "Test Title");
}

/// Python: `TestExtractTitle.test_extract_title_without_title`.
#[test]
fn scraper_utils_extract_title_without_title() {
    let html = "<html><head></head><body></body></html>";
    assert_eq!(extract_title(html), "");
}

/// Python: `TestCleanSoup.test_remove_unwanted_tags`.
///
/// Rust has no soup object (see file header): removed elements
/// are asserted by their text being absent from the readable
/// text, and the kept `<div>` by its text being present.
#[test]
fn scraper_utils_clean_soup_remove_unwanted_tags() {
    let html = r#"
        <html>
            <head><title>Test</title></head>
            <body>
                <script>console.log('test');</script>
                <style>.test{color:red;}</style>
                <div>Keep this content</div>
                <footer>Footer content</footer>
                <header>Header content</header>
                <nav>Navigation</nav>
                <menu>Menu items</menu>
                <sidebar>Sidebar content</sidebar>
                <svg>SVG content</svg>
            </body>
        </html>
        "#;
    let text = extract_readable_text(html);
    for removed in [
        "console.log",
        ".test{color:red;}",
        "Footer content",
        "Header content",
        "Navigation",
        "Menu items",
        "Sidebar content",
        "SVG content",
    ] {
        assert!(!text.contains(removed), "{removed} leaked into {text:?}");
    }
    assert!(text.contains("Keep this content"), "{text}");
}

/// Python: `TestCleanSoup.test_remove_disallowed_classes`.
#[test]
fn scraper_utils_clean_soup_remove_disallowed_classes() {
    let html = r#"
        <html>
            <body>
                <div class="content">Keep this</div>
                <div class="nav">Remove this</div>
                <div class="content menu">Remove this</div>
                <div class="sidebar">Remove this</div>
                <div class="footer extra">Remove this</div>
            </body>
        </html>
        "#;
    let text = extract_readable_text(html);
    assert_eq!(text, "Keep this");
}

/// Python: `TestGetTextFromSoup.test_get_text_formatting`.
#[test]
fn scraper_utils_get_text_formatting() {
    let html = r#"
        <html>
            <body>
                <div>First paragraph</div>
                <div>Second   paragraph  with    spaces</div>
                <div>
                    Third paragraph
                    with line breaks
                </div>
            </body>
        </html>
        "#;
    let text = extract_readable_text(html);
    assert!(text.contains("First paragraph"), "{text}");
    assert!(text.contains("Second paragraph with spaces"), "{text}");
    assert!(text.contains("Third paragraph with line breaks"), "{text}");
    assert!(!text.contains("  "), "{text}");
}

/// Python: `TestIsPdfUrl.test_pdf_url_true`.
#[tokio::test]
async fn scraper_utils_is_pdf_url_true() {
    let stub =
        StubServer::start_with_headers(200, &[("Content-Type", "application/pdf")], "").await;
    let url = format!("{}/document.pdf", stub.base_url);
    assert!(is_pdf_url(&reqwest::Client::new(), &url).await);
    let raw = &stub.captured()[0];
    assert!(raw.starts_with("HEAD /document.pdf"), "{raw}");
    stub.stop();
}

/// Python: `TestIsPdfUrl.test_pdf_url_false`.
#[tokio::test]
async fn scraper_utils_is_pdf_url_false() {
    let stub = StubServer::start_with_headers(200, &[("Content-Type", "text/html")], "").await;
    let url = format!("{}/page.html", stub.base_url);
    assert!(!is_pdf_url(&reqwest::Client::new(), &url).await);
    stub.stop();
}

/// Python: `TestIsPdfUrl.test_pdf_url_exception`.
#[tokio::test]
async fn scraper_utils_is_pdf_url_exception() {
    let url = closed_port_url("/broken");
    assert!(!is_pdf_url(&reqwest::Client::new(), &url).await);
}
