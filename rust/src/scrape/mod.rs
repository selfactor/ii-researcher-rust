//! Page extraction adapters and shared scraper types.
//!
//! Port of `ii_researcher/tool_clients/scraper/scraper.py` (`Scraper`)
//! together with the result shapes produced by
//! `ii_researcher/tool_clients/scrape_client.py` (`ScrapeClient`).
//! Python adapters return a `(content, title)` pair and failures surface
//! as an empty pair (or, for a missing Tavily key, an exception at
//! construction). The Rust seam mirrors that public boundary: an adapter
//! returns [`ScrapedContent`], maps transport/upstream failures to the
//! empty pair, and reserves [`ScrapeError`] for configuration faults —
//! an unknown scraper key (`"Scraper not found."`) and a missing API
//! key — which the dispatch layer turns into the Python
//! `raw_content: None` result. Credentials are never stored in error
//! values, so serialized errors cannot leak them.

pub mod browser;
pub mod clean;
pub mod client;
pub mod firecrawl;
pub mod html;
pub mod http_html;
pub mod jina;
pub mod links;
pub mod pdf;
pub mod route;
pub mod tavily;
pub mod youtube;

use std::fmt;
use std::sync::Arc;

/// Default `User-Agent` from `ScrapeClient._scrape_urls`, used when no
/// run config supplies one.
pub const DEFAULT_USER_AGENT: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) \
    AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36";

/// Output of one adapter call: the Python `(content, title)` pair.
/// `content` is still in the provider's native form (plain text for the
/// HTML adapter, markdown for Firecrawl/Jina) before the R44
/// normalization in [`clean`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrapedContent {
    pub content: String,
    pub title: String,
}

impl ScrapedContent {
    pub fn new(content: impl Into<String>, title: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            title: title.into(),
        }
    }

    /// The Python failure pair `("", "")`.
    pub fn empty() -> Self {
        Self::new("", "")
    }
}

/// One page after extraction and R44 normalization: the
/// `{"url", "raw_content", "title"}` mapping `Scraper.run` returns.
/// `raw_content` is `None` when extraction failed or the content was
/// shorter than 100 characters before cleaning (title is preserved in
/// the too-short case, empty on provider exceptions, matching Python).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RawPageData {
    pub url: String,
    pub raw_content: Option<String>,
    pub title: String,
}

/// One page after `ScrapeClient.scrape` adds compressed `content`
/// alongside the normalized `raw_content`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompressedPageData {
    pub url: String,
    pub raw_content: String,
    pub title: String,
    pub content: String,
}

/// Configuration faults an adapter or the router can raise before any
/// request is sent. Upstream failures are not represented here; they
/// map to [`ScrapedContent::empty`] as in Python.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScrapeError {
    /// The configured scraper key is not in `SCRAPER_CLASSES`.
    ScraperNotFound,
    /// A required API key environment variable is unset or empty.
    /// Carries the provider-facing message only, never the key.
    MissingApiKey(String),
}

impl fmt::Display for ScrapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ScrapeError::ScraperNotFound => write!(f, "Scraper not found."),
            ScrapeError::MissingApiKey(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ScrapeError {}

/// Injectable async adapter seam implemented by every provider
/// (plain HTML, Firecrawl, Jina, Tavily Extract, and the PDF /
/// YouTube / browser adapters).
#[async_trait::async_trait]
pub trait ScrapeAdapter: Send + Sync {
    /// Python scraper class name, used in the `=== Using %s ===` log.
    fn name(&self) -> &'static str;

    /// Extract `(content, title)` for `url`. Upstream failures return
    /// [`ScrapedContent::empty`]; a missing API key returns
    /// [`ScrapeError::MissingApiKey`] without sending a request.
    async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError>;
}

/// Build the shared HTTP client carrying the session `User-Agent`
/// header Python sets on its `requests.Session`. Uses reqwest with
/// rustls.
pub fn http_client(user_agent: &str) -> Result<reqwest::Client, reqwest::Error> {
    reqwest::Client::builder().user_agent(user_agent).build()
}

/// Build the shared HTTP client with the default user agent.
pub fn default_http_client() -> Result<reqwest::Client, reqwest::Error> {
    http_client(DEFAULT_USER_AGENT)
}

/// Read a credential from the environment, treating an empty value as
/// missing (Python falsiness: `os.environ.get(...)` results are
/// checked with `if not` by the Jina/Tavily adapters).
pub(crate) fn env_key(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

/// Decode an HTML response body following the baseline's charset
/// behavior: Python passes `response.content` bytes to BeautifulSoup
/// with `from_encoding=response.encoding`, where `response.encoding`
/// is the `charset` parameter of the Content-Type header (requests'
/// `get_encoding_from_headers`). With no header charset, libxml2
/// sniffs a `<meta charset>` declaration, then detects UTF-8, then
/// falls back to Latin-1. `encoding_rs` applies the WHATWG label
/// mapping (`iso-8859-1` decodes as windows-1252, which agrees with
/// ISO-8859-1 on all printable characters).
pub(crate) fn decode_html(bytes: &[u8], content_type: Option<&str>) -> String {
    let header_charset = content_type.and_then(charset_from_content_type);
    let sniffed_charset = if header_charset.is_none() {
        sniff_meta_charset(bytes)
    } else {
        None
    };
    for label in header_charset.iter().chain(sniffed_charset.iter()) {
        if let Some(encoding) = encoding_rs::Encoding::for_label(label.as_bytes()) {
            return encoding.decode(bytes).0.into_owned();
        }
    }
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_string(),
        Err(_) => encoding_rs::WINDOWS_1252.decode(bytes).0.into_owned(),
    }
}

/// Extract the `charset` parameter from a Content-Type header value.
fn charset_from_content_type(content_type: &str) -> Option<String> {
    content_type.split(';').skip(1).find_map(|part| {
        let (name, value) = part.split_once('=')?;
        if name.trim().eq_ignore_ascii_case("charset") {
            let value = value.trim().trim_matches('"').trim_matches('\'');
            if value.is_empty() {
                None
            } else {
                Some(value.to_string())
            }
        } else {
            None
        }
    })
}

/// Lightweight `<meta charset>` prescan of the first 1024 bytes,
/// mirroring libxml2's fallback sniffing when no header charset is
/// present.
fn sniff_meta_charset(bytes: &[u8]) -> Option<String> {
    let head = &bytes[..bytes.len().min(1024)];
    let haystack = String::from_utf8_lossy(head).to_lowercase();
    let pos = haystack.find("charset")?;
    let rest = haystack[pos + "charset".len()..]
        .trim_start()
        .trim_start_matches('=')
        .trim_start();
    let token: String = rest
        .chars()
        .skip_while(|c| *c == '"' || *c == '\'')
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    if token.is_empty() {
        None
    } else {
        Some(token)
    }
}

/// Missing-key error with the provider's environment variable name.
/// The Tavily wording matches the Python exception text exactly.
pub(crate) fn missing_key_error(provider: &str, env_name: &str) -> ScrapeError {
    if provider == "Tavily" {
        ScrapeError::MissingApiKey(format!(
            "Tavily API key not found. Please set the {env_name} environment variable."
        ))
    } else {
        ScrapeError::MissingApiKey(format!(
            "{provider} API key not found. Please set the {env_name} environment variable."
        ))
    }
}

/// Python `ThreadPoolExecutor(max_workers=20)` bound for `Scraper.run`.
pub const DEFAULT_MAX_WORKERS: usize = 20;

/// Injectable HEAD probe behind the `.pdf` content-type routing
/// branch (`is_pdf_url` in `scraper/utils.py`). The default impl
/// performs the real HEAD request; tests inject fixed or recording
/// probes so routing never depends on the network.
#[async_trait::async_trait]
pub trait PdfUrlProbe: Send + Sync {
    /// Whether a HEAD response for `url` declares
    /// `application/pdf`.
    async fn is_pdf_url(&self, url: &str) -> bool;
}

/// Default [`PdfUrlProbe`] over the shared session client.
#[derive(Debug, Clone)]
pub struct ClientPdfUrlProbe {
    client: reqwest::Client,
}

impl ClientPdfUrlProbe {
    pub fn new(client: reqwest::Client) -> Self {
        Self { client }
    }
}

#[async_trait::async_trait]
impl PdfUrlProbe for ClientPdfUrlProbe {
    async fn is_pdf_url(&self, url: &str) -> bool {
        route::is_pdf_url(&self.client, url).await
    }
}

/// [`PdfUrlProbe`] answering a constant verdict, for tests and
/// callers that already know the probe outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedPdfUrlProbe {
    is_pdf: bool,
}

impl FixedPdfUrlProbe {
    pub fn new(is_pdf: bool) -> Self {
        Self { is_pdf }
    }
}

#[async_trait::async_trait]
impl PdfUrlProbe for FixedPdfUrlProbe {
    async fn is_pdf_url(&self, _url: &str) -> bool {
        self.is_pdf
    }
}

/// One adapter per `SCRAPER_CLASSES` entry, selected by
/// [`route::ScraperKind`]. The default set wires every actual leaf
/// adapter over the shared session client; builders on [`Scraper`]
/// replace individual entries with injected adapters.
#[derive(Clone)]
struct AdapterSet {
    pdf: Arc<dyn ScrapeAdapter>,
    bs: Arc<dyn ScrapeAdapter>,
    browser: Arc<dyn ScrapeAdapter>,
    tavily_extract: Arc<dyn ScrapeAdapter>,
    youtube: Arc<dyn ScrapeAdapter>,
    firecrawl: Arc<dyn ScrapeAdapter>,
    jina: Arc<dyn ScrapeAdapter>,
}

impl AdapterSet {
    fn default_set(client: &reqwest::Client, user_agent: &str) -> Self {
        Self {
            pdf: Arc::new(pdf::PdfScraper::new().with_fetcher(Arc::new(
                pdf::ReqwestPdfFetcher::with_client(client.clone()),
            ))),
            bs: Arc::new(http_html::HttpHtmlScraper::new(client.clone())),
            browser: Arc::new(browser::BrowserScraper::with_config(
                browser::BrowserConfig {
                    user_agent: user_agent.to_string(),
                    ..browser::BrowserConfig::default()
                },
            )),
            tavily_extract: Arc::new(tavily::TavilyExtractScraper::new(client.clone())),
            youtube: Arc::new(youtube::YoutubeScraper::new()),
            firecrawl: Arc::new(firecrawl::FirecrawlScraper::new(client.clone())),
            jina: Arc::new(jina::JinaScraper::new(client.clone())),
        }
    }

    fn for_kind(&self, kind: route::ScraperKind) -> &Arc<dyn ScrapeAdapter> {
        match kind {
            route::ScraperKind::Pdf => &self.pdf,
            route::ScraperKind::Bs => &self.bs,
            route::ScraperKind::Browser => &self.browser,
            route::ScraperKind::TavilyExtract => &self.tavily_extract,
            route::ScraperKind::Youtube => &self.youtube,
            route::ScraperKind::Firecrawl => &self.firecrawl,
            route::ScraperKind::Jina => &self.jina,
        }
    }

    fn set(&mut self, kind: route::ScraperKind, adapter: Arc<dyn ScrapeAdapter>) {
        match kind {
            route::ScraperKind::Pdf => self.pdf = adapter,
            route::ScraperKind::Bs => self.bs = adapter,
            route::ScraperKind::Browser => self.browser = adapter,
            route::ScraperKind::TavilyExtract => self.tavily_extract = adapter,
            route::ScraperKind::Youtube => self.youtube = adapter,
            route::ScraperKind::Firecrawl => self.firecrawl = adapter,
            route::ScraperKind::Jina => self.jina = adapter,
        }
    }
}

/// Batch scrape dispatcher ported from `Scraper` in
/// `ii_researcher/tool_clients/scraper/scraper.py` (`run` and
/// `extract_data_from_url`).
///
/// Python stores the URL list, the session (carrying the
/// `User-Agent`) and the configured scraper key, then maps
/// `extract_data_from_url` over the URLs on a 20-worker thread pool
/// (`executor.map` preserves input order) and drops every result
/// whose `raw_content` is `None`. The async port keeps that shape:
/// [`Scraper::run`] spawns one task per URL bounded by a
/// [`DEFAULT_MAX_WORKERS`] semaphore, fills slots by input index so
/// completion order never changes output order, and omits failed
/// or too-short pages.
///
/// Per URL, [`Scraper::extract_data_from_url`] rewrites arXiv
/// abstract links, routes via [`route::route_kind_for_key`] (`.pdf`
/// suffix, then the HEAD probe, then YouTube, then the configured
/// key), calls the selected adapter, and applies the R44
/// normalization in [`clean`]. Adapter/construction failures —
/// including an unknown configured key and missing API keys —
/// become the Python exception page (`raw_content: None`, empty
/// title), so a bad provider never fails the batch. The Python
/// `tavily_extract` package auto-install check has no Rust
/// equivalent: the adapter is compiled in and a missing key
/// surfaces per URL as above.
#[derive(Clone)]
pub struct Scraper {
    urls: Vec<String>,
    user_agent: String,
    scraper: String,
    adapters: AdapterSet,
    pdf_probe: Arc<dyn PdfUrlProbe>,
    max_workers: usize,
}

impl Scraper {
    /// Dispatcher for `urls` with the configured provider key
    /// `scraper`, mirroring `Scraper(urls, user_agent, scraper)`.
    /// All seven leaf adapters are wired over one shared HTTP
    /// client carrying `user_agent`; replace any of them with
    /// [`Scraper::with_adapter`].
    pub fn new(
        urls: Vec<String>,
        user_agent: impl Into<String>,
        scraper: impl Into<String>,
    ) -> Self {
        let user_agent = user_agent.into();
        let client = http_client(&user_agent).unwrap_or_else(|_| reqwest::Client::new());
        Self {
            adapters: AdapterSet::default_set(&client, &user_agent),
            pdf_probe: Arc::new(ClientPdfUrlProbe::new(client)),
            urls,
            user_agent,
            scraper: scraper.into(),
            max_workers: DEFAULT_MAX_WORKERS,
        }
    }

    /// Replace the adapter selected for `kind` (test doubles and
    /// alternate transports).
    pub fn with_adapter(
        mut self,
        kind: route::ScraperKind,
        adapter: Arc<dyn ScrapeAdapter>,
    ) -> Self {
        self.adapters.set(kind, adapter);
        self
    }

    /// Replace the HEAD probe used by the `.pdf` routing branch.
    pub fn with_pdf_probe(mut self, probe: Arc<dyn PdfUrlProbe>) -> Self {
        self.pdf_probe = probe;
        self
    }

    /// Bound concurrent scrapes (Python: 20). Zero clamps to one.
    pub fn with_max_workers(mut self, max_workers: usize) -> Self {
        self.max_workers = max_workers.max(1);
        self
    }

    pub fn urls(&self) -> &[String] {
        &self.urls
    }

    /// The raw configured provider key, exactly as stored.
    pub fn scraper(&self) -> &str {
        &self.scraper
    }

    pub fn user_agent(&self) -> &str {
        &self.user_agent
    }

    pub fn max_workers(&self) -> usize {
        self.max_workers
    }

    /// The `get_scraper` decision for `link` (which Python calls
    /// with the arXiv-rewritten link): `.pdf` suffix first without
    /// probing, then the HEAD verdict, then YouTube, then the
    /// configured key. An unknown configured key errors only on
    /// the fallback branch, as in Python.
    pub async fn get_scraper_kind(&self, link: &str) -> Result<route::ScraperKind, ScrapeError> {
        if link.ends_with(".pdf") {
            return route::route_kind_for_key(link, &self.scraper, false);
        }
        let head_is_pdf = self.pdf_probe.is_pdf_url(link).await;
        route::route_kind_for_key(link, &self.scraper, head_is_pdf)
    }

    /// Extract and normalize one page, mirroring
    /// `extract_data_from_url`: arXiv rewrite first, then routing,
    /// adapter call, and R44 cleaning. Any failure (unknown
    /// scraper, missing key, adapter error) yields the Python
    /// exception page for the rewritten link: `raw_content: None`
    /// and an empty title.
    pub async fn extract_data_from_url(&self, link: &str) -> RawPageData {
        let link = route::rewrite_arxiv_link(link);
        match self.extract_rewritten(&link).await {
            Ok(page) => page,
            Err(_) => RawPageData {
                url: link,
                raw_content: None,
                title: String::new(),
            },
        }
    }

    async fn extract_rewritten(&self, link: &str) -> Result<RawPageData, ScrapeError> {
        let kind = self.get_scraper_kind(link).await?;
        let output = self.adapters.for_kind(kind).scrape(link).await?;
        Ok(clean::raw_page_data(link, output))
    }

    /// Scrape every stored URL concurrently (bounded by
    /// `max_workers`), preserving input order, and omit pages
    /// whose extraction failed or was too short — Python's
    /// `run()` filter on `raw_content is not None`.
    pub async fn run(&self) -> Vec<RawPageData> {
        let semaphore = Arc::new(tokio::sync::Semaphore::new(self.max_workers.max(1)));
        let mut tasks = tokio::task::JoinSet::new();
        for (index, url) in self.urls.iter().enumerate() {
            let scraper = self.clone();
            let permit_slot = semaphore.clone();
            let url = url.clone();
            tasks.spawn(async move {
                let _permit = permit_slot
                    .acquire_owned()
                    .await
                    .expect("scrape semaphore is never closed");
                let page = scraper.extract_data_from_url(&url).await;
                (index, page)
            });
        }
        let mut slots: Vec<Option<RawPageData>> = (0..self.urls.len()).map(|_| None).collect();
        while let Some(joined) = tasks.join_next().await {
            // A panicked task leaves its slot empty and is omitted
            // like a failed page; extract_data_from_url itself
            // converts adapter failures to pages, never errors.
            if let Ok((index, page)) = joined {
                slots[index] = Some(page);
            }
        }
        slots
            .into_iter()
            .flatten()
            .filter(|page| page.raw_content.is_some())
            .collect()
    }
}

/// Loopback HTTP stub for adapter tests: serves canned responses on a
/// background thread and records every raw request it receives.
#[cfg(test)]
pub(crate) struct StubServer {
    addr: std::net::SocketAddr,
    requests: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

#[cfg(test)]
impl StubServer {
    /// Start a stub that answers `expected` connections, invoking
    /// `handler(request_text) -> (status, headers, body)` per request.
    pub(crate) fn start<F>(expected: usize, handler: F) -> Self
    where
        F: Fn(&str) -> (u16, Vec<(String, String)>, String) + Send + 'static,
    {
        Self::start_bytes(expected, move |request| {
            let (status, headers, body) = handler(request);
            (status, headers, body.into_bytes())
        })
    }

    /// Like [`Self::start`] but the handler returns raw body bytes,
    /// for charset fixtures that are not valid UTF-8.
    pub(crate) fn start_bytes<F>(expected: usize, handler: F) -> Self
    where
        F: Fn(&str) -> (u16, Vec<(String, String)>, Vec<u8>) + Send + 'static,
    {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub server");
        let addr = listener.local_addr().expect("stub addr");
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = requests.clone();
        std::thread::spawn(move || {
            for _ in 0..expected {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                let mut buffer: Vec<u8> = Vec::new();
                let mut chunk = [0u8; 4096];
                let header_end = loop {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break None,
                        Ok(n) => {
                            buffer.extend_from_slice(&chunk[..n]);
                            if let Some(pos) = find_subsequence(&buffer, b"\r\n\r\n") {
                                break Some(pos + 4);
                            }
                        }
                    }
                };
                let Some(header_end) = header_end else {
                    return;
                };
                let head = String::from_utf8_lossy(&buffer[..header_end]).to_lowercase();
                let content_length: usize = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .and_then(|value| value.trim().parse().ok())
                    .unwrap_or(0);
                while buffer.len() < header_end + content_length {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => buffer.extend_from_slice(&chunk[..n]),
                    }
                }
                let request = String::from_utf8_lossy(&buffer).to_string();
                recorded.lock().expect("record").push(request.clone());
                let (status, headers, body) = handler(&request);
                let mut response = format!(
                    "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                )
                .into_bytes();
                for (name, value) in headers {
                    response.extend_from_slice(format!("{name}: {value}\r\n").as_bytes());
                }
                response.extend_from_slice(b"\r\n");
                response.extend_from_slice(&body);
                let _ = stream.write_all(&response);
            }
        });
        Self { addr, requests }
    }

    /// Base URL (`http://127.0.0.1:{port}`) or `base + path`.
    pub(crate) fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }

    pub(crate) fn hit_count(&self) -> usize {
        self.requests.lock().expect("record").len()
    }

    pub(crate) fn recorded(&self) -> Vec<String> {
        self.requests.lock().expect("record").clone()
    }
}

#[cfg(test)]
fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeAdapter;

    #[async_trait::async_trait]
    impl ScrapeAdapter for FakeAdapter {
        fn name(&self) -> &'static str {
            "FakeAdapter"
        }

        async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
            Ok(ScrapedContent::new(
                format!("content for {url}"),
                "Fake Title",
            ))
        }
    }

    #[tokio::test]
    async fn adapter_seam_is_injectable() {
        let adapter: Box<dyn ScrapeAdapter> = Box::new(FakeAdapter);
        assert_eq!(adapter.name(), "FakeAdapter");
        let out = adapter.scrape("https://example.com").await.expect("scrape");
        assert_eq!(out.content, "content for https://example.com");
        assert_eq!(out.title, "Fake Title");
    }

    #[test]
    fn raw_page_data_serializes_python_fields() {
        let page = RawPageData {
            url: "https://example.com".to_string(),
            raw_content: Some("text".to_string()),
            title: "T".to_string(),
        };
        let value = serde_json::to_value(&page).expect("serialize");
        assert_eq!(value["url"], "https://example.com");
        assert_eq!(value["raw_content"], "text");
        assert_eq!(value["title"], "T");
        let missing = RawPageData {
            raw_content: None,
            ..page
        };
        assert_eq!(
            serde_json::to_value(&missing).expect("serialize")["raw_content"],
            serde_json::Value::Null
        );
    }

    #[test]
    fn scraper_not_found_message_matches_python() {
        assert_eq!(
            ScrapeError::ScraperNotFound.to_string(),
            "Scraper not found."
        );
    }

    #[test]
    fn decode_html_honors_content_type_charset() {
        // ISO-8859-1 bytes for "Café Résumé" (invalid as UTF-8).
        let latin1: &[u8] = b"Caf\xe9 R\xe9sum\xe9";
        assert_eq!(
            decode_html(latin1, Some("text/html; charset=ISO-8859-1")),
            "Café Résumé"
        );
        assert_eq!(
            decode_html(latin1, Some("text/html; CHARSET=iso8859-1")),
            "Café Résumé"
        );
        // No charset: invalid UTF-8 falls back to windows-1252,
        // valid UTF-8 is kept as-is (libxml2-compatible outcomes).
        assert_eq!(decode_html(latin1, None), "Café Résumé");
        assert_eq!(decode_html("Café Résumé".as_bytes(), None), "Café Résumé");
        // Meta charset sniffing when the header has none.
        let meta_page: &[u8] =
            b"<html><head><meta charset=\"ISO-8859-1\"></head><body>Caf\xe9</body></html>";
        assert!(decode_html(meta_page, None).contains("Café"));
    }

    #[test]
    fn default_client_builds() {
        assert!(default_http_client().is_ok());
        assert!(http_client("Agent/1.0").is_ok());
    }

    // ---- R45 dispatch / batch tests ----

    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    use crate::scrape::route::ScraperKind;

    const ALL_KINDS: [ScraperKind; 7] = [
        ScraperKind::Pdf,
        ScraperKind::Bs,
        ScraperKind::Browser,
        ScraperKind::TavilyExtract,
        ScraperKind::Youtube,
        ScraperKind::Firecrawl,
        ScraperKind::Jina,
    ];

    type Responder = dyn Fn(&str) -> Result<ScrapedContent, ScrapeError> + Send + Sync;

    struct RecordingAdapter {
        name: &'static str,
        calls: Arc<Mutex<Vec<String>>>,
        responder: Arc<Responder>,
        delay: Arc<dyn Fn(&str) -> Duration + Send + Sync>,
        in_flight: Arc<AtomicUsize>,
        max_in_flight: Arc<AtomicUsize>,
    }

    impl RecordingAdapter {
        fn new(
            name: &'static str,
            calls: Arc<Mutex<Vec<String>>>,
            responder: impl Fn(&str) -> Result<ScrapedContent, ScrapeError> + Send + Sync + 'static,
        ) -> Self {
            Self {
                name,
                calls,
                responder: Arc::new(responder),
                delay: Arc::new(|_| Duration::ZERO),
                in_flight: Arc::new(AtomicUsize::new(0)),
                max_in_flight: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn with_delay(mut self, delay: impl Fn(&str) -> Duration + Send + Sync + 'static) -> Self {
            self.delay = Arc::new(delay);
            self
        }
    }

    #[async_trait::async_trait]
    impl ScrapeAdapter for RecordingAdapter {
        fn name(&self) -> &'static str {
            self.name
        }

        async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
            self.calls.lock().expect("calls").push(url.to_string());
            let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            let mut recorded = self.max_in_flight.load(Ordering::SeqCst);
            while current > recorded {
                recorded = match self.max_in_flight.compare_exchange(
                    recorded,
                    current,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => break,
                    Err(actual) => actual,
                };
            }
            let delay = (self.delay)(url);
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            let result = (self.responder)(url);
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            result
        }
    }

    struct RecordingProbe {
        result: bool,
        calls: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl PdfUrlProbe for RecordingProbe {
        async fn is_pdf_url(&self, url: &str) -> bool {
            self.calls
                .lock()
                .expect("probe calls")
                .push(url.to_string());
            self.result
        }
    }

    fn echo_responder(url: &str) -> Result<ScrapedContent, ScrapeError> {
        Ok(ScrapedContent::new(
            format!(
                "Content for {url} with enough plain text to pass the one \
                 hundred character minimum length check easily"
            ),
            format!("Title for {url}"),
        ))
    }

    type Recorder = (ScraperKind, Arc<Mutex<Vec<String>>>);

    fn rig(configured: &str, probe: Arc<dyn PdfUrlProbe>) -> (Scraper, Vec<Recorder>) {
        let mut recorders = Vec::new();
        let mut scraper = Scraper::new(
            vec!["https://example.com/placeholder".to_string()],
            "Agent/1.0",
            configured,
        )
        .with_pdf_probe(probe);
        for kind in ALL_KINDS {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let adapter = RecordingAdapter::new(kind.class_name(), calls.clone(), echo_responder);
            recorders.push((kind, calls));
            scraper = scraper.with_adapter(kind, Arc::new(adapter));
        }
        (scraper, recorders)
    }

    fn calls_for(
        recorders: &[(ScraperKind, Arc<Mutex<Vec<String>>>)],
        kind: ScraperKind,
    ) -> Vec<String> {
        recorders
            .iter()
            .find(|(recorded, _)| *recorded == kind)
            .expect("recorder present")
            .1
            .lock()
            .expect("calls")
            .clone()
    }

    fn fixed_probe(is_pdf: bool) -> Arc<RecordingProbe> {
        Arc::new(RecordingProbe {
            result: is_pdf,
            calls: Arc::new(Mutex::new(Vec::new())),
        })
    }

    #[tokio::test]
    async fn routes_every_configured_provider() {
        for kind in ALL_KINDS {
            let url = "https://example.com/page";
            let (scraper, recorders) = rig(kind.key(), fixed_probe(false));
            let page = scraper.extract_data_from_url(url).await;
            assert_eq!(
                calls_for(&recorders, kind),
                vec![url.to_string()],
                "{kind:?}"
            );
            for other in ALL_KINDS {
                if other != kind {
                    assert!(
                        calls_for(&recorders, other).is_empty(),
                        "{} must not be called for configured {kind:?}",
                        other.key()
                    );
                }
            }
            assert_eq!(page.url, url);
            assert_eq!(page.title, format!("Title for {url}"));
            assert!(
                page.raw_content
                    .expect("long echo content")
                    .contains("Content for"),
                "{kind:?}"
            );
        }
    }

    #[tokio::test]
    async fn pdf_suffix_head_probe_and_youtube_precedence() {
        // ".pdf" suffix beats the configured kind and skips the probe.
        let probe = fixed_probe(false);
        let probe_calls = probe.calls.clone();
        let (scraper, recorders) = rig("bs", probe);
        let page = scraper
            .extract_data_from_url("https://example.com/doc.pdf")
            .await;
        assert_eq!(
            calls_for(&recorders, ScraperKind::Pdf),
            vec!["https://example.com/doc.pdf".to_string()]
        );
        assert!(calls_for(&recorders, ScraperKind::Bs).is_empty());
        assert!(probe_calls.lock().expect("probe calls").is_empty());
        assert!(page.raw_content.is_some());

        // A HEAD "application/pdf" verdict beats YouTube.
        let (scraper, recorders) = rig("bs", fixed_probe(true));
        let youtube = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
        scraper.extract_data_from_url(youtube).await;
        assert_eq!(
            calls_for(&recorders, ScraperKind::Pdf),
            vec![youtube.to_string()]
        );
        assert!(calls_for(&recorders, ScraperKind::Youtube).is_empty());

        // YouTube beats the configured kind when the probe says no.
        let (scraper, recorders) = rig("bs", fixed_probe(false));
        for url in [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ",
        ] {
            let page = scraper.extract_data_from_url(url).await;
            assert!(page.raw_content.is_some(), "{url}");
        }
        assert_eq!(calls_for(&recorders, ScraperKind::Youtube).len(), 2);
        assert!(calls_for(&recorders, ScraperKind::Bs).is_empty());
    }

    #[tokio::test]
    async fn invalid_configured_key_matches_python() {
        let (scraper, recorders) = rig("invalid_scraper", fixed_probe(false));
        let err = scraper
            .get_scraper_kind("https://example.com/page")
            .await
            .expect_err("unknown key on fallback branch");
        assert_eq!(err, ScrapeError::ScraperNotFound);
        assert_eq!(err.to_string(), "Scraper not found.");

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

        // PDF and YouTube links still route with an invalid key.
        let pdf_page = scraper
            .extract_data_from_url("https://example.com/doc.pdf")
            .await;
        assert!(pdf_page.raw_content.is_some());
        let youtube_page = scraper
            .extract_data_from_url("https://youtu.be/dQw4w9WgXcQ")
            .await;
        assert!(youtube_page.raw_content.is_some());
        assert_eq!(calls_for(&recorders, ScraperKind::Pdf).len(), 1);
        assert_eq!(calls_for(&recorders, ScraperKind::Youtube).len(), 1);
    }

    #[tokio::test]
    async fn arxiv_abs_rewritten_before_dispatch() {
        let (scraper, recorders) = rig("bs", fixed_probe(false));
        let page = scraper
            .extract_data_from_url("https://arxiv.org/abs/1234.5678")
            .await;
        let rewritten = "https://arxiv.org/html/1234.5678";
        assert_eq!(
            calls_for(&recorders, ScraperKind::Bs),
            vec![rewritten.to_string()]
        );
        assert_eq!(page.url, rewritten);
        assert_eq!(page.title, format!("Title for {rewritten}"));
        assert!(page.raw_content.is_some());
    }

    #[tokio::test]
    async fn too_short_keeps_title_for_single_and_is_omitted_from_run() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let adapter = RecordingAdapter::new("BeautifulSoupScraper", calls, |_url| {
            Ok(ScrapedContent::new("Short", "My Title"))
        });
        let scraper = Scraper::new(
            vec![
                "https://example.com/a".to_string(),
                "https://example.com/b".to_string(),
            ],
            "Agent/1.0",
            "bs",
        )
        .with_adapter(ScraperKind::Bs, Arc::new(adapter))
        .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)));

        let page = scraper.extract_data_from_url("https://example.com/a").await;
        assert_eq!(page.raw_content, None);
        assert_eq!(page.title, "My Title");
        assert_eq!(page.url, "https://example.com/a");
        assert!(scraper.run().await.is_empty());
    }

    #[tokio::test]
    async fn run_omits_failed_empty_and_short_in_input_order() {
        fn mixed(url: &str) -> Result<ScrapedContent, ScrapeError> {
            if url.ends_with("/bad") {
                Err(ScrapeError::MissingApiKey("test key missing".to_string()))
            } else if url.ends_with("/empty") {
                Ok(ScrapedContent::empty())
            } else if url.ends_with("/short") {
                Ok(ScrapedContent::new("Short", "Short Title"))
            } else {
                echo_responder(url)
            }
        }
        let urls = vec![
            "https://example.com/good1".to_string(),
            "https://example.com/bad".to_string(),
            "https://example.com/empty".to_string(),
            "https://example.com/short".to_string(),
            "https://example.com/good2".to_string(),
        ];
        let calls = Arc::new(Mutex::new(Vec::new()));
        let adapter = RecordingAdapter::new("BeautifulSoupScraper", calls, mixed);
        let scraper = Scraper::new(urls.clone(), "Agent/1.0", "bs")
            .with_adapter(ScraperKind::Bs, Arc::new(adapter))
            .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)));

        // The exception page for a failing adapter (Python parity).
        let failed = scraper
            .extract_data_from_url("https://example.com/bad")
            .await;
        assert_eq!(
            failed,
            RawPageData {
                url: "https://example.com/bad".to_string(),
                raw_content: None,
                title: String::new(),
            }
        );

        let pages = scraper.run().await;
        let kept: Vec<&str> = pages.iter().map(|page| page.url.as_str()).collect();
        assert_eq!(
            kept,
            vec!["https://example.com/good1", "https://example.com/good2"]
        );
        assert!(pages.iter().all(|page| page.raw_content.is_some()));
    }

    #[tokio::test]
    async fn run_preserves_order_with_bounded_concurrency() {
        let urls: Vec<String> = (0..6)
            .map(|index| format!("https://example.com/p{index}"))
            .collect();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let adapter = RecordingAdapter::new("BeautifulSoupScraper", calls, echo_responder)
            .with_delay(|url| {
                let index: u64 = url
                    .rsplit('/')
                    .next()
                    .and_then(|tail| tail.strip_prefix('p'))
                    .and_then(|digits| digits.parse().ok())
                    .unwrap_or(0);
                Duration::from_millis((6 - index) * 30)
            });
        let max_in_flight = adapter.max_in_flight.clone();
        let scraper = Scraper::new(urls.clone(), "Agent/1.0", "bs")
            .with_adapter(ScraperKind::Bs, Arc::new(adapter))
            .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)))
            .with_max_workers(2);

        let pages = scraper.run().await;
        let kept: Vec<&String> = pages.iter().map(|page| &page.url).collect();
        assert_eq!(kept, urls.iter().collect::<Vec<_>>());
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn empty_urls_run_without_adapter_calls() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let adapter = RecordingAdapter::new("BeautifulSoupScraper", calls.clone(), echo_responder);
        let scraper = Scraper::new(vec![], "Agent/1.0", "bs")
            .with_adapter(ScraperKind::Bs, Arc::new(adapter))
            .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(true)));
        assert!(scraper.run().await.is_empty());
        assert!(calls.lock().expect("calls").is_empty());
    }

    #[test]
    fn defaults_match_python_constructor_and_wire_every_leaf() {
        let urls = vec![
            "https://example.com".to_string(),
            "https://example.com/doc.pdf".to_string(),
        ];
        let scraper = Scraper::new(urls.clone(), "Agent/1.0", "bs");
        assert_eq!(scraper.urls(), urls.as_slice());
        assert_eq!(scraper.scraper(), "bs");
        assert_eq!(scraper.user_agent(), "Agent/1.0");
        assert_eq!(scraper.max_workers(), DEFAULT_MAX_WORKERS);
        assert_eq!(DEFAULT_MAX_WORKERS, 20);
        for kind in ALL_KINDS {
            assert_eq!(
                scraper.adapters.for_kind(kind).name(),
                kind.class_name(),
                "{}",
                kind.key()
            );
        }
    }

    #[tokio::test]
    async fn default_bs_wiring_against_loopback_stub() {
        let body = "<html><head><title>Stub Title</title></head><body>\
            <article><p>Readable body text for the loopback stub page that \
            is long enough to pass the one hundred character check.</p>\
            </article></body></html>";
        // Two requests: the HEAD pdf probe, then the bs GET.
        let server = StubServer::start(2, move |_| {
            (
                200,
                vec![("Content-Type".into(), "text/html".into())],
                body.to_string(),
            )
        });
        let url = server.url("/page");
        let scraper = Scraper::new(vec![url.clone()], "Agent/1.0", "bs");
        let pages = scraper.run().await;
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[0].url, url);
        assert_eq!(pages[0].title, "Stub Title");
        assert!(
            pages[0]
                .raw_content
                .as_deref()
                .expect("raw content")
                .contains("Readable body text"),
            "{}",
            pages[0].raw_content.as_deref().unwrap_or_default()
        );
        assert_eq!(server.hit_count(), 2);
    }

    #[tokio::test]
    async fn default_pdf_wiring_against_loopback_stub() {
        let text = "Alpha page one text ".repeat(12);
        let bytes = crate::scrape::pdf::tests::build_pdf(&[text.as_str()]);
        let server = StubServer::start_bytes(1, move |_| (200, vec![], bytes.clone()));
        let url = server.url("/doc.pdf");
        let scraper = Scraper::new(vec![url.clone()], "Agent/1.0", "bs");
        let pages = scraper.run().await;
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[0].url, url);
        assert_eq!(pages[0].title, "");
        assert!(
            pages[0]
                .raw_content
                .as_deref()
                .expect("raw content")
                .contains("Alpha page one text"),
            "{}",
            pages[0].raw_content.as_deref().unwrap_or_default()
        );
        assert_eq!(server.hit_count(), 1);
    }
}
