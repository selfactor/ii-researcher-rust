//! Scrape-client orchestration (R54).
//!
//! Port of `ScrapeClient` in
//! `ii_researcher/tool_clients/scrape_client.py` (`scrape` and
//! `_scrape_urls`, plus the constructor's compressor assembly via
//! [`crate::compress::build_context_compressor`]).
//!
//! Behavior mirrors Python exactly:
//!
//! * [`ScrapeClient::scrape`] first rewrites GitHub blob URLs to
//!   their raw form ([`super::route::handle_github_link`]), fetches
//!   the single URL through [`super::Scraper`], compresses the raw
//!   content with the run query and the page title, and returns the
//!   page with both `raw_content` and compressed `content`.
//! * The compressor title is `scraped_data.get("title", query)` in
//!   Python: a *missing* title falls back to the query. Rust
//!   [`super::RawPageData`] always carries a title, so an empty
//!   title plays the missing role and falls back to the query here
//!   (the one representable form of the Python mock case).
//! * Every failure inside the Python `try` — no page survived
//!   extraction (the `[0]` index error on the filtered run), or a
//!   compressor error — returns the user-facing fallback page
//!   instead of raising: empty `raw_content`, empty title, and
//!   `content` naming the (GitHub-rewritten) URL. [`ScrapeClient::scrape`]
//!   therefore never fails; it returns [`CompressedPageData`]
//!   directly. Python's colored stdout error prints have no Rust
//!   equivalent (they would corrupt MCP stdio).
//! * [`ScrapeClient::scrape_urls`] mirrors `_scrape_urls`: build a
//!   [`super::Scraper`] for the URLs with the configured user agent
//!   (default [`super::DEFAULT_USER_AGENT`] when none is supplied,
//!   Python's `cfg`-less fallback) and provider key, run it, and
//!   return the surviving pages in input order.
//!
//! The scraper construction sits behind an injectable factory seam
//! (Python tests patch the `Scraper` class); the default factory
//! builds the real [`super::Scraper`].

use std::sync::Arc;

use crate::compress::{
    build_context_compressor, build_context_compressor_from_settings, CompressError,
    ContextCompressor,
};
use crate::config::{LlmConfig, RuntimeConfig};
use crate::model::transport::ModelTransport;

use super::{CompressedPageData, RawPageData, Scraper, DEFAULT_USER_AGENT};

/// Builds the [`Scraper`] for one [`ScrapeClient::scrape_urls`]
/// call from the URL list, user agent, and provider key — the seam
/// Python tests patch by replacing the `Scraper` class.
pub type ScraperFactory = Arc<dyn Fn(Vec<String>, String, String) -> Scraper + Send + Sync>;

/// The user-facing fallback text for an unavailable page, exactly
/// as Python formats it in `scrape`'s `except` branch.
pub fn unavailable_content(url: &str) -> String {
    format!(
        "Unable to access the content at {url}. Please consider exploring \
         alternative sources to find the information you need."
    )
}

/// The fallback page returned when fetching or compressing fails:
/// empty raw content and title, with [`unavailable_content`] for
/// `url` (already GitHub-rewritten by the caller, as in Python).
pub fn unavailable_page(url: &str) -> CompressedPageData {
    CompressedPageData {
        url: url.to_string(),
        raw_content: String::new(),
        title: String::new(),
        content: unavailable_content(url),
    }
}

/// Rewrite a GitHub blob URL to its raw-content URL; any other URL
/// is unchanged. Python `ScrapeClient._handle_github_link`.
pub fn handle_github_link(url: &str) -> String {
    super::route::handle_github_link(url)
}

/// Orchestrates one page fetch plus compression for a run query.
/// Mirrors `ScrapeClient(query, cfg, context_compressor)`: the
/// compressor is an owned [`ContextCompressor`] (build one with
/// [`context_compressor_from_runtime`] or inject any pipeline),
/// the user agent defaults to [`DEFAULT_USER_AGENT`], and the
/// scraper provider key defaults to the runtime default
/// (`"firecrawl"`).
#[derive(Clone)]
pub struct ScrapeClient {
    query: String,
    compressor: Arc<ContextCompressor>,
    user_agent: String,
    scraper_provider: String,
    scraper_factory: ScraperFactory,
}

impl ScrapeClient {
    /// A client for `query` compressing through `compressor`, with
    /// the default user agent, the default (`"firecrawl"`) provider
    /// key, and the real [`Scraper`] factory.
    pub fn new(query: impl Into<String>, compressor: Arc<ContextCompressor>) -> Self {
        ScrapeClient {
            query: query.into(),
            compressor,
            user_agent: DEFAULT_USER_AGENT.to_string(),
            scraper_provider: RuntimeConfig::default().scraper_provider,
            scraper_factory: Arc::new(|urls, user_agent, provider| {
                Scraper::new(urls, user_agent, provider)
            }),
        }
    }

    /// Assemble the compressor from runtime settings the way the
    /// Python constructor does (embedding and/or LLM compressor;
    /// [`CompressError::NoCompressorsAvailable`] when neither is
    /// configured), with the provider key from `runtime`.
    pub fn from_runtime(
        query: impl Into<String>,
        runtime: &RuntimeConfig,
        transport: Arc<ModelTransport>,
        fast_llm: Option<String>,
    ) -> Result<Self, CompressError> {
        let compressor = build_context_compressor(runtime, transport, fast_llm)?;
        Ok(ScrapeClient::new(query, Arc::new(compressor))
            .with_scraper_provider(runtime.scraper_provider.clone()))
    }

    /// [`ScrapeClient::from_runtime`] with the model transport built
    /// from `llm` settings.
    pub fn from_settings(
        query: impl Into<String>,
        runtime: &RuntimeConfig,
        llm: &LlmConfig,
        fast_llm: Option<String>,
    ) -> Result<Self, CompressError> {
        let compressor = build_context_compressor_from_settings(runtime, llm, fast_llm)?;
        Ok(ScrapeClient::new(query, Arc::new(compressor))
            .with_scraper_provider(runtime.scraper_provider.clone()))
    }

    /// A ready-to-use client with an empty query and the compressor
    /// assembled from the process environment (falling back to pure
    /// defaults, then to an empty pipeline, when assembly fails).
    /// This is the template [`crate::tools::page_visit::PageVisitTool`]
    /// clones per URL with [`ScrapeClient::with_query`], mirroring
    /// Python's per-URL `ScrapeClient(query=question)` construction.
    pub fn default_template() -> Self {
        let runtime = RuntimeConfig::from_env().unwrap_or_default();
        let llm = LlmConfig::from_env().unwrap_or_default();
        let fast_llm = std::env::var("FAST_LLM").ok().filter(|v| !v.is_empty());
        let compressor =
            build_context_compressor_from_settings(&runtime, &llm, fast_llm).unwrap_or_default();
        ScrapeClient::new("", Arc::new(compressor)).with_scraper_provider(runtime.scraper_provider)
    }

    /// Copy with a different run query (per-URL construction in the
    /// page-visit tool); compressor, user agent, provider, and
    /// factory are shared unchanged.
    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.query = query.into();
        self
    }

    /// Copy with an explicit session `User-Agent` (Python's
    /// `cfg.user_agent`); the default construction uses
    /// [`DEFAULT_USER_AGENT`].
    pub fn with_user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = user_agent.into();
        self
    }

    /// Copy with a different configured scraper provider key.
    pub fn with_scraper_provider(mut self, provider: impl Into<String>) -> Self {
        self.scraper_provider = provider.into();
        self
    }

    /// Copy with an injected scraper factory (test seam replacing
    /// Python's patched `Scraper` class).
    pub fn with_scraper_factory(mut self, factory: ScraperFactory) -> Self {
        self.scraper_factory = factory;
        self
    }

    /// The run query this client compresses for.
    pub fn query(&self) -> &str {
        &self.query
    }

    /// The compression pipeline this client runs.
    pub fn compressor(&self) -> &Arc<ContextCompressor> {
        &self.compressor
    }

    /// The session `User-Agent` passed to each [`Scraper`].
    pub fn user_agent(&self) -> &str {
        &self.user_agent
    }

    /// The configured scraper provider key passed to each
    /// [`Scraper`].
    pub fn scraper_provider(&self) -> &str {
        &self.scraper_provider
    }

    /// Scrape `urls` through a freshly built [`Scraper`] and return
    /// the surviving pages in input order, mirroring `_scrape_urls`.
    /// Python catches every construction/run exception and returns
    /// the empty list; [`Scraper::run`] already converts per-page
    /// failures into omitted pages, so this returns whatever
    /// survived (possibly nothing).
    pub async fn scrape_urls(&self, urls: Vec<String>) -> Vec<RawPageData> {
        let scraper =
            (self.scraper_factory)(urls, self.user_agent.clone(), self.scraper_provider.clone());
        scraper.run().await
    }

    /// Fetch and compress one page, mirroring `ScrapeClient.scrape`:
    /// GitHub-rewrite `url`, scrape it, compress its raw content
    /// with this client's query and the page title (falling back to
    /// the query when the title is empty), and return the page with
    /// both raw and compressed content. Any failure returns
    /// [`unavailable_page`] for the rewritten URL.
    pub async fn scrape(&self, url: &str) -> CompressedPageData {
        let url = handle_github_link(url);
        match self.scrape_inner(&url).await {
            Ok(page) => page,
            Err(()) => unavailable_page(&url),
        }
    }

    async fn scrape_inner(&self, url: &str) -> Result<CompressedPageData, ()> {
        let mut pages = self.scrape_urls(vec![url.to_string()]).await;
        if pages.is_empty() {
            // Python's `[0]` on the filtered run raises here.
            return Err(());
        }
        let page = pages.remove(0);
        let raw_content = page.raw_content.clone().ok_or(())?;
        let title = if page.title.is_empty() {
            // `scraped_data.get("title", self.query)`: a missing
            // title (empty here) falls back to the query.
            self.query.clone()
        } else {
            page.title.clone()
        };
        let content = self
            .compressor
            .acompress(&raw_content, &title, &self.query)
            .await
            .map_err(|_| ())?;
        Ok(CompressedPageData {
            url: page.url,
            raw_content,
            title: page.title,
            content,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Mutex;

    use super::*;
    use crate::compress::{Compressor, FnCompressor};
    use crate::error::ServiceError;
    use crate::model::transport::TransportConfig;
    use crate::scrape::route::ScraperKind;
    use crate::scrape::{FixedPdfUrlProbe, ScrapeAdapter, ScrapeError, ScrapedContent};

    const GITHUB_BLOB: &str = "https://github.com/user/repo/blob/master/file.py";
    const GITHUB_RAW: &str = "https://raw.githubusercontent.com/user/repo/master/file.py";

    struct EchoAdapter {
        title: String,
        calls: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl ScrapeAdapter for EchoAdapter {
        fn name(&self) -> &'static str {
            "BeautifulSoupScraper"
        }

        async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
            self.calls.lock().expect("calls").push(url.to_string());
            Ok(ScrapedContent::new(
                format!(
                    "Content for {url} with enough plain text to pass the one \
                     hundred character minimum length check easily and more words"
                ),
                self.title.clone(),
            ))
        }
    }

    struct EmptyAdapter;

    #[async_trait::async_trait]
    impl ScrapeAdapter for EmptyAdapter {
        fn name(&self) -> &'static str {
            "BeautifulSoupScraper"
        }

        async fn scrape(&self, _url: &str) -> Result<ScrapedContent, ScrapeError> {
            Ok(ScrapedContent::empty())
        }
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

    /// Compressor recording every `(title, query)` pair and keeping
    /// every chunk, so compressed content carries the raw words.
    type SeenPairs = Arc<Mutex<Vec<(String, String)>>>;

    fn recording_compressor() -> (Arc<ContextCompressor>, SeenPairs) {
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

    /// Client whose factory builds a `bs` scraper over `adapter`
    /// and records the URL lists the factory was asked to scrape.
    fn client_with_adapter(
        query: &str,
        compressor: Arc<ContextCompressor>,
        adapter: Arc<dyn ScrapeAdapter>,
    ) -> (ScrapeClient, Arc<Mutex<Vec<String>>>) {
        let factory_urls = Arc::new(Mutex::new(Vec::new()));
        let recorded = factory_urls.clone();
        let factory: ScraperFactory = Arc::new(move |urls, user_agent, provider| {
            recorded
                .lock()
                .expect("factory urls")
                .extend(urls.iter().cloned());
            Scraper::new(urls, user_agent, provider)
                .with_adapter(ScraperKind::Bs, adapter.clone())
                .with_pdf_probe(Arc::new(FixedPdfUrlProbe::new(false)))
        });
        // Provider "bs" routes ordinary pages to the injected
        // adapter (the client default is "firecrawl").
        let client = ScrapeClient::new(query, compressor)
            .with_scraper_provider("bs")
            .with_scraper_factory(factory);
        (client, factory_urls)
    }

    fn echo_adapter(title: &str) -> (Arc<EchoAdapter>, Arc<Mutex<Vec<String>>>) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let adapter = Arc::new(EchoAdapter {
            title: title.to_string(),
            calls: calls.clone(),
        });
        (adapter, calls)
    }

    #[test]
    fn github_link_rewrite_matches_python() {
        assert_eq!(handle_github_link(GITHUB_BLOB), GITHUB_RAW);
        assert_eq!(
            handle_github_link("https://example.com/page"),
            "https://example.com/page"
        );
        assert_eq!(
            handle_github_link("https://github.com/user/repo"),
            "https://github.com/user/repo"
        );
    }

    #[tokio::test]
    async fn scrape_success_rewrites_fetches_and_compresses_with_title_and_query() {
        let (compressor, seen) = recording_compressor();
        let (adapter, adapter_calls) = echo_adapter("Test Title");
        let adapter: Arc<dyn ScrapeAdapter> = adapter;
        let (client, factory_urls) = client_with_adapter("test query", compressor, adapter);

        let result = client.scrape(GITHUB_BLOB).await;

        // The GitHub rewrite happens before fetching.
        assert_eq!(
            factory_urls.lock().expect("factory urls").clone(),
            vec![GITHUB_RAW.to_string()]
        );
        assert_eq!(
            adapter_calls.lock().expect("calls").clone(),
            vec![GITHUB_RAW.to_string()]
        );
        assert_eq!(result.url, GITHUB_RAW);
        assert_eq!(result.title, "Test Title");
        assert!(
            result.raw_content.contains("Content for"),
            "raw: {}",
            result.raw_content
        );
        assert!(
            result.content.contains("Content for"),
            "compressed: {}",
            result.content
        );
        assert_eq!(
            seen.lock().expect("seen").clone(),
            vec![("Test Title".to_string(), "test query".to_string())]
        );
    }

    #[tokio::test]
    async fn scrape_missing_title_falls_back_to_query_for_compression() {
        let (compressor, seen) = recording_compressor();
        let (adapter, _) = echo_adapter("");
        let adapter: Arc<dyn ScrapeAdapter> = adapter;
        let (client, _) = client_with_adapter("test query", compressor, adapter);

        let result = client.scrape("https://example.com").await;

        assert_eq!(result.title, "");
        assert_eq!(
            seen.lock().expect("seen").clone(),
            vec![("test query".to_string(), "test query".to_string())]
        );
        assert!(result.content.contains("Content for"), "{}", result.content);
    }

    #[tokio::test]
    async fn scrape_unavailable_when_extraction_omits_the_page() {
        let (compressor, seen) = recording_compressor();
        let adapter: Arc<dyn ScrapeAdapter> = Arc::new(EmptyAdapter);
        let (client, _) = client_with_adapter("test query", compressor, adapter);

        let result = client.scrape(GITHUB_BLOB).await;

        assert_eq!(
            result,
            CompressedPageData {
                url: GITHUB_RAW.to_string(),
                raw_content: String::new(),
                title: String::new(),
                content: unavailable_content(GITHUB_RAW),
            }
        );
        assert_eq!(
            result.content,
            format!(
                "Unable to access the content at {GITHUB_RAW}. Please consider \
                 exploring alternative sources to find the information you need."
            )
        );
        assert!(seen.lock().expect("seen").is_empty());
    }

    #[tokio::test]
    async fn scrape_unavailable_when_compression_fails() {
        let (adapter, _) = echo_adapter("Test Title");
        let adapter: Arc<dyn ScrapeAdapter> = adapter;
        let (client, _) = client_with_adapter("test query", failing_pipeline(), adapter);

        let result = client.scrape("https://example.com").await;

        assert_eq!(result.url, "https://example.com");
        assert_eq!(result.raw_content, "");
        assert_eq!(result.title, "");
        assert_eq!(result.content, unavailable_content("https://example.com"));
    }

    #[tokio::test]
    async fn scrape_urls_returns_survivors_and_empty_on_failure() {
        let (compressor, _) = recording_compressor();
        let (adapter, _) = echo_adapter("T");
        let adapter_dyn: Arc<dyn ScrapeAdapter> = adapter;
        let (client, _) = client_with_adapter("q", compressor.clone(), adapter_dyn);

        let pages = client
            .scrape_urls(vec![
                "https://example.com/a".to_string(),
                "https://example.com/b".to_string(),
            ])
            .await;
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].url, "https://example.com/a");
        assert_eq!(pages[1].url, "https://example.com/b");
        assert!(pages.iter().all(|page| page.raw_content.is_some()));

        let empty: Arc<dyn ScrapeAdapter> = Arc::new(EmptyAdapter);
        let (failing, _) = client_with_adapter("q", compressor, empty);
        assert!(failing
            .scrape_urls(vec!["https://example.com".to_string()])
            .await
            .is_empty());
    }

    #[test]
    fn defaults_match_python_constructor_fallbacks() {
        let client = ScrapeClient::new("q", Arc::new(ContextCompressor::default()));
        assert_eq!(client.query(), "q");
        assert_eq!(client.user_agent(), DEFAULT_USER_AGENT);
        assert_eq!(client.scraper_provider(), "firecrawl");
        assert_eq!(client.clone().with_query("other").query(), "other");
        // The no-`cfg` Python user agent is the same literal.
        assert_eq!(
            DEFAULT_USER_AGENT,
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        );
        assert_eq!(
            unavailable_content("https://example.com"),
            "Unable to access the content at https://example.com. Please \
             consider exploring alternative sources to find the information \
             you need."
        );
    }

    #[test]
    fn from_runtime_without_compressors_is_typed_error() {
        let runtime = RuntimeConfig {
            compress_embedding_model: "  ".to_string(),
            use_llm_compressor: false,
            ..RuntimeConfig::default()
        };
        let transport = Arc::new(
            ModelTransport::new(TransportConfig::new("http://localhost:4000", "empty"))
                .expect("transport"),
        );
        let err = ScrapeClient::from_runtime("q", &runtime, transport, None)
            .err()
            .expect("no compressors");
        assert_eq!(err, CompressError::NoCompressorsAvailable);
        assert_eq!(
            err.to_string(),
            "No compressors available. Please check your configuration."
        );
    }

    #[test]
    fn default_template_builds_without_network() {
        let client = ScrapeClient::default_template();
        assert_eq!(client.query(), "");
        assert_eq!(
            client.scraper_provider(),
            RuntimeConfig::default().scraper_provider
        );
    }
}
