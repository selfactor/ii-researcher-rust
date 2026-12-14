//! Browser adapter lifecycle and rendered-page extraction
//! (R41, R42).
//!
//! Port of `BrowserScraper` in
//! `ii_researcher/tool_clients/scraper/browser/browser.py`
//! (`scrape`, `setup_driver`, `scrape_text_with_selenium`, and the
//! scroll helpers), with PDF pages forwarded to the R38 extractor
//! in [`super::pdf`].
//!
//! Lifecycle (R41): every scrape opens an isolated driver session
//! through the injected [`BrowserDriverFactory`], configured
//! explicitly by [`BrowserConfig`] (browser kind, headless mode,
//! user agent, timeouts). The session is released exactly once —
//! on success, navigation failure, timeout, and cancellation
//! (future drop) alike — because the driver is owned by a guard
//! whose `Drop` quits it and whose explicit `quit().await` runs on
//! every non-cancelled exit. The default factory speaks the W3C
//! WebDriver HTTP protocol to a local driver service
//! (chromedriver/geckodriver/SafariDriver or a Selenium grid
//! endpoint), mirroring `setup_driver`'s per-browser options.
//!
//! Extraction (R42) mirrors `scrape_text_with_selenium`: navigate
//! (a load timeout runs `window.stop()` and scraping continues),
//! wait for a visible `body` and `document.readyState ==
//! "complete"` (either wait timing out runs `window.stop()` and
//! the partially loaded DOM is still extracted), scroll to the
//! bottom until the page height stops growing — bounded by
//! `max_scrolls`, where Python loops unbounded — then either
//! forward `.pdf` URLs to [`super::pdf`] or extract text/title
//! from the final DOM via [`super::html::extract_html`], the same
//! `clean_soup` → `get_text_from_soup` + `extract_title` sequence
//! Python runs over `document.documentElement.outerHTML`.
//!
//! Python's `scrape()` converts every failure to `("", "")` and
//! returns a fixed sentence for an empty URL before any driver
//! work; both behaviors are preserved at the [`ScrapeAdapter`]
//! seam (typed [`BrowserError`]s are available from
//! `scrape_strict`). The Google-cookie visit, pickle cookie file,
//! `browser_cookie3` import, and the `overlay.js` header injection
//! are omitted — see `rust/docs/source-map.md` (R43).

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{json, Value};

use super::html::extract_html;
use super::pdf::PdfScraper;
use super::{ScrapeAdapter, ScrapeError, ScrapedContent, DEFAULT_USER_AGENT};

/// `driver.set_page_load_timeout(20)`.
pub const DEFAULT_PAGE_LOAD_TIMEOUT: Duration = Duration::from_secs(20);
/// `WebDriverWait(driver, 20)` for both readiness waits.
pub const DEFAULT_WAIT_TIMEOUT: Duration = Duration::from_secs(20);
/// `time.sleep(2)` between scroll steps.
pub const DEFAULT_SCROLL_DELAY: Duration = Duration::from_secs(2);
/// Upper bound on scroll steps. Python's `_scroll_to_bottom`
/// loops until the height stabilizes with no cap; the port keeps
/// the loop but stops after this many steps.
pub const DEFAULT_MAX_SCROLLS: usize = 50;
/// Poll interval for the readiness waits (client-side polling in
/// the HTTP driver; Selenium's explicit waits poll likewise).
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(100);
/// Default WebDriver service endpoint (chromedriver/geckodriver
/// default ports differ; 4444 is the conventional grid port).
pub const DEFAULT_WEBDRIVER_ENDPOINT: &str = "http://127.0.0.1:4444";
/// Sentence Python's `scrape()` returns for an empty URL.
pub const UNSPECIFIED_URL_MESSAGE: &str =
    "A URL was not specified, cancelling request to browse website.";

const SCRIPT_STOP: &str = "window.stop();";
const SCRIPT_READY_STATE: &str = "return document.readyState";
/// Body-visibility probe mirroring Selenium's
/// `EC.visibility_of_element_located((By.TAG_NAME, "body"))`: the
/// body must exist, its computed `display` must not be `none` and
/// its computed `visibility` must not be `hidden`, and its box
/// must be non-zero. A bare `document.body != null` check would
/// accept a `display:none` body, which Selenium does not count
/// as visible.
const SCRIPT_BODY_VISIBLE: &str = concat!(
    "return (function(){var b=document.body;if(!b)return false;",
    "var s=window.getComputedStyle(b);",
    "if(s.display==='none'||s.visibility==='hidden')return false;",
    "var r=b.getBoundingClientRect();return r.width>0&&r.height>0;})()"
);
const SCRIPT_SCROLL_HEIGHT: &str = "return document.body.scrollHeight";
const SCRIPT_SCROLL_TO_BOTTOM: &str = "window.scrollTo(0, document.body.scrollHeight);";
const SCRIPT_OUTER_HTML: &str = "return document.documentElement.outerHTML;";

/// Browser engines `setup_driver` can construct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BrowserKind {
    /// `webdriver.Chrome` (the Python default).
    #[default]
    Chrome,
    /// `webdriver.Firefox`.
    Firefox,
    /// `webdriver.Safari`.
    Safari,
}

impl BrowserKind {
    /// Lowercase key used in Python's `options_available` mapping.
    pub fn key(&self) -> &'static str {
        match self {
            BrowserKind::Chrome => "chrome",
            BrowserKind::Firefox => "firefox",
            BrowserKind::Safari => "safari",
        }
    }

    /// Look up a browser by its Python key.
    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "chrome" => Some(BrowserKind::Chrome),
            "firefox" => Some(BrowserKind::Firefox),
            "safari" => Some(BrowserKind::Safari),
            _ => None,
        }
    }
}

/// Explicit driver configuration. Defaults mirror the Python
/// constructor and `setup_driver`: Chrome, headed,
/// `set_page_load_timeout(20)`, 20s readiness waits, 2s scroll
/// pauses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrowserConfig {
    /// Browser engine to drive.
    pub browser: BrowserKind,
    /// `--headless` argument when true (Python default: false).
    pub headless: bool,
    /// `user-agent=` argument for every browser.
    pub user_agent: String,
    /// Page-load timeout handed to the driver session.
    pub page_load_timeout: Duration,
    /// Timeout for each readiness wait (body visible, then
    /// `readyState == "complete"`).
    pub wait_timeout: Duration,
    /// Pause after each scroll step while content lazy-loads.
    pub scroll_delay: Duration,
    /// Maximum scroll steps before extraction proceeds anyway.
    pub max_scrolls: usize,
    /// Readiness poll interval.
    pub poll_interval: Duration,
}

impl Default for BrowserConfig {
    fn default() -> Self {
        Self {
            browser: BrowserKind::Chrome,
            headless: false,
            user_agent: DEFAULT_USER_AGENT.to_string(),
            page_load_timeout: DEFAULT_PAGE_LOAD_TIMEOUT,
            wait_timeout: DEFAULT_WAIT_TIMEOUT,
            scroll_delay: DEFAULT_SCROLL_DELAY,
            max_scrolls: DEFAULT_MAX_SCROLLS,
            poll_interval: DEFAULT_POLL_INTERVAL,
        }
    }
}

impl BrowserConfig {
    /// Config with an explicit browser and headless choice; every
    /// other knob takes its Python-baseline default.
    pub fn new(browser: BrowserKind, headless: bool) -> Self {
        Self {
            browser,
            headless,
            ..Self::default()
        }
    }

    /// Command-line arguments `setup_driver` builds, in order, for
    /// the given platform (`"linux"`/`"linux2"` select the Chrome
    /// Linux extras, as Python's `platform` checks do):
    /// `user-agent=…`, optional `--headless`,
    /// `--enable-javascript`, then for Chrome the Linux
    /// `--disable-dev-shm-usage` / `--remote-debugging-port=9222`
    /// (Linux only) and `--no-sandbox`.
    pub fn driver_arguments(&self, platform: &str) -> Vec<String> {
        let mut arguments = vec![format!("user-agent={}", self.user_agent)];
        if self.headless {
            arguments.push("--headless".to_string());
        }
        arguments.push("--enable-javascript".to_string());
        if self.browser == BrowserKind::Chrome {
            if platform == "linux" || platform == "linux2" {
                arguments.push("--disable-dev-shm-usage".to_string());
                arguments.push("--remote-debugging-port=9222".to_string());
            }
            arguments.push("--no-sandbox".to_string());
        }
        arguments
    }

    /// Experimental preferences `setup_driver` sets: Chrome gets
    /// `{"download_restrictions": 3}`; other engines get none.
    pub fn driver_preferences(&self) -> Value {
        match self.browser {
            BrowserKind::Chrome => json!({ "download_restrictions": 3 }),
            BrowserKind::Firefox | BrowserKind::Safari => json!({}),
        }
    }
}

fn current_platform() -> &'static str {
    if cfg!(target_os = "linux") {
        "linux"
    } else {
        "other"
    }
}

/// Typed driver failures. Python Selenium raises
/// `TimeoutException` (load and wait timeouts) and
/// `WebDriverException` (everything else); the variants keep those
/// two apart because the extraction flow reacts differently to
/// each. At the [`ScrapeAdapter`] boundary all of them map to the
/// empty pair, as Python's `scrape()` catch does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BrowserError {
    /// Session creation or configuration failed (`setup_driver`
    /// re-raises after printing).
    Session { message: String },
    /// Navigation exceeded the page-load timeout
    /// (`TimeoutException` from `driver.get`).
    NavigationTimeout { url: String },
    /// A driver command timed out (WebDriver `timeout` error).
    Timeout { operation: String },
    /// Generic driver/command failure (`WebDriverException`).
    Driver { message: String },
    /// Caller input failed validation (scroll percentage).
    InvalidInput { message: String },
    /// Forwarded PDF extraction failed.
    Pdf { message: String },
}

impl BrowserError {
    /// Whether this is the generic driver-failure category the
    /// extraction flow swallows around scrolling (Python catches
    /// `WebDriverException` there and continues).
    pub fn is_driver_error(&self) -> bool {
        matches!(self, BrowserError::Driver { .. })
    }
}

impl fmt::Display for BrowserError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BrowserError::Session { message } => {
                write!(f, "Failed to set up browser driver: {message}")
            }
            BrowserError::NavigationTimeout { url } => {
                write!(f, "Timed out waiting for page to load ~ get: {url}")
            }
            BrowserError::Timeout { operation } => {
                write!(f, "Timed out waiting for page to load: {operation}")
            }
            BrowserError::Driver { message } => write!(f, "WebDriver error: {message}"),
            BrowserError::InvalidInput { message } => write!(f, "{message}"),
            BrowserError::Pdf { message } => write!(f, "PDF extraction failed: {message}"),
        }
    }
}

impl std::error::Error for BrowserError {}

/// One isolated browser session. The default waits poll
/// `execute_script` until their condition holds or `timeout`
/// elapses, returning `Ok(false)` on timeout (Python raises
/// `TimeoutException`, which the caller turns into `window.stop()`
/// plus continued extraction from the partial DOM).
#[async_trait]
pub trait BrowserDriver: Send {
    /// Navigate (`driver.get(url)`). A page-load timeout is
    /// [`BrowserError::NavigationTimeout`].
    async fn navigate(&mut self, url: &str) -> Result<(), BrowserError>;

    /// Run a script in page context and return its value.
    async fn execute_script(&mut self, script: &str) -> Result<Value, BrowserError>;

    /// Set the page-load timeout (`driver.set_page_load_timeout`).
    /// Drivers without a server-side equivalent keep the default
    /// no-op; the HTTP driver posts it to the session's
    /// `/timeouts` endpoint right after creation, as
    /// `setup_driver` does.
    async fn set_page_load_timeout(&mut self, _millis: u64) -> Result<(), BrowserError> {
        Ok(())
    }

    /// Wait until a `body` element is visible
    /// (`EC.visibility_of_element_located((By.TAG_NAME, "body"))`;
    /// see [`SCRIPT_BODY_VISIBLE`] for the visibility check,
    /// which rejects `display:none`/`visibility:hidden`/zero-size
    /// bodies rather than merely present ones).
    async fn wait_for_body_visible(
        &mut self,
        timeout: Duration,
        poll_interval: Duration,
    ) -> Result<bool, BrowserError> {
        poll_script(
            self,
            SCRIPT_BODY_VISIBLE,
            |value| value.as_bool().unwrap_or(false),
            timeout,
            poll_interval,
        )
        .await
    }

    /// Wait until `document.readyState` is `"complete"`.
    async fn wait_for_ready_complete(
        &mut self,
        timeout: Duration,
        poll_interval: Duration,
    ) -> Result<bool, BrowserError> {
        poll_script(
            self,
            SCRIPT_READY_STATE,
            |value| value.as_str() == Some("complete"),
            timeout,
            poll_interval,
        )
        .await
    }

    /// Release the session (`driver.quit()`).
    async fn quit(&mut self);
}

/// Poll `script` until `accept` holds or the deadline passes.
async fn poll_script<D: BrowserDriver + ?Sized>(
    driver: &mut D,
    script: &str,
    accept: impl Fn(&Value) -> bool,
    timeout: Duration,
    poll_interval: Duration,
) -> Result<bool, BrowserError> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let value = driver.execute_script(script).await?;
        if accept(&value) {
            return Ok(true);
        }
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Ok(false);
        }
        tokio::time::sleep(poll_interval.min(remaining)).await;
    }
}

/// Opens isolated driver sessions. Each `create` call must yield a
/// fresh session that no other scrape shares.
#[async_trait]
pub trait BrowserDriverFactory: Send + Sync + 'static {
    /// Create a configured session for `config`.
    async fn create(&self, config: &BrowserConfig) -> Result<Box<dyn BrowserDriver>, BrowserError>;
}

/// Client timeout for WebDriver HTTP commands. Generous because
/// navigation legitimately waits out the page-load timeout.
const WEBDRIVER_CLIENT_TIMEOUT: Duration = Duration::from_secs(60);

/// Default [`BrowserDriverFactory`]: creates W3C WebDriver
/// sessions over HTTP, the wire protocol Selenium's local
/// `webdriver.Chrome()`/`Firefox()`/`Safari()` calls speak to
/// their driver services. Capabilities carry the same arguments
/// [`BrowserConfig::driver_arguments`] builds (Chrome also gets
/// `goog:chromeOptions` prefs; Firefox gets
/// `moz:firefoxOptions` args; Safari takes no options payload),
/// and the page-load timeout is set on the session afterwards,
/// mirroring `setup_driver`'s `set_page_load_timeout(20)`.
#[derive(Debug, Clone)]
pub struct WebDriverHttpFactory {
    endpoint: String,
    client: reqwest::Client,
}

impl Default for WebDriverHttpFactory {
    fn default() -> Self {
        Self::new(DEFAULT_WEBDRIVER_ENDPOINT)
    }
}

impl WebDriverHttpFactory {
    /// Factory talking to the WebDriver service at `endpoint`
    /// (for example `http://127.0.0.1:9515` for chromedriver).
    pub fn new(endpoint: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .timeout(WEBDRIVER_CLIENT_TIMEOUT)
            .build()
            .expect("default reqwest client");
        Self {
            endpoint: endpoint.into(),
            client,
        }
    }

    fn session_url(&self, suffix: &str) -> String {
        format!("{}/{suffix}", self.endpoint.trim_end_matches('/'))
    }
}

#[async_trait]
impl BrowserDriverFactory for WebDriverHttpFactory {
    async fn create(&self, config: &BrowserConfig) -> Result<Box<dyn BrowserDriver>, BrowserError> {
        let page_load_ms = u64::try_from(config.page_load_timeout.as_millis()).unwrap_or(u64::MAX);
        let mut always_match = json!({
            "browserName": config.browser.key(),
            "timeouts": { "pageLoad": page_load_ms },
        });
        let arguments = config.driver_arguments(current_platform());
        match config.browser {
            BrowserKind::Chrome => {
                always_match["goog:chromeOptions"] = json!({
                    "args": arguments,
                    "prefs": config.driver_preferences(),
                });
            }
            BrowserKind::Firefox => {
                always_match["moz:firefoxOptions"] = json!({ "args": arguments });
            }
            BrowserKind::Safari => {}
        }
        let create_url = self.session_url("session");
        let response = self
            .client
            .post(&create_url)
            .json(&json!({ "capabilities": { "alwaysMatch": always_match } }))
            .send()
            .await
            .map_err(|error| BrowserError::Session {
                message: format!(
                    "creating {} session at {create_url}: {error}",
                    config.browser.key()
                ),
            })?;
        let status = response.status();
        let payload: Value = response
            .json()
            .await
            .map_err(|error| BrowserError::Session {
                message: format!("decoding session response from {create_url}: {error}"),
            })?;
        if !status.is_success() {
            return Err(BrowserError::Session {
                message: format!(
                    "creating {} session at {create_url}: HTTP {status}: {payload}",
                    config.browser.key()
                ),
            });
        }
        let session_id = payload
            .pointer("/value/sessionId")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| BrowserError::Session {
                message: format!("session response from {create_url} has no sessionId: {payload}"),
            })?;
        // The session exists server-side from here on, so the
        // guard owns it immediately: if setting the page-load
        // timeout fails, or this future is cancelled while that
        // POST is in flight, the guard still DELETEs the session
        // instead of leaking it. On success the guard disarms
        // and hands the live driver to per-scrape ownership.
        let mut guard = DriverSession::new(Box::new(HttpWebDriver {
            client: self.client.clone(),
            session_base: format!(
                "{}/session/{session_id}",
                self.endpoint.trim_end_matches('/')
            ),
        }));
        // Mirror driver.set_page_load_timeout(20) after creation.
        if let Err(error) = guard.driver_mut().set_page_load_timeout(page_load_ms).await {
            guard.quit().await;
            return Err(BrowserError::Session {
                message: format!("setting page-load timeout: {error}"),
            });
        }
        Ok(guard.disarm())
    }
}

/// [`BrowserDriver`] over the W3C WebDriver HTTP endpoints of one
/// session. Readiness waits use the trait's polling defaults.
pub struct HttpWebDriver {
    client: reqwest::Client,
    session_base: String,
}

impl HttpWebDriver {
    /// Run one session command, unwrapping the W3C `value`
    /// envelope and mapping WebDriver error strings onto
    /// [`BrowserError`] (`timeout` stays distinguishable because
    /// the extraction flow treats load timeouts as recoverable).
    async fn command(
        &self,
        method: &str,
        suffix: &str,
        body: Option<Value>,
    ) -> Result<Value, BrowserError> {
        let url = format!("{}{suffix}", self.session_base);
        let request = match method {
            "POST" => self.client.post(&url),
            "DELETE" => self.client.delete(&url),
            other => {
                return Err(BrowserError::Driver {
                    message: format!("unsupported WebDriver method {other}"),
                })
            }
        };
        let request = match body {
            Some(body) => request.json(&body),
            None => request,
        };
        let response = request.send().await.map_err(|error| BrowserError::Driver {
            message: format!("{method} {url}: {error}"),
        })?;
        let status = response.status();
        let payload: Value = response
            .json()
            .await
            .map_err(|error| BrowserError::Driver {
                message: format!("decoding {method} {url} response: {error}"),
            })?;
        if status.is_success() {
            return Ok(payload.get("value").cloned().unwrap_or(Value::Null));
        }
        let error_kind = payload
            .pointer("/value/error")
            .and_then(Value::as_str)
            .unwrap_or("");
        let detail = payload
            .pointer("/value/message")
            .and_then(Value::as_str)
            .unwrap_or("unknown WebDriver error");
        if error_kind == "timeout" {
            Err(BrowserError::Timeout {
                operation: format!("{method} {suffix}"),
            })
        } else {
            Err(BrowserError::Driver {
                message: format!("{method} {suffix}: {error_kind}: {detail}"),
            })
        }
    }
}

#[async_trait]
impl BrowserDriver for HttpWebDriver {
    async fn navigate(&mut self, url: &str) -> Result<(), BrowserError> {
        self.command("POST", "/url", Some(json!({ "url": url })))
            .await
            .map_err(|error| match error {
                BrowserError::Timeout { .. } => BrowserError::NavigationTimeout {
                    url: url.to_string(),
                },
                other => other,
            })?;
        Ok(())
    }

    async fn execute_script(&mut self, script: &str) -> Result<Value, BrowserError> {
        self.command(
            "POST",
            "/execute/sync",
            Some(json!({ "script": script, "args": [] })),
        )
        .await
    }

    async fn set_page_load_timeout(&mut self, millis: u64) -> Result<(), BrowserError> {
        self.command("POST", "/timeouts", Some(json!({ "pageLoad": millis })))
            .await?;
        Ok(())
    }

    async fn quit(&mut self) {
        let _ = self.command("DELETE", "", None).await;
    }
}

/// Owning guard for one driver session. The driver stays owned
/// by the guard for its whole lifetime — including across the
/// `quit().await` itself — and `released` flips only after that
/// await completes. So every exit releases the session exactly
/// once: completed paths quit explicitly, and cancellation at
/// any await (setup, navigation, extraction, or mid-quit) drops
/// the guard with `released == false`, letting `Drop` spawn the
/// quit on the current runtime. Python's `finally:
/// driver.quit()` releases on success and failure alike but
/// cannot run when the thread itself is torn down; the guard
/// extends the same guarantee to dropped futures.
struct DriverSession {
    driver: Option<Box<dyn BrowserDriver>>,
    released: bool,
}

impl DriverSession {
    fn new(driver: Box<dyn BrowserDriver>) -> Self {
        Self {
            driver: Some(driver),
            released: false,
        }
    }

    fn driver_mut(&mut self) -> &mut dyn BrowserDriver {
        self.driver
            .as_deref_mut()
            .expect("driver present until disarm/drop")
    }

    /// Quit the session, keeping ownership in the guard until
    /// the quit completes. If the calling future is cancelled
    /// mid-quit, `released` stays false and `Drop` retries the
    /// quit (a duplicate DELETE against an already-deleted
    /// session is ignored by the HTTP driver).
    async fn quit(&mut self) {
        if self.released {
            return;
        }
        if let Some(driver) = self.driver.as_deref_mut() {
            driver.quit().await;
        }
        self.released = true;
    }

    /// Hand the driver back without quitting, for ownership
    /// transfer after successful setup. The guard then drops
    /// with no driver and does not quit.
    fn disarm(mut self) -> Box<dyn BrowserDriver> {
        self.driver
            .take()
            .expect("driver present until disarm/drop")
    }
}

impl Drop for DriverSession {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        if let Some(mut driver) = self.driver.take() {
            // Without a runtime there is no executor to run the
            // async quit on; dropping the driver then closes its
            // HTTP client state without a DELETE.
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    driver.quit().await;
                });
            }
        }
    }
}

/// Scroll until the page height stops growing, at most
/// `config.max_scrolls` steps (Python `_scroll_to_bottom`, plus
/// the port's cap). Each step scrolls, pauses `scroll_delay` for
/// lazy content, and re-reads `document.body.scrollHeight`.
pub async fn scroll_to_bottom(
    driver: &mut dyn BrowserDriver,
    config: &BrowserConfig,
) -> Result<(), BrowserError> {
    let mut last_height = scroll_height(driver).await?;
    for _ in 0..config.max_scrolls {
        driver.execute_script(SCRIPT_SCROLL_TO_BOTTOM).await?;
        tokio::time::sleep(config.scroll_delay).await;
        let new_height = scroll_height(driver).await?;
        if new_height == last_height {
            break;
        }
        last_height = new_height;
    }
    Ok(())
}

async fn scroll_height(driver: &mut dyn BrowserDriver) -> Result<f64, BrowserError> {
    let value = driver.execute_script(SCRIPT_SCROLL_HEIGHT).await?;
    Ok(value.as_f64().unwrap_or(0.0))
}

/// Scroll to a fraction of the page height (Python
/// `_scroll_to_percentage`). Ratios outside `0.0..=1.0` are
/// [`BrowserError::InvalidInput`] with Python's message.
pub async fn scroll_to_percentage(
    driver: &mut dyn BrowserDriver,
    ratio: f64,
) -> Result<(), BrowserError> {
    if !(0.0..=1.0).contains(&ratio) {
        return Err(BrowserError::InvalidInput {
            message: "Percentage should be between 0 and 1".to_string(),
        });
    }
    driver
        .execute_script(&format!(
            "window.scrollTo(0, document.body.scrollHeight * {ratio});"
        ))
        .await?;
    Ok(())
}

/// Browser adapter mirroring `BrowserScraper` behind the shared
/// [`ScrapeAdapter`] seam. Each call opens a fresh isolated
/// session through the factory, extracts the rendered page, and
/// releases the session before returning.
pub struct BrowserScraper {
    config: BrowserConfig,
    factory: Arc<dyn BrowserDriverFactory>,
    pdf: PdfScraper,
}

impl Default for BrowserScraper {
    fn default() -> Self {
        Self::new()
    }
}

impl BrowserScraper {
    /// Adapter with the baseline config (Chrome, headed) and the
    /// HTTP WebDriver factory at [`DEFAULT_WEBDRIVER_ENDPOINT`].
    pub fn new() -> Self {
        Self {
            config: BrowserConfig::default(),
            factory: Arc::new(WebDriverHttpFactory::default()),
            pdf: PdfScraper::new(),
        }
    }

    /// Adapter with an explicit config and the default HTTP
    /// factory.
    pub fn with_config(config: BrowserConfig) -> Self {
        Self {
            config,
            factory: Arc::new(WebDriverHttpFactory::default()),
            pdf: PdfScraper::new(),
        }
    }

    /// Adapter over an injected config, driver factory, and PDF
    /// forwarder (the seams tests drive).
    pub fn with_driver_factory(
        config: BrowserConfig,
        factory: Arc<dyn BrowserDriverFactory>,
    ) -> Self {
        Self {
            config,
            factory,
            pdf: PdfScraper::new(),
        }
    }

    /// Replace the PDF forwarder used for `.pdf` URLs.
    pub fn with_pdf_scraper(mut self, pdf: PdfScraper) -> Self {
        self.pdf = pdf;
        self
    }

    /// The explicit configuration every session is created with.
    pub fn config(&self) -> &BrowserConfig {
        &self.config
    }

    /// Scrape with typed errors. An empty URL returns Python's
    /// fixed sentence without opening a session. Every other
    /// path releases the session before returning, success or
    /// failure.
    pub async fn scrape_strict(&self, url: &str) -> Result<ScrapedContent, BrowserError> {
        if url.is_empty() {
            return Ok(ScrapedContent::new(UNSPECIFIED_URL_MESSAGE, ""));
        }
        let driver = self.factory.create(&self.config).await?;
        let mut session = DriverSession::new(driver);
        let result = self
            .scrape_text_with_selenium(session.driver_mut(), url)
            .await;
        session.quit().await;
        result
    }

    /// Rendered-page extraction over an open session, mirroring
    /// `scrape_text_with_selenium` step for step.
    async fn scrape_text_with_selenium(
        &self,
        driver: &mut dyn BrowserDriver,
        url: &str,
    ) -> Result<ScrapedContent, BrowserError> {
        match driver.navigate(url).await {
            Ok(()) => {}
            Err(BrowserError::NavigationTimeout { .. }) => {
                driver.execute_script(SCRIPT_STOP).await?;
            }
            Err(error) => return Err(error),
        }

        // One try block in Python: if the body wait times out,
        // the readyState wait is skipped and window.stop() runs
        // once; a readyState timeout likewise stops and proceeds
        // with the partially loaded DOM.
        let body_visible = driver
            .wait_for_body_visible(self.config.wait_timeout, self.config.poll_interval)
            .await?;
        if body_visible {
            let ready = driver
                .wait_for_ready_complete(self.config.wait_timeout, self.config.poll_interval)
                .await?;
            if !ready {
                driver.execute_script(SCRIPT_STOP).await?;
            }
        } else {
            driver.execute_script(SCRIPT_STOP).await?;
        }

        // Python catches WebDriverException around scrolling and
        // continues to extraction; other failures propagate.
        if let Err(error) = scroll_to_bottom(driver, &self.config).await {
            if !error.is_driver_error() {
                return Err(error);
            }
        }

        if url.ends_with(".pdf") {
            let text = self
                .pdf
                .scrape_link(url)
                .await
                .map_err(|error| BrowserError::Pdf {
                    message: error.to_string(),
                })?;
            return Ok(ScrapedContent::new(text.content, ""));
        }

        let page_source = driver.execute_script(SCRIPT_OUTER_HTML).await?;
        let Some(html) = page_source.as_str() else {
            return Ok(ScrapedContent::empty());
        };
        let extracted = extract_html(html);
        Ok(ScrapedContent::new(extracted.text, extracted.title))
    }
}

#[async_trait]
impl ScrapeAdapter for BrowserScraper {
    fn name(&self) -> &'static str {
        "BrowserScraper"
    }

    async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
        // Python scrape(): ("", "") on any exception after the
        // empty-URL sentence; the session guard has already
        // released the driver by the time strict returns.
        Ok(match self.scrape_strict(url).await {
            Ok(content) => content,
            Err(_) => ScrapedContent::empty(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrape::pdf::{PdfByteFetcher, PdfError};
    use crate::scrape::StubServer;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    const FIXTURE_HTML: &str = "<html><head><title>Fake Title</title></head><body>\
        <nav>Skip me</nav><article><h1>Heading</h1><p>Body   text  here</p></article>\
        </body></html>";

    #[derive(Clone)]
    struct Script {
        navigate: Result<(), BrowserError>,
        body_wait: Option<Result<bool, BrowserError>>,
        ready_wait: Option<Result<bool, BrowserError>>,
        heights: VecDeque<f64>,
        height_grows_forever: bool,
        last_height: f64,
        ready_states: VecDeque<String>,
        body_visibility: VecDeque<bool>,
        body_visible_fallback: bool,
        outer_html: Value,
        fail_script_containing: Option<String>,
        navigate_waits_for_release: bool,
    }

    impl Default for Script {
        fn default() -> Self {
            Self {
                navigate: Ok(()),
                body_wait: None,
                ready_wait: None,
                heights: VecDeque::new(),
                height_grows_forever: false,
                last_height: 0.0,
                ready_states: VecDeque::new(),
                body_visibility: VecDeque::new(),
                body_visible_fallback: true,
                outer_html: Value::String(FIXTURE_HTML.to_string()),
                fail_script_containing: None,
                navigate_waits_for_release: false,
            }
        }
    }

    struct FakeShared {
        script: Mutex<Script>,
        log: Mutex<Vec<String>>,
        quit: AtomicBool,
        quit_count: Mutex<usize>,
        #[allow(dead_code)]
        release: tokio::sync::Notify,
    }

    impl FakeShared {
        fn record(&self, entry: String) {
            self.log.lock().expect("log").push(entry);
        }
        fn count(&self, needle: &str) -> usize {
            self.log
                .lock()
                .expect("log")
                .iter()
                .filter(|entry| entry.contains(needle))
                .count()
        }
        fn contains(&self, needle: &str) -> bool {
            self.count(needle) > 0
        }
    }

    struct FakeDriver {
        shared: Arc<FakeShared>,
    }

    #[async_trait]
    impl BrowserDriver for FakeDriver {
        async fn navigate(&mut self, url: &str) -> Result<(), BrowserError> {
            self.shared.record(format!("navigate:{url}"));
            let (result, waits) = {
                let script = self.shared.script.lock().expect("script");
                (script.navigate.clone(), script.navigate_waits_for_release)
            };
            if waits {
                self.shared.release.notified().await;
            }
            result
        }

        async fn execute_script(&mut self, script: &str) -> Result<Value, BrowserError> {
            self.shared.record(format!("script:{script}"));
            let mut state = self.shared.script.lock().expect("script");
            if let Some(needle) = &state.fail_script_containing {
                if script.contains(needle.as_str()) {
                    return Err(BrowserError::Driver {
                        message: format!("script failed: {script}"),
                    });
                }
            }
            Ok(match script {
                SCRIPT_BODY_VISIBLE => Value::Bool(
                    state
                        .body_visibility
                        .pop_front()
                        .unwrap_or(state.body_visible_fallback),
                ),
                SCRIPT_READY_STATE => Value::String(
                    state
                        .ready_states
                        .pop_front()
                        .unwrap_or_else(|| "complete".to_string()),
                ),
                SCRIPT_SCROLL_HEIGHT => {
                    if state.height_grows_forever {
                        state.last_height += 100.0;
                        json!(state.last_height)
                    } else if let Some(height) = state.heights.pop_front() {
                        state.last_height = height;
                        json!(height)
                    } else {
                        json!(state.last_height)
                    }
                }
                SCRIPT_OUTER_HTML => state.outer_html.clone(),
                _ => Value::Null,
            })
        }

        async fn wait_for_body_visible(
            &mut self,
            timeout: Duration,
            poll_interval: Duration,
        ) -> Result<bool, BrowserError> {
            self.shared.record("wait:body".to_string());
            let scripted = self.shared.script.lock().expect("script").body_wait.clone();
            match scripted {
                Some(result) => result,
                None => {
                    poll_script(
                        self,
                        SCRIPT_BODY_VISIBLE,
                        |value| value.as_bool().unwrap_or(false),
                        timeout,
                        poll_interval,
                    )
                    .await
                }
            }
        }

        async fn wait_for_ready_complete(
            &mut self,
            timeout: Duration,
            poll_interval: Duration,
        ) -> Result<bool, BrowserError> {
            self.shared.record("wait:ready".to_string());
            let scripted = self
                .shared
                .script
                .lock()
                .expect("script")
                .ready_wait
                .clone();
            match scripted {
                Some(result) => result,
                None => {
                    poll_script(
                        self,
                        SCRIPT_READY_STATE,
                        |value| value.as_str() == Some("complete"),
                        timeout,
                        poll_interval,
                    )
                    .await
                }
            }
        }

        async fn quit(&mut self) {
            self.shared.quit.store(true, Ordering::SeqCst);
            *self.shared.quit_count.lock().expect("quit_count") += 1;
            self.shared.record("quit".to_string());
        }
    }

    struct FakeFactory {
        shared: Arc<FakeShared>,
        configs: Arc<Mutex<Vec<BrowserConfig>>>,
        create_error: Option<String>,
    }

    #[async_trait]
    impl BrowserDriverFactory for FakeFactory {
        async fn create(
            &self,
            config: &BrowserConfig,
        ) -> Result<Box<dyn BrowserDriver>, BrowserError> {
            self.configs.lock().expect("configs").push(config.clone());
            if let Some(message) = &self.create_error {
                return Err(BrowserError::Session {
                    message: message.clone(),
                });
            }
            Ok(Box::new(FakeDriver {
                shared: self.shared.clone(),
            }))
        }
    }

    fn harness(
        script: Script,
    ) -> (
        BrowserScraper,
        Arc<FakeShared>,
        Arc<Mutex<Vec<BrowserConfig>>>,
    ) {
        let shared = Arc::new(FakeShared {
            script: Mutex::new(script),
            log: Mutex::new(Vec::new()),
            quit: AtomicBool::new(false),
            quit_count: Mutex::new(0),
            release: tokio::sync::Notify::new(),
        });
        let configs = Arc::new(Mutex::new(Vec::new()));
        let config = BrowserConfig {
            scroll_delay: Duration::ZERO,
            ..BrowserConfig::default()
        };
        let scraper = BrowserScraper::with_driver_factory(
            config,
            Arc::new(FakeFactory {
                shared: shared.clone(),
                configs: configs.clone(),
                create_error: None,
            }),
        );
        (scraper, shared, configs)
    }

    #[test]
    fn config_defaults_and_driver_arguments_match_setup_driver() {
        let config = BrowserConfig::default();
        assert_eq!(config.browser, BrowserKind::Chrome);
        assert!(!config.headless);
        assert_eq!(config.user_agent, DEFAULT_USER_AGENT);
        assert_eq!(config.page_load_timeout, Duration::from_secs(20));
        assert_eq!(config.wait_timeout, Duration::from_secs(20));
        assert_eq!(config.scroll_delay, Duration::from_secs(2));
        assert_eq!(BrowserKind::from_key("firefox"), Some(BrowserKind::Firefox));
        assert_eq!(BrowserKind::from_key("opera"), None);

        let ua = format!("user-agent={DEFAULT_USER_AGENT}");
        assert_eq!(
            config.driver_arguments("darwin"),
            [
                ua.clone(),
                "--enable-javascript".to_string(),
                "--no-sandbox".to_string()
            ]
        );
        assert_eq!(
            config.driver_preferences(),
            json!({ "download_restrictions": 3 })
        );

        let headless_linux = BrowserConfig::new(BrowserKind::Chrome, true);
        assert_eq!(
            headless_linux.driver_arguments("linux"),
            [
                ua.clone(),
                "--headless".to_string(),
                "--enable-javascript".to_string(),
                "--disable-dev-shm-usage".to_string(),
                "--remote-debugging-port=9222".to_string(),
                "--no-sandbox".to_string(),
            ]
        );

        let firefox = BrowserConfig::new(BrowserKind::Firefox, true);
        assert_eq!(
            firefox.driver_arguments("linux"),
            [
                ua.clone(),
                "--headless".to_string(),
                "--enable-javascript".to_string()
            ]
        );
        assert_eq!(firefox.driver_preferences(), json!({}));

        let safari = BrowserConfig::new(BrowserKind::Safari, false);
        assert_eq!(
            safari.driver_arguments("darwin"),
            [ua, "--enable-javascript".to_string()]
        );
    }

    #[tokio::test]
    async fn success_extracts_dom_and_releases_session() {
        let script = Script {
            heights: VecDeque::from([100.0, 300.0, 300.0]),
            ..Script::default()
        };
        let (scraper, shared, configs) = harness(script);
        assert_eq!(scraper.name(), "BrowserScraper");
        let content = scraper
            .scrape_strict("https://example.com/page")
            .await
            .expect("scrape");
        assert_eq!(content.title, "Fake Title");
        assert_eq!(content.content, "Fake Title\nHeading\nBody text here");
        assert!(shared.quit.load(Ordering::SeqCst), "session not released");
        assert_eq!(*shared.quit_count.lock().expect("quit_count"), 1);
        assert_eq!(shared.count("navigate:https://example.com/page"), 1);
        assert_eq!(shared.count(SCRIPT_SCROLL_TO_BOTTOM), 2);
        let recorded = configs.lock().expect("configs");
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].browser, BrowserKind::Chrome);
        assert!(!recorded[0].headless);
    }

    #[tokio::test]
    async fn navigation_timeout_stops_and_continues() {
        let script = Script {
            navigate: Err(BrowserError::NavigationTimeout {
                url: "https://example.com/slow".to_string(),
            }),
            heights: VecDeque::from([10.0, 10.0]),
            ..Script::default()
        };
        let (scraper, shared, _configs) = harness(script);
        let content = scraper
            .scrape_strict("https://example.com/slow")
            .await
            .expect("scrape continues after load timeout");
        assert_eq!(content.title, "Fake Title");
        assert_eq!(shared.count(SCRIPT_STOP), 1);
        assert!(shared.quit.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn navigation_failure_releases_and_seam_is_empty() {
        let script = Script {
            navigate: Err(BrowserError::Driver {
                message: "invalid session".to_string(),
            }),
            ..Script::default()
        };
        let (scraper, shared, _configs) = harness(script);
        let error = scraper
            .scrape_strict("https://example.com/page")
            .await
            .unwrap_err();
        assert!(error.is_driver_error(), "{error:?}");
        assert!(
            shared.quit.load(Ordering::SeqCst),
            "not released on nav failure"
        );
        let content = scraper
            .scrape("https://example.com/page")
            .await
            .expect("seam");
        assert_eq!(content, ScrapedContent::empty());
        assert_eq!(*shared.quit_count.lock().expect("quit_count"), 2);
    }

    #[tokio::test]
    async fn body_wait_timeout_extracts_partial_dom() {
        let script = Script {
            body_wait: Some(Ok(false)),
            heights: VecDeque::from([5.0, 5.0]),
            outer_html: Value::String("<html><body><p>Partial text".to_string()),
            ..Script::default()
        };
        let (scraper, shared, _configs) = harness(script);
        let content = scraper
            .scrape_strict("https://example.com/partial")
            .await
            .expect("partial DOM still extracts");
        assert_eq!(content.content, "Partial text");
        assert_eq!(content.title, "");
        assert_eq!(shared.count(SCRIPT_STOP), 1);
        assert_eq!(
            shared.count("wait:ready"),
            0,
            "ready wait skipped after body timeout"
        );
        assert!(shared.quit.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn ready_wait_timeout_extracts_partial_dom() {
        let script = Script {
            ready_wait: Some(Ok(false)),
            heights: VecDeque::from([5.0, 5.0]),
            ..Script::default()
        };
        let (scraper, shared, _configs) = harness(script);
        let content = scraper
            .scrape_strict("https://example.com/page")
            .await
            .expect("scrape");
        assert_eq!(content.title, "Fake Title");
        assert_eq!(shared.count("wait:ready"), 1);
        assert_eq!(shared.count(SCRIPT_STOP), 1);
        assert!(shared.quit.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn scroll_driver_error_is_swallowed() {
        let script = Script {
            heights: VecDeque::from([100.0, 200.0]),
            fail_script_containing: Some("scrollTo(0, document.body.scrollHeight);".to_string()),
            ..Script::default()
        };
        let (scraper, shared, _configs) = harness(script);
        let content = scraper
            .scrape_strict("https://example.com/page")
            .await
            .expect("scroll failure continues to extraction");
        assert_eq!(content.title, "Fake Title");
        assert!(shared.quit.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn outer_html_failure_releases_and_seam_is_empty() {
        let script = Script {
            heights: VecDeque::from([10.0, 10.0]),
            fail_script_containing: Some("outerHTML".to_string()),
            ..Script::default()
        };
        let (scraper, shared, _configs) = harness(script);
        let error = scraper
            .scrape_strict("https://example.com/page")
            .await
            .unwrap_err();
        assert!(error.is_driver_error(), "{error:?}");
        assert!(shared.quit.load(Ordering::SeqCst));
        let content = scraper
            .scrape("https://example.com/page")
            .await
            .expect("seam");
        assert_eq!(content, ScrapedContent::empty());
    }

    #[tokio::test]
    async fn scroll_is_capped_when_height_grows_forever() {
        let (scraper, shared, _configs) = harness(Script {
            height_grows_forever: true,
            ..Script::default()
        });
        let capped = BrowserScraper::with_driver_factory(
            BrowserConfig {
                max_scrolls: 3,
                scroll_delay: Duration::ZERO,
                ..BrowserConfig::default()
            },
            Arc::new(FakeFactory {
                shared: shared.clone(),
                configs: Arc::new(Mutex::new(Vec::new())),
                create_error: None,
            }),
        );
        let content = capped
            .scrape_strict("https://example.com/long")
            .await
            .expect("scrape stops at cap and extracts");
        assert_eq!(content.title, "Fake Title");
        assert_eq!(shared.count(SCRIPT_SCROLL_TO_BOTTOM), 3);
        assert!(shared.quit.load(Ordering::SeqCst));
        drop(scraper);
    }

    #[tokio::test]
    async fn factory_failure_is_session_error_and_seam_empty() {
        let shared = Arc::new(FakeShared {
            script: Mutex::new(Script::default()),
            log: Mutex::new(Vec::new()),
            quit: AtomicBool::new(false),
            quit_count: Mutex::new(0),
            release: tokio::sync::Notify::new(),
        });
        let scraper = BrowserScraper::with_driver_factory(
            BrowserConfig::default(),
            Arc::new(FakeFactory {
                shared: shared.clone(),
                configs: Arc::new(Mutex::new(Vec::new())),
                create_error: Some("no chromedriver".to_string()),
            }),
        );
        let error = scraper
            .scrape_strict("https://example.com/page")
            .await
            .unwrap_err();
        assert!(matches!(error, BrowserError::Session { .. }), "{error:?}");
        assert!(
            !shared.quit.load(Ordering::SeqCst),
            "no session existed to quit"
        );
        let content = scraper
            .scrape("https://example.com/page")
            .await
            .expect("seam");
        assert_eq!(content, ScrapedContent::empty());
    }

    #[tokio::test]
    async fn empty_url_returns_sentence_without_session() {
        let (scraper, shared, configs) = harness(Script::default());
        let content = scraper.scrape("").await.expect("seam");
        assert_eq!(content.content, UNSPECIFIED_URL_MESSAGE);
        assert_eq!(content.title, "");
        assert!(configs.lock().expect("configs").is_empty());
        assert!(!shared.quit.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn cancellation_releases_driver() {
        let (scraper, shared, _configs) = harness(Script {
            navigate_waits_for_release: true,
            ..Script::default()
        });
        let url = "https://example.com/slow".to_string();
        let task = tokio::spawn(async move { scraper.scrape_strict(&url).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        task.abort();
        let _ = task.await;
        for _ in 0..100 {
            if shared.quit.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            shared.quit.load(Ordering::SeqCst),
            "driver not released after cancellation"
        );
    }

    #[tokio::test]
    async fn scroll_to_percentage_validates_and_formats() {
        let shared = Arc::new(FakeShared {
            script: Mutex::new(Script::default()),
            log: Mutex::new(Vec::new()),
            quit: AtomicBool::new(false),
            quit_count: Mutex::new(0),
            release: tokio::sync::Notify::new(),
        });
        let mut driver = FakeDriver {
            shared: shared.clone(),
        };
        for ratio in [-0.1, 1.5, f64::NAN] {
            let error = scroll_to_percentage(&mut driver, ratio).await.unwrap_err();
            assert!(
                matches!(error, BrowserError::InvalidInput { .. }),
                "{ratio} -> {error:?}"
            );
            assert_eq!(error.to_string(), "Percentage should be between 0 and 1");
        }
        scroll_to_percentage(&mut driver, 0.5)
            .await
            .expect("scroll");
        assert!(shared.contains("window.scrollTo(0, document.body.scrollHeight * 0.5);"));
        scroll_to_percentage(&mut driver, 1.0)
            .await
            .expect("scroll");
        assert!(shared.contains("window.scrollTo(0, document.body.scrollHeight * 1);"));
    }

    #[tokio::test]
    async fn default_ready_wait_polls_until_complete() {
        let shared = Arc::new(FakeShared {
            script: Mutex::new(Script {
                ready_states: VecDeque::from([
                    "loading".to_string(),
                    "interactive".to_string(),
                    "complete".to_string(),
                ]),
                ..Script::default()
            }),
            log: Mutex::new(Vec::new()),
            quit: AtomicBool::new(false),
            quit_count: Mutex::new(0),
            release: tokio::sync::Notify::new(),
        });
        let mut driver = FakeDriver {
            shared: shared.clone(),
        };
        let ready = driver
            .wait_for_ready_complete(Duration::from_secs(5), Duration::from_millis(1))
            .await
            .expect("wait");
        assert!(ready);
        assert_eq!(shared.count(SCRIPT_READY_STATE), 3);
    }

    struct FixedPdfFetcher(Vec<u8>);

    #[async_trait]
    impl PdfByteFetcher for FixedPdfFetcher {
        async fn fetch(&self, _url: &str) -> Result<Vec<u8>, PdfError> {
            Ok(self.0.clone())
        }
    }

    #[tokio::test]
    async fn pdf_url_forwards_to_pdf_extractor() {
        let bytes =
            crate::scrape::pdf::tests::build_pdf(&["Alpha page one text", "Beta page two text"]);
        let (scraper, shared, _configs) = harness(Script {
            heights: VecDeque::from([10.0, 10.0]),
            ..Script::default()
        });
        let scraper = scraper
            .with_pdf_scraper(PdfScraper::new().with_fetcher(Arc::new(FixedPdfFetcher(bytes))));
        let content = scraper
            .scrape_strict("https://example.com/doc.pdf")
            .await
            .expect("pdf forward");
        assert_eq!(
            content.content,
            "Alpha page one text\n\nBeta page two text\n"
        );
        assert_eq!(content.title, "");
        assert_eq!(
            shared.count(SCRIPT_OUTER_HTML),
            0,
            "PDF path skips DOM extraction"
        );
        assert!(shared.quit.load(Ordering::SeqCst));
    }

    fn webdriver_stub(
        expected: usize,
        navigate_times_out: bool,
        timeouts_fails: bool,
        timeouts_delay: Duration,
        visibility_failures: usize,
    ) -> StubServer {
        let html = "<html><head><title>Wire Title</title></head><body>\
                    <p>Wire body text</p></body></html>"
            .to_string();
        let visibility_calls = Arc::new(Mutex::new(0usize));
        StubServer::start(expected, move |request| {
            let respond = |status: u16, body: String| {
                (
                    status,
                    vec![("Content-Type".to_string(), "application/json".to_string())],
                    body,
                )
            };
            if request.starts_with("POST /session HTTP") {
                respond(
                    200,
                    r#"{"value":{"sessionId":"abc","capabilities":{}}}"#.to_string(),
                )
            } else if request.contains("/session/abc/timeouts") {
                if !timeouts_delay.is_zero() {
                    std::thread::sleep(timeouts_delay);
                }
                if timeouts_fails {
                    respond(
                        500,
                        r#"{"value":{"error":"unknown error","message":"timeouts unsupported"}}"#
                            .to_string(),
                    )
                } else {
                    respond(200, r#"{"value":null}"#.to_string())
                }
            } else if request.contains("/session/abc/url") {
                if navigate_times_out {
                    respond(
                        500,
                        r#"{"value":{"error":"timeout","message":"page load timed out"}}"#
                            .to_string(),
                    )
                } else {
                    respond(200, r#"{"value":null}"#.to_string())
                }
            } else if request.contains("/session/abc/execute/sync") {
                if request.contains("outerHTML") {
                    respond(200, json!({ "value": html }).to_string())
                } else if request.contains("scrollHeight") && !request.contains("scrollTo") {
                    respond(200, r#"{"value":42}"#.to_string())
                } else if request.contains("readyState") {
                    respond(200, r#"{"value":"complete"}"#.to_string())
                } else if request.contains("getComputedStyle") {
                    let mut calls = visibility_calls.lock().expect("visibility calls");
                    *calls += 1;
                    let visible = *calls > visibility_failures;
                    respond(200, json!({ "value": visible }).to_string())
                } else {
                    respond(200, r#"{"value":null}"#.to_string())
                }
            } else {
                // DELETE /session/abc
                respond(200, r#"{"value":null}"#.to_string())
            }
        })
    }

    fn http_scraper(endpoint: &str) -> BrowserScraper {
        BrowserScraper::with_driver_factory(
            BrowserConfig {
                scroll_delay: Duration::ZERO,
                ..BrowserConfig::default()
            },
            Arc::new(WebDriverHttpFactory::new(endpoint.to_string())),
        )
    }

    #[tokio::test]
    async fn http_webdriver_end_to_end_loopback() {
        // create, timeouts, url, body poll, ready poll, height,
        // scroll, height, outerHTML, DELETE.
        let server = webdriver_stub(10, false, false, Duration::ZERO, 0);
        let scraper = http_scraper(&server.url(""));
        let content = scraper
            .scrape_strict("https://example.com/")
            .await
            .expect("http scrape");
        assert_eq!(content.title, "Wire Title");
        assert_eq!(content.content, "Wire Title\nWire body text");
        let recorded = server.recorded();
        assert_eq!(recorded.len(), 10, "{recorded:?}");
        assert!(
            recorded[0].contains("goog:chromeOptions"),
            "{}",
            recorded[0]
        );
        assert!(recorded[0].contains("user-agent="), "{}", recorded[0]);
        assert!(
            recorded[0].contains("download_restrictions"),
            "{}",
            recorded[0]
        );
        assert!(
            recorded[9].starts_with("DELETE /session/abc"),
            "{}",
            recorded[9]
        );
    }

    #[tokio::test]
    async fn http_navigation_timeout_recovers_loopback() {
        // create, timeouts, url(500 timeout), window.stop(), body
        // poll, ready poll, height, scroll, height, outerHTML, DELETE.
        let server = webdriver_stub(11, true, false, Duration::ZERO, 0);
        let scraper = http_scraper(&server.url(""));
        let content = scraper
            .scrape_strict("https://example.com/slow")
            .await
            .expect("load timeout recovers into extraction");
        assert_eq!(content.title, "Wire Title");
        let recorded = server.recorded();
        assert_eq!(recorded.len(), 11, "{recorded:?}");
        assert!(
            recorded
                .iter()
                .any(|request| request.contains("window.stop()")),
            "{recorded:?}"
        );
        assert!(
            recorded[10].starts_with("DELETE /session/abc"),
            "{}",
            recorded[10]
        );
    }

    #[test]
    fn body_visibility_script_checks_style_and_size() {
        // Selenium visibility, not mere presence: a display:none
        // or zero-size body must not satisfy the wait.
        for needle in [
            "document.body",
            "getComputedStyle",
            "display==='none'",
            "visibility==='hidden'",
            "getBoundingClientRect",
            "width>0",
            "height>0",
        ] {
            assert!(SCRIPT_BODY_VISIBLE.contains(needle), "missing {needle}");
        }
    }

    #[tokio::test]
    async fn default_body_wait_polls_until_visible() {
        let shared = Arc::new(FakeShared {
            script: Mutex::new(Script {
                body_visibility: VecDeque::from([false, false, true]),
                ..Script::default()
            }),
            log: Mutex::new(Vec::new()),
            quit: AtomicBool::new(false),
            quit_count: Mutex::new(0),
            release: tokio::sync::Notify::new(),
        });
        let mut driver = FakeDriver {
            shared: shared.clone(),
        };
        let visible = driver
            .wait_for_body_visible(Duration::from_secs(5), Duration::from_millis(1))
            .await
            .expect("wait");
        assert!(visible);
        assert_eq!(shared.count(SCRIPT_BODY_VISIBLE), 3);
    }

    #[tokio::test]
    async fn default_body_wait_times_out_to_false() {
        let shared = Arc::new(FakeShared {
            script: Mutex::new(Script {
                body_visible_fallback: false,
                ..Script::default()
            }),
            log: Mutex::new(Vec::new()),
            quit: AtomicBool::new(false),
            quit_count: Mutex::new(0),
            release: tokio::sync::Notify::new(),
        });
        let mut driver = FakeDriver {
            shared: shared.clone(),
        };
        let visible = driver
            .wait_for_body_visible(Duration::from_millis(20), Duration::from_millis(2))
            .await
            .expect("wait");
        assert!(!visible, "never-visible body must time out false");
        assert!(shared.count(SCRIPT_BODY_VISIBLE) >= 2);
    }

    #[tokio::test]
    async fn http_timeouts_failure_deletes_session_loopback() {
        // POST /session succeeds, POST /timeouts fails: create
        // must DELETE the half-open session before returning Err.
        let server = webdriver_stub(3, false, true, Duration::ZERO, 0);
        let factory = WebDriverHttpFactory::new(server.url(""));
        let error = factory
            .create(&BrowserConfig::default())
            .await
            .err()
            .expect("create fails at timeouts step");
        assert!(matches!(error, BrowserError::Session { .. }), "{error:?}");
        assert!(
            error.to_string().contains("setting page-load timeout"),
            "{error}"
        );
        let recorded = server.recorded();
        assert_eq!(recorded.len(), 3, "{recorded:?}");
        assert!(
            recorded[1].contains("/session/abc/timeouts"),
            "{}",
            recorded[1]
        );
        assert!(
            recorded[2].starts_with("DELETE /session/abc"),
            "session leaked after timeouts failure: {}",
            recorded[2]
        );
    }

    #[tokio::test]
    async fn http_timeouts_cancellation_deletes_session_loopback() {
        // Cancel create() while POST /timeouts is in flight: the
        // guard's Drop must still DELETE the created session.
        let server = webdriver_stub(3, false, false, Duration::from_millis(400), 0);
        let factory = Arc::new(WebDriverHttpFactory::new(server.url("")));
        let config = BrowserConfig::default();
        let task = tokio::spawn(async move { factory.create(&config).await });
        // Wait until the timeouts POST is actually in flight.
        for _ in 0..200 {
            if server
                .recorded()
                .iter()
                .any(|request| request.contains("/session/abc/timeouts"))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        task.abort();
        let _ = task.await;
        // The stub thread is still sleeping in the timeouts
        // handler; poll until it records the guard-spawned DELETE.
        let mut deleted = false;
        for _ in 0..500 {
            if server
                .recorded()
                .iter()
                .any(|request| request.starts_with("DELETE /session/abc"))
            {
                deleted = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(deleted, "session leaked on timeouts cancellation");
    }

    #[tokio::test]
    async fn http_body_visibility_sequence_loopback() {
        // First two visibility probes answer false (e.g. body
        // still display:none), the third true: the wait polls
        // rather than accepting mere body presence.
        // create, timeouts, url, visibility*3, ready, height,
        // scroll, height, outerHTML, DELETE = 12.
        let server = webdriver_stub(12, false, false, Duration::ZERO, 2);
        let scraper = http_scraper(&server.url(""));
        let content = scraper
            .scrape_strict("https://example.com/")
            .await
            .expect("http scrape");
        assert_eq!(content.title, "Wire Title");
        let recorded = server.recorded();
        assert_eq!(recorded.len(), 12, "{recorded:?}");
        let visibility_probes = recorded
            .iter()
            .filter(|request| request.contains("getComputedStyle"))
            .count();
        assert_eq!(visibility_probes, 3, "{recorded:?}");
        assert!(
            recorded[11].starts_with("DELETE /session/abc"),
            "{}",
            recorded[11]
        );
    }
}
