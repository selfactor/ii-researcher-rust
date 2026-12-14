//! PDF text extraction adapter (R38).
//!
//! Port of `PyMuPDFScraper` in
//! `ii_researcher/tool_clients/scraper/pymupdf/pymupdf.py` and of
//! `scrape_pdf_with_pymupdf` in
//! `ii_researcher/tool_clients/scraper/browser/processing/scrape_skills.py`
//! (the browser adapter's PDF forwarding function, whose ordered-text
//! behavior is served by [`extract_pdf_text_from_url`]).
//!
//! Python behavior preserved:
//! - A link is a URL when `urlparse` yields both a scheme and a
//!   network location; anything else is treated as a local file path.
//! - GitHub blob links ending in `.pdf` are rewritten to
//!   `raw.githubusercontent.com` before download.
//! - Downloads use a 5 second timeout and stream to a temporary
//!   `.pdf` file which is then loaded from disk.
//! - Page texts are joined with `\n` in page order and the title is
//!   always empty.
//!
//! Deliberate fixes over the baseline: the temporary file is held by
//! a guard that deletes it on every exit path — Python removes it
//! only after a successful load, leaking it on corrupt downloads —
//! and failures return a typed [`PdfError`] instead of falling
//! through to an implicit `None`. The [`ScrapeAdapter`] impl maps
//! those failures to the shared empty pair, matching the dispatch
//! boundary in Python. `scrape_skills.scrape_pdf_with_pymupdf`
//! returns `str(doc)` (the repr of the document list); the browser
//! forwarder uses this module's joined page text instead.

use std::fmt;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;

use super::{ScrapeAdapter, ScrapeError, ScrapedContent};

/// Download timeout from `requests.get(pdf_url, timeout=5, stream=True)`.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);

/// Failures from PDF download or extraction. At the
/// [`ScrapeAdapter`] boundary every variant maps to
/// [`ScrapedContent::empty`]; the typed form exists so callers and
/// tests can observe the failure (and its cleanup) directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PdfError {
    /// The download exceeded the configured timeout.
    Timeout {
        /// Resolved URL that was being downloaded.
        url: String,
        /// Timeout that elapsed.
        timeout: Duration,
    },
    /// The server answered with a non-success status (Python's
    /// `response.raise_for_status()`).
    Http {
        /// Resolved URL that was requested.
        url: String,
        /// HTTP status code, when available.
        status: Option<u16>,
        /// Response body snippet or transport error text.
        message: String,
    },
    /// The bytes are not a readable PDF (corrupt download, truncated
    /// file, or a loader failure).
    InvalidPdf {
        /// Source the bytes came from: URL or local path.
        source: String,
        /// Underlying parser message.
        message: String,
    },
    /// Local filesystem failure (temp file, fixture path reads).
    Io { message: String },
}

impl fmt::Display for PdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // Python prints "Download timed out. Please check the link : {link}".
            PdfError::Timeout { url, timeout } => write!(
                f,
                "Download timed out after {}s. Please check the link : {url}",
                timeout.as_secs_f64()
            ),
            PdfError::Http {
                url,
                status: Some(status),
                message,
            } => write!(f, "HTTP {status} downloading {url}: {message}"),
            PdfError::Http { url, message, .. } => {
                write!(f, "Error downloading {url}: {message}")
            }
            PdfError::InvalidPdf { source, message } => {
                write!(f, "Error loading PDF : {source} {message}")
            }
            PdfError::Io { message } => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for PdfError {}

/// Byte source for remote PDFs. The default impl uses reqwest;
/// tests inject fakes to simulate slow or failing downloads without
/// a network.
#[async_trait]
pub trait PdfByteFetcher: Send + Sync + 'static {
    /// Fetch the full response body for `url`.
    async fn fetch(&self, url: &str) -> Result<Vec<u8>, PdfError>;
}

/// Default [`PdfByteFetcher`] over a reqwest client. Non-success
/// statuses are errors, matching `raise_for_status()`; the caller
/// bounds the wait with its timeout.
#[derive(Debug, Clone)]
pub struct ReqwestPdfFetcher {
    client: reqwest::Client,
}

impl Default for ReqwestPdfFetcher {
    fn default() -> Self {
        Self::new()
    }
}

impl ReqwestPdfFetcher {
    /// Fetcher with a default reqwest client.
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::new(),
        }
    }

    /// Fetcher over a caller-supplied client (for example one built
    /// by [`super::http_client`] with the shared User-Agent).
    pub fn with_client(client: reqwest::Client) -> Self {
        Self { client }
    }
}

#[async_trait]
impl PdfByteFetcher for ReqwestPdfFetcher {
    async fn fetch(&self, url: &str) -> Result<Vec<u8>, PdfError> {
        let response = self.client.get(url).send().await.map_err(|error| {
            let status = error.status().map(|code| code.as_u16());
            PdfError::Http {
                url: url.to_string(),
                status,
                message: error.to_string(),
            }
        })?;
        let status = response.status();
        if !status.is_success() {
            return Err(PdfError::Http {
                url: url.to_string(),
                status: Some(status.as_u16()),
                message: format!("server answered {status}"),
            });
        }
        response
            .bytes()
            .await
            .map(|bytes| bytes.to_vec())
            .map_err(|error| PdfError::Http {
                url: url.to_string(),
                status: None,
                message: error.to_string(),
            })
    }
}

/// Whether `link` is a URL, mirroring `PyMuPDFScraper.is_url`:
/// `urllib.parse.urlparse` must yield both a scheme and a network
/// location. Local paths and scheme-relative strings are files.
pub fn is_url(link: &str) -> bool {
    let Some((scheme, rest)) = link.split_once("://") else {
        return false;
    };
    if scheme.is_empty()
        || !scheme.as_bytes()[0].is_ascii_alphabetic()
        || !scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        return false;
    }
    let netloc_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    !rest[..netloc_end].is_empty()
}

/// Rewrite a GitHub blob PDF link to its raw URL, mirroring the
/// `pymupdf.py` download branch: only when the link contains
/// `github.com`, contains `/blob/`, and ends with `.pdf`. Both
/// replacements are global, as Python's `str.replace` does. (The
/// `.pdf`-independent rewrite used for ordinary pages lives in
/// [`super::route::handle_github_link`].)
pub fn resolve_pdf_url(link: &str) -> String {
    if link.contains("github.com") && link.contains("/blob/") && link.ends_with(".pdf") {
        link.replace("github.com", "raw.githubusercontent.com")
            .replace("/blob/", "/")
    } else {
        link.to_string()
    }
}

/// Extract ordered page text from PDF `bytes`, joining pages with
/// `\n` exactly as `"\n".join(page.page_content for page in doc)`.
pub fn extract_pdf_text(bytes: &[u8]) -> Result<String, PdfError> {
    extract_pdf_text_from_source(bytes, "bytes")
}

/// Extract ordered page text from a local PDF file.
pub fn extract_pdf_text_from_path(path: &Path) -> Result<String, PdfError> {
    let bytes = std::fs::read(path).map_err(|error| PdfError::Io {
        message: format!("reading {}: {error}", path.display()),
    })?;
    extract_pdf_text_from_source(&bytes, &path.display().to_string())
}

fn extract_pdf_text_from_source(bytes: &[u8], source: &str) -> Result<String, PdfError> {
    let invalid = |message: String| PdfError::InvalidPdf {
        source: source.to_string(),
        message,
    };
    let document = lopdf::Document::load_mem(bytes).map_err(|e| invalid(e.to_string()))?;
    let mut page_texts = Vec::new();
    // get_pages is ordered by page number; extract_text takes page numbers.
    for page_number in document.get_pages().keys() {
        let text = document
            .extract_text(&[*page_number])
            .map_err(|e| invalid(e.to_string()))?;
        page_texts.push(text);
    }
    Ok(page_texts.join("\n"))
}

/// PDF adapter mirroring `PyMuPDFScraper` behind the shared
/// [`ScrapeAdapter`] seam. One instance serves any link: URLs are
/// downloaded (bounded by `timeout`) and extracted from a temporary
/// file that is always removed; local paths are read directly.
#[derive(Clone)]
pub struct PdfScraper {
    timeout: Duration,
    fetcher: Arc<dyn PdfByteFetcher>,
    temp_dir: PathBuf,
}

impl Default for PdfScraper {
    fn default() -> Self {
        Self::new()
    }
}

impl PdfScraper {
    /// Adapter with the baseline 5s download timeout, a reqwest
    /// fetcher, and the process temp directory.
    pub fn new() -> Self {
        Self {
            timeout: DEFAULT_TIMEOUT,
            fetcher: Arc::new(ReqwestPdfFetcher::new()),
            temp_dir: std::env::temp_dir(),
        }
    }

    /// Use a custom byte fetcher (tests, alternate transports).
    pub fn with_fetcher(mut self, fetcher: Arc<dyn PdfByteFetcher>) -> Self {
        self.fetcher = fetcher;
        self
    }

    /// Bound each download by `timeout` (baseline: 5 seconds).
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Write download temp files under `temp_dir` instead of the
    /// process temp directory.
    pub fn with_temp_dir(mut self, temp_dir: impl Into<PathBuf>) -> Self {
        self.temp_dir = temp_dir.into();
        self
    }

    /// Scrape one link with typed errors. Python's `scrape()`
    /// returns `(text, "")` on success and `None` on failure; this
    /// keeps the success pair and types the failure.
    pub async fn scrape_link(&self, link: &str) -> Result<ScrapedContent, PdfError> {
        if is_url(link) {
            let url = resolve_pdf_url(link);
            let bytes = tokio::time::timeout(self.timeout, self.fetcher.fetch(&url))
                .await
                .map_err(|_| PdfError::Timeout {
                    url: url.clone(),
                    timeout: self.timeout,
                })??;
            self.extract_downloaded(&url, &bytes)
        } else {
            let text =
                extract_pdf_text_from_path(Path::new(link)).map_err(|error| match error {
                    PdfError::InvalidPdf { message, .. } => PdfError::InvalidPdf {
                        source: link.to_string(),
                        message,
                    },
                    other => other,
                })?;
            Ok(ScrapedContent::new(text, ""))
        }
    }

    /// Mirror of the Python temp-file flow: bytes land in a
    /// `.pdf` temp file and are extracted from that path. The
    /// `NamedTempFile` guard deletes the file on drop, covering
    /// success, corrupt-PDF, and write-failure exits alike.
    fn extract_downloaded(&self, url: &str, bytes: &[u8]) -> Result<ScrapedContent, PdfError> {
        let mut temp_file = tempfile::Builder::new()
            .prefix("ii-researcher-")
            .suffix(".pdf")
            .tempfile_in(&self.temp_dir)
            .map_err(|error| PdfError::Io {
                message: format!("creating temp PDF for {url}: {error}"),
            })?;
        temp_file.write_all(bytes).map_err(|error| PdfError::Io {
            message: format!("writing temp PDF for {url}: {error}"),
        })?;
        temp_file.flush().map_err(|error| PdfError::Io {
            message: format!("writing temp PDF for {url}: {error}"),
        })?;
        let text = extract_pdf_text_from_path(temp_file.path()).map_err(|error| match error {
            PdfError::InvalidPdf { message, .. } => PdfError::InvalidPdf {
                source: url.to_string(),
                message,
            },
            other => other,
        })?;
        Ok(ScrapedContent::new(text, ""))
    }
}

#[async_trait]
impl ScrapeAdapter for PdfScraper {
    fn name(&self) -> &'static str {
        "PyMuPDFScraper"
    }

    async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
        Ok(match self.scrape_link(url).await {
            Ok(content) => content,
            Err(_) => ScrapedContent::empty(),
        })
    }
}

/// Extract ordered text from a remote PDF, mirroring
/// `scrape_pdf_with_pymupdf(url)` in `scrape_skills.py` (which the
/// browser adapter calls for `.pdf` pages). Python returns
/// `str(doc)`; this returns the joined page text, as in
/// `pymupdf.py`'s main path.
pub async fn extract_pdf_text_from_url(url: &str) -> Result<String, PdfError> {
    PdfScraper::new()
        .scrape_link(url)
        .await
        .map(|content| content.content)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::scrape::StubServer;

    /// Minimal valid PDF with one Helvetica text line per page,
    /// built with correct xref offsets. The same construction was
    /// verified against PyMuPDF (`get_text` per page, joined by
    /// `\n`): `'Alpha page one text\n\nBeta page two text\n'`.
    pub(crate) fn build_pdf(pages: &[&str]) -> Vec<u8> {
        fn esc(text: &str) -> String {
            text.replace('\\', "\\\\")
                .replace('(', "\\(")
                .replace(')', "\\)")
        }
        let font_obj = 3 + pages.len() * 2;
        let mut objs: Vec<Vec<u8>> = vec![b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()];
        let kids: Vec<String> = (0..pages.len())
            .map(|i| format!("{} 0 R", 3 + i * 2))
            .collect();
        objs.push(
            format!(
                "<< /Type /Pages /Kids [{}] /Count {} >>",
                kids.join(" "),
                pages.len()
            )
            .into_bytes(),
        );
        for (index, text) in pages.iter().enumerate() {
            let page_obj = 3 + index * 2;
            objs.push(
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
                     /Resources << /Font << /F1 {} 0 R >> >> >>",
                    page_obj + 1,
                    font_obj
                )
                .into_bytes(),
            );
            let stream = format!("BT /F1 24 Tf 72 720 Td ({}) Tj ET", esc(text));
            objs.push(
                format!(
                    "<< /Length {} >>\nstream\n{}\nendstream",
                    stream.len(),
                    stream
                )
                .into_bytes(),
            );
        }
        objs.push(
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        );
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (index, body) in objs.iter().enumerate() {
            offsets.push(out.len());
            out.extend(format!("{} 0 obj\n", index + 1).into_bytes());
            out.extend_from_slice(body);
            out.extend(b"\nendobj\n");
        }
        let xref = out.len();
        let count = objs.len() + 1;
        out.extend(format!("xref\n0 {count}\n0000000000 65535 f \n").into_bytes());
        for offset in offsets {
            out.extend(format!("{offset:010} 00000 n \n").into_bytes());
        }
        out.extend(
            format!("trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
                .into_bytes(),
        );
        out
    }

    fn two_page_fixture() -> Vec<u8> {
        build_pdf(&["Alpha page one text", "Beta page two text"])
    }

    fn fresh_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ii-pdf-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn dir_is_empty(dir: &Path) -> bool {
        std::fs::read_dir(dir)
            .expect("read temp dir")
            .next()
            .is_none()
    }

    struct FixedFetcher(Vec<u8>);
    #[async_trait]
    impl PdfByteFetcher for FixedFetcher {
        async fn fetch(&self, _url: &str) -> Result<Vec<u8>, PdfError> {
            Ok(self.0.clone())
        }
    }

    struct RecordingFetcher {
        seen: Arc<std::sync::Mutex<Vec<String>>>,
        bytes: Vec<u8>,
    }
    #[async_trait]
    impl PdfByteFetcher for RecordingFetcher {
        async fn fetch(&self, url: &str) -> Result<Vec<u8>, PdfError> {
            self.seen.lock().expect("seen").push(url.to_string());
            Ok(self.bytes.clone())
        }
    }

    struct PendingFetcher;
    #[async_trait]
    impl PdfByteFetcher for PendingFetcher {
        async fn fetch(&self, _url: &str) -> Result<Vec<u8>, PdfError> {
            tokio::time::sleep(Duration::from_secs(3600)).await;
            unreachable!("pending fetcher never returns")
        }
    }

    #[test]
    fn is_url_matches_baseline_probe() {
        assert!(is_url("https://example.com/a.pdf"));
        assert!(is_url("http://x/y"));
        assert!(!is_url("/local/path.pdf"));
        assert!(!is_url("example.com/a.pdf"));
        assert!(!is_url("https://"));
        assert!(!is_url("file:///tmp/a.pdf"));
    }

    #[test]
    fn github_blob_pdf_rewrites_to_raw() {
        assert_eq!(
            resolve_pdf_url("https://github.com/org/repo/blob/main/doc.pdf"),
            "https://raw.githubusercontent.com/org/repo/main/doc.pdf"
        );
        // Non-PDF blob links keep the pymupdf.py condition unmet.
        assert_eq!(
            resolve_pdf_url("https://github.com/org/repo/blob/main/readme.md"),
            "https://github.com/org/repo/blob/main/readme.md"
        );
        assert_eq!(
            resolve_pdf_url("https://example.com/blob/doc.pdf"),
            "https://example.com/blob/doc.pdf"
        );
    }

    #[test]
    fn extract_orders_two_pages_from_bytes() {
        let text = extract_pdf_text(&two_page_fixture()).expect("extract");
        let alpha = text.find("Alpha page one text").expect("page one present");
        let beta = text.find("Beta page two text").expect("page two present");
        assert!(alpha < beta, "pages out of order: {text:?}");
        assert_eq!(
            text, "Alpha page one text\n\nBeta page two text\n",
            "{text:?}"
        );
    }

    #[test]
    fn corrupt_bytes_are_invalid_pdf() {
        let error = extract_pdf_text(b"this is not a pdf").unwrap_err();
        assert!(matches!(error, PdfError::InvalidPdf { .. }), "{error:?}");
    }

    #[tokio::test]
    async fn local_file_path_extracts_ordered_text() {
        let dir = fresh_temp_dir("local");
        let path = dir.join("two-page.pdf");
        std::fs::write(&path, two_page_fixture()).expect("write fixture");
        let scraper = PdfScraper::new();
        let content = scraper
            .scrape_link(path.to_str().expect("utf8 path"))
            .await
            .expect("local scrape");
        assert_eq!(
            content.content,
            "Alpha page one text\n\nBeta page two text\n"
        );
        assert_eq!(content.title, "");
        assert_eq!(scraper.name(), "PyMuPDFScraper");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn http_byte_path_extracts_ordered_text() {
        let fixture = String::from_utf8(two_page_fixture()).expect("ascii fixture");
        let server = StubServer::start(1, move |_request| {
            (
                200,
                vec![("Content-Type".to_string(), "application/pdf".to_string())],
                fixture.clone(),
            )
        });
        let dir = fresh_temp_dir("http");
        let scraper = PdfScraper::new().with_temp_dir(dir.clone());
        let content = scraper
            .scrape_link(&server.url("/doc.pdf"))
            .await
            .expect("http scrape");
        assert_eq!(
            content.content,
            "Alpha page one text\n\nBeta page two text\n"
        );
        assert_eq!(content.title, "");
        assert_eq!(server.hit_count(), 1);
        assert!(server.recorded()[0].starts_with("GET /doc.pdf"));
        assert!(dir_is_empty(&dir), "temp PDF not released");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn github_blob_url_is_rewritten_before_fetch() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let scraper = PdfScraper::new().with_fetcher(Arc::new(RecordingFetcher {
            seen: seen.clone(),
            bytes: two_page_fixture(),
        }));
        let content = scraper
            .scrape_link("https://github.com/org/repo/blob/main/doc.pdf")
            .await
            .expect("github scrape");
        assert_eq!(
            content.content,
            "Alpha page one text\n\nBeta page two text\n"
        );
        assert_eq!(
            seen.lock().expect("seen").as_slice(),
            ["https://raw.githubusercontent.com/org/repo/main/doc.pdf"]
        );
    }

    #[tokio::test]
    async fn corrupt_download_releases_temp_file() {
        let dir = fresh_temp_dir("corrupt");
        let scraper = PdfScraper::new()
            .with_temp_dir(dir.clone())
            .with_fetcher(Arc::new(FixedFetcher(b"junk bytes".to_vec())));
        let error = scraper
            .scrape_link("https://example.com/bad.pdf")
            .await
            .unwrap_err();
        assert!(
            matches!(error, PdfError::InvalidPdf { ref source, .. } if source == "https://example.com/bad.pdf"),
            "{error:?}"
        );
        assert!(dir_is_empty(&dir), "temp PDF leaked on corrupt download");
        // The shared seam maps the failure to the empty pair.
        let content = scraper
            .scrape("https://example.com/bad.pdf")
            .await
            .expect("seam");
        assert_eq!(content, ScrapedContent::empty());
        assert!(dir_is_empty(&dir), "temp PDF leaked via seam path");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn timeout_releases_temp_resources() {
        let dir = fresh_temp_dir("timeout");
        let scraper = PdfScraper::new()
            .with_temp_dir(dir.clone())
            .with_timeout(Duration::from_millis(50))
            .with_fetcher(Arc::new(PendingFetcher));
        let error = scraper
            .scrape_link("https://example.com/slow.pdf")
            .await
            .unwrap_err();
        assert!(matches!(error, PdfError::Timeout { .. }), "{error:?}");
        assert!(error.to_string().contains("Download timed out"), "{error}");
        assert!(dir_is_empty(&dir), "temp PDF leaked on timeout");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn http_error_status_is_typed_and_clean() {
        let server = StubServer::start(1, |_request| (500, vec![], "boom".to_string()));
        let dir = fresh_temp_dir("http-error");
        let scraper = PdfScraper::new().with_temp_dir(dir.clone());
        let error = scraper
            .scrape_link(&server.url("/doc.pdf"))
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                PdfError::Http {
                    status: Some(500),
                    ..
                }
            ),
            "{error:?}"
        );
        assert!(dir_is_empty(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
