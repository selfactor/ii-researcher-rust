//! Special-URL routing ported from `Scraper.get_scraper` and
//! `Scraper.extract_data_from_url` in
//! `ii_researcher/tool_clients/scraper/scraper.py`, `is_pdf_url` in
//! `ii_researcher/tool_clients/scraper/utils.py`, and
//! `ScrapeClient._handle_github_link` in
//! `ii_researcher/tool_clients/scrape_client.py`.
//!
//! Precedence matches Python exactly: a trailing `.pdf` wins first,
//! then a HEAD response with an `application/pdf` content type, then
//! a YouTube URL, then the configured provider key. The configured
//! key is validated against the `SCRAPER_CLASSES` keys only when the
//! fallback branch is reached, so an invalid configured key still
//! routes PDF/YouTube links and raises "Scraper not found." for
//! ordinary pages, as Python does.

use std::sync::OnceLock;
use std::time::Duration;

use regex::Regex;

use super::ScrapeError;

/// One entry of Python's `SCRAPER_CLASSES` mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScraperKind {
    Pdf,
    Bs,
    Browser,
    TavilyExtract,
    Youtube,
    Firecrawl,
    Jina,
}

impl ScraperKind {
    /// Look up a configured provider key exactly as Python's dict
    /// lookup does (case-sensitive). Unknown keys raise
    /// [`ScrapeError::ScraperNotFound`].
    pub fn from_key(key: &str) -> Result<Self, ScrapeError> {
        match key {
            "pdf" => Ok(ScraperKind::Pdf),
            "bs" => Ok(ScraperKind::Bs),
            "browser" => Ok(ScraperKind::Browser),
            "tavily_extract" => Ok(ScraperKind::TavilyExtract),
            "youtube" => Ok(ScraperKind::Youtube),
            "firecrawl" => Ok(ScraperKind::Firecrawl),
            "jina" => Ok(ScraperKind::Jina),
            _ => Err(ScrapeError::ScraperNotFound),
        }
    }

    /// The `SCRAPER_CLASSES` key for this kind.
    pub fn key(&self) -> &'static str {
        match self {
            ScraperKind::Pdf => "pdf",
            ScraperKind::Bs => "bs",
            ScraperKind::Browser => "browser",
            ScraperKind::TavilyExtract => "tavily_extract",
            ScraperKind::Youtube => "youtube",
            ScraperKind::Firecrawl => "firecrawl",
            ScraperKind::Jina => "jina",
        }
    }

    /// The Python scraper class name (`=== Using %s ===` log line).
    pub fn class_name(&self) -> &'static str {
        match self {
            ScraperKind::Pdf => "PyMuPDFScraper",
            ScraperKind::Bs => "BeautifulSoupScraper",
            ScraperKind::Browser => "BrowserScraper",
            ScraperKind::TavilyExtract => "TavilyExtract",
            ScraperKind::Youtube => "YoutubeScraper",
            ScraperKind::Firecrawl => "FirecrawlScraper",
            ScraperKind::Jina => "JinaScraper",
        }
    }
}

/// Workaround for arXiv abstract links: any link containing
/// `arxiv.org/abs` becomes `https://arxiv.org/html/<last segment>`.
pub fn rewrite_arxiv_link(link: &str) -> String {
    if link.contains("arxiv.org/abs") {
        let last = link.rsplit('/').next().unwrap_or("");
        format!("https://arxiv.org/html/{last}")
    } else {
        link.to_string()
    }
}

/// Convert a GitHub blob URL to its raw content URL; any other URL is
/// returned unchanged. Both replacements are global, matching
/// Python's `str.replace`.
pub fn handle_github_link(url: &str) -> String {
    if url.contains("github.com") && url.contains("/blob/") {
        url.replace("github.com", "raw.githubusercontent.com")
            .replace("/blob/", "/")
    } else {
        url.to_string()
    }
}

fn youtube_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(https?://)?(www\.)?(youtube\.com/(watch\?v=|shorts/)|youtu\.be/)[\w-]+")
            .expect("youtube regex")
    })
}

/// Whether `link` matches Python's YouTube URL pattern
/// (case-insensitive, anchored at the start).
pub fn is_youtube_url(link: &str) -> bool {
    youtube_regex().is_match(link)
}

/// Whether a `Content-Type` header value names a PDF, using Python's
/// case-sensitive substring check.
pub fn content_type_is_pdf(content_type: &str) -> bool {
    content_type.contains("application/pdf")
}

/// Probe `url` with a HEAD request (redirects followed, 5s timeout,
/// matching `is_pdf_url`) and report whether the response declares
/// `application/pdf`. Any request error is `false`, as in Python.
pub async fn is_pdf_url(client: &reqwest::Client, url: &str) -> bool {
    match client
        .head(url)
        .timeout(Duration::from_secs(5))
        .send()
        .await
    {
        Ok(response) => response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(content_type_is_pdf),
        Err(_) => false,
    }
}

/// Pure routing decision with the HEAD probe result supplied by the
/// caller: `.pdf` suffix first, then the HEAD verdict, then YouTube,
/// then the configured kind.
pub fn route_kind(link: &str, configured: ScraperKind, head_is_pdf: bool) -> ScraperKind {
    route_kind_for_key(link, configured.key(), head_is_pdf)
        .expect("configured kind key is always valid")
}

/// Routing decision keyed by the raw configured provider name, as
/// Python stores it. The key is only validated on the fallback
/// branch; an unknown key there raises
/// [`ScrapeError::ScraperNotFound`] (`"Scraper not found."`).
pub fn route_kind_for_key(
    link: &str,
    configured_key: &str,
    head_is_pdf: bool,
) -> Result<ScraperKind, ScrapeError> {
    if link.ends_with(".pdf") || head_is_pdf {
        Ok(ScraperKind::Pdf)
    } else if is_youtube_url(link) {
        Ok(ScraperKind::Youtube)
    } else {
        ScraperKind::from_key(configured_key)
    }
}

/// Resolve the scraper kind for `link`, performing the HEAD probe
/// unless the `.pdf` suffix already decided (Python's `elif` chain).
pub async fn resolve_kind(
    client: &reqwest::Client,
    link: &str,
    configured: ScraperKind,
) -> ScraperKind {
    if link.ends_with(".pdf") {
        return ScraperKind::Pdf;
    }
    let head_is_pdf = is_pdf_url(client, link).await;
    route_kind(link, configured, head_is_pdf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrape::StubServer;

    fn closed_port_url() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        drop(listener);
        format!("http://{addr}/document")
    }

    #[test]
    fn from_key_matches_scraper_classes() {
        assert_eq!(ScraperKind::from_key("pdf"), Ok(ScraperKind::Pdf));
        assert_eq!(ScraperKind::from_key("bs"), Ok(ScraperKind::Bs));
        assert_eq!(ScraperKind::from_key("browser"), Ok(ScraperKind::Browser));
        assert_eq!(
            ScraperKind::from_key("tavily_extract"),
            Ok(ScraperKind::TavilyExtract)
        );
        assert_eq!(ScraperKind::from_key("youtube"), Ok(ScraperKind::Youtube));
        assert_eq!(
            ScraperKind::from_key("firecrawl"),
            Ok(ScraperKind::Firecrawl)
        );
        assert_eq!(ScraperKind::from_key("jina"), Ok(ScraperKind::Jina));
        assert_eq!(
            ScraperKind::from_key("invalid_scraper"),
            Err(ScrapeError::ScraperNotFound)
        );
    }

    #[test]
    fn arxiv_abs_rewrites_to_html() {
        assert_eq!(
            rewrite_arxiv_link("https://arxiv.org/abs/1234.5678"),
            "https://arxiv.org/html/1234.5678"
        );
        assert_eq!(
            rewrite_arxiv_link("https://example.com/abs/1234.5678"),
            "https://example.com/abs/1234.5678"
        );
    }

    #[test]
    fn github_blob_rewrites_to_raw() {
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

    #[test]
    fn youtube_url_formats() {
        for url in [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtube.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/shorts/dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ",
            "youtube.com/watch?v=dQw4w9WgXcQ",
        ] {
            assert!(is_youtube_url(url), "{url}");
        }
        for url in [
            "https://example.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/feed",
            "https://vimeo.com/12345",
        ] {
            assert!(!is_youtube_url(url), "{url}");
        }
    }

    #[test]
    fn route_precedence_pdf_then_youtube_then_configured() {
        // ".pdf" suffix beats YouTube and the configured kind.
        assert_eq!(
            route_kind("https://example.com/doc.pdf", ScraperKind::Bs, false),
            ScraperKind::Pdf
        );
        assert_eq!(
            route_kind("https://youtu.be/dQw4w9WgXcQ.pdf", ScraperKind::Bs, false),
            ScraperKind::Pdf
        );
        // HEAD verdict beats YouTube.
        assert_eq!(
            route_kind(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                ScraperKind::Bs,
                true
            ),
            ScraperKind::Pdf
        );
        // YouTube beats the configured kind.
        assert_eq!(
            route_kind(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                ScraperKind::Bs,
                false
            ),
            ScraperKind::Youtube
        );
        // Fallback to each configured kind.
        for kind in [
            ScraperKind::Bs,
            ScraperKind::Browser,
            ScraperKind::TavilyExtract,
            ScraperKind::Firecrawl,
            ScraperKind::Jina,
        ] {
            assert_eq!(
                route_kind("https://example.com/page", kind, false),
                kind,
                "{}",
                kind.key()
            );
        }
    }

    #[test]
    fn invalid_configured_key_raises_only_on_fallback() {
        assert_eq!(
            route_kind_for_key("https://example.com/page", "invalid_scraper", false),
            Err(ScrapeError::ScraperNotFound)
        );
        assert_eq!(
            route_kind_for_key("https://example.com/doc.pdf", "invalid_scraper", false),
            Ok(ScraperKind::Pdf)
        );
    }

    #[test]
    fn content_type_check_matches_python_substring() {
        assert!(content_type_is_pdf("application/pdf"));
        assert!(content_type_is_pdf("application/pdf; charset=binary"));
        assert!(!content_type_is_pdf("text/html"));
    }

    #[tokio::test]
    async fn is_pdf_url_reads_content_type() {
        let server = StubServer::start(2, |request| {
            if request.starts_with("HEAD /doc.pdf") {
                (
                    200,
                    vec![("Content-Type".to_string(), "application/pdf".to_string())],
                    String::new(),
                )
            } else {
                (
                    200,
                    vec![("Content-Type".to_string(), "text/html".to_string())],
                    String::new(),
                )
            }
        });
        let client = reqwest::Client::new();
        assert!(is_pdf_url(&client, &server.url("/doc.pdf")).await);
        assert!(!is_pdf_url(&client, &server.url("/page.html")).await);
    }

    #[tokio::test]
    async fn is_pdf_url_false_on_request_error() {
        let client = reqwest::Client::new();
        assert!(!is_pdf_url(&client, &closed_port_url()).await);
    }

    #[tokio::test]
    async fn resolve_kind_skips_head_for_pdf_suffix() {
        let server = StubServer::start(0, |_| (200, vec![], String::new()));
        let client = reqwest::Client::new();
        assert_eq!(
            resolve_kind(&client, &server.url("/doc.pdf"), ScraperKind::Bs).await,
            ScraperKind::Pdf
        );
        assert_eq!(server.hit_count(), 0);
    }

    #[tokio::test]
    async fn resolve_kind_uses_head_verdict() {
        let server = StubServer::start(1, |_| {
            (
                200,
                vec![("Content-Type".to_string(), "application/pdf".to_string())],
                String::new(),
            )
        });
        let client = reqwest::Client::new();
        assert_eq!(
            resolve_kind(&client, &server.url("/document"), ScraperKind::Bs).await,
            ScraperKind::Pdf
        );
        assert_eq!(server.hit_count(), 1);
    }
}
