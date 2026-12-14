//! Plain-HTML adapter ported from
//! `ii_researcher/tool_clients/scraper/beautiful_soup/beautiful_soup.py`
//! (`BeautifulSoupScraper`).
//!
//! Python fetches the page with a 4-second timeout, parses the body
//! with BeautifulSoup/`lxml` regardless of HTTP status (only
//! transport failures raise), cleans the soup, and returns
//! `(get_text, title)`; any exception becomes `("", "")`. The Rust
//! adapter mirrors that: the shared reqwest client sends the GET,
//! the body is decoded with the Content-Type charset (Python's
//! `from_encoding=response.encoding`) and parsed with
//! [`super::html`], and failures map to [`ScrapedContent::empty`].

use std::time::Duration;

use reqwest::Client;

use super::{
    decode_html, http_client, ScrapeAdapter, ScrapeError, ScrapedContent, DEFAULT_USER_AGENT,
};

/// Direct-GET HTML scraper (the `"bs"` provider).
#[derive(Debug, Clone)]
pub struct HttpHtmlScraper {
    client: Client,
}

impl HttpHtmlScraper {
    pub fn new(client: Client) -> Self {
        Self { client }
    }

    /// Scraper with a fresh client carrying the default user agent.
    pub fn with_default_client() -> Self {
        Self::new(http_client(DEFAULT_USER_AGENT).unwrap_or_else(|_| Client::new()))
    }
}

#[async_trait::async_trait]
impl ScrapeAdapter for HttpHtmlScraper {
    fn name(&self) -> &'static str {
        "BeautifulSoupScraper"
    }

    async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
        let response = match self
            .client
            .get(url)
            .timeout(Duration::from_secs(4))
            .send()
            .await
        {
            Ok(response) => response,
            Err(_) => return Ok(ScrapedContent::empty()),
        };
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let bytes = match response.bytes().await {
            Ok(bytes) => bytes,
            Err(_) => return Ok(ScrapedContent::empty()),
        };
        // Python decodes with `from_encoding=response.encoding`
        // (the Content-Type charset); mirror that instead of
        // assuming UTF-8.
        let html = decode_html(&bytes, content_type.as_deref());
        let extracted = super::html::extract_html(&html);
        Ok(ScrapedContent::new(extracted.text, extracted.title))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrape::StubServer;

    #[tokio::test]
    async fn fetches_and_extracts_readable_text() {
        let server = StubServer::start(1, |_| {
            (
                200,
                vec![("Content-Type".into(), "text/html".into())],
                "<html><head><title>Stub Title</title></head><body>\
                 <nav>Skip me</nav><article><p>Readable body text here.</p></article>\
                 </body></html>"
                    .to_string(),
            )
        });
        let scraper = HttpHtmlScraper::new(reqwest::Client::new());
        let out = scraper
            .scrape(&server.url("/page"))
            .await
            .expect("scrape ok");
        assert_eq!(out.title, "Stub Title");
        assert_eq!(out.content, "Stub Title\nReadable body text here.");
    }

    #[tokio::test]
    async fn partial_markup_still_extracts() {
        let server = StubServer::start(1, |_| {
            (
                200,
                vec![],
                "<html><head><title>Partial</title><body><div><p>Unclosed paragraph".to_string(),
            )
        });
        let scraper = HttpHtmlScraper::new(reqwest::Client::new());
        let out = scraper.scrape(&server.url("/")).await.expect("scrape ok");
        assert_eq!(out.title, "Partial");
        assert!(
            out.content.contains("Unclosed paragraph"),
            "{}",
            out.content
        );
    }

    #[tokio::test]
    async fn http_failure_returns_empty_pair() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        drop(listener);
        let scraper = HttpHtmlScraper::new(reqwest::Client::new());
        let out = scraper
            .scrape(&format!("http://{addr}/page"))
            .await
            .expect("failure is empty pair, not error");
        assert_eq!(out, ScrapedContent::empty());
    }

    #[tokio::test]
    async fn error_status_body_is_still_parsed_like_python() {
        // requests.get does not raise on HTTP error status, and
        // BeautifulSoupScraper never checks the status code.
        let server = StubServer::start(1, |_| {
            (
                404,
                vec![],
                "<html><head><title>Not Found</title></head><body><p>Missing page body</p>"
                    .to_string(),
            )
        });
        let scraper = HttpHtmlScraper::new(reqwest::Client::new());
        let out = scraper
            .scrape(&server.url("/gone"))
            .await
            .expect("scrape ok");
        assert_eq!(out.title, "Not Found");
        assert!(out.content.contains("Missing page body"));
    }

    #[tokio::test]
    async fn iso_8859_1_charset_is_honored() {
        // Body bytes are ISO-8859-1 (invalid UTF-8); Python decodes
        // them via from_encoding=response.encoding.
        let server = StubServer::start_bytes(1, |_| {
            (
                200,
                vec![(
                    "Content-Type".into(),
                    "text/html; charset=ISO-8859-1".into(),
                )],
                b"<html><head><title>Caf\xe9 R\xe9sum\xe9</title></head><body><p>Caf\xe9 r\xe9sum\xe9 p\xeacher</p></body></html>"
                    .to_vec(),
            )
        });
        let scraper = HttpHtmlScraper::new(reqwest::Client::new());
        let out = scraper.scrape(&server.url("/")).await.expect("scrape ok");
        assert_eq!(out.title, "Café Résumé");
        assert!(out.content.contains("Café résumé"), "{}", out.content);
    }
}
