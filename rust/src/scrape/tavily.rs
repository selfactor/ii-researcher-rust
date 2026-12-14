//! Tavily Extract adapter ported from
//! `ii_researcher/tool_clients/scraper/tavily_extract/tavily_extract.py`
//! (`TavilyExtract`).
//!
//! Python builds a `TavilyClient` from `TAVILY_API_KEY` (raising
//! `Exception("Tavily API key not found. Please set the
//! TAVILY_API_KEY environment variable.")` when unset), calls
//! `extract(urls=link)`, returns `("", "")` when `failed_results` is
//! non-empty, otherwise takes `results[0].raw_content` and fetches
//! the page again with plain requests (4s timeout) only to read its
//! `<title>`. The Rust adapter keeps that two-request shape and the
//! pinned tavily-python 0.5.1 request exactly: the extract POST body
//! is `{"urls": <link string>}` (the SDK receives the single link
//! string, not a list), authorization is the bearer header only, and
//! the timeout is 100 seconds. The title GET response is decoded
//! with its Content-Type charset, like Python's
//! `from_encoding=response.encoding`. Any failure after the key
//! check maps to the empty pair; a missing key maps to
//! [`ScrapeError::MissingApiKey`] with Python's exact message.

use std::time::Duration;

use reqwest::Client;
use serde_json::Value;

use super::{decode_html, env_key, missing_key_error, ScrapeAdapter, ScrapeError, ScrapedContent};

/// Default Tavily API base; extraction POSTs to `{base}/extract`.
pub const DEFAULT_BASE_URL: &str = "https://api.tavily.com";

/// Tavily Extract adapter (the `"tavily_extract"` provider).
#[derive(Debug, Clone)]
pub struct TavilyExtractScraper {
    client: Client,
    api_key: Option<String>,
    base_url: String,
}

impl TavilyExtractScraper {
    /// Adapter with the `TAVILY_API_KEY` environment key, matching
    /// Python's construction-time key lookup.
    pub fn new(client: Client) -> Self {
        Self::with_api_key(client, env_key("TAVILY_API_KEY"))
    }

    pub fn with_api_key(client: Client, api_key: Option<String>) -> Self {
        Self::with_endpoint(client, api_key, DEFAULT_BASE_URL.to_string())
    }

    pub fn with_endpoint(client: Client, api_key: Option<String>, base_url: String) -> Self {
        Self {
            client,
            api_key: api_key.filter(|key| !key.is_empty()),
            base_url,
        }
    }
}

#[async_trait::async_trait]
impl ScrapeAdapter for TavilyExtractScraper {
    fn name(&self) -> &'static str {
        "TavilyExtract"
    }

    async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
        let Some(api_key) = self.api_key.as_deref() else {
            return Err(missing_key_error("Tavily", "TAVILY_API_KEY"));
        };
        let endpoint = format!("{}/extract", self.base_url.trim_end_matches('/'));
        // tavily-python 0.5.1 `_extract`: data = {"urls": urls} with
        // urls passed through as the single link string, bearer-only
        // auth headers, timeout=100.
        let payload = serde_json::json!({
            "urls": url,
        });
        let response = match self
            .client
            .post(&endpoint)
            .bearer_auth(api_key)
            .timeout(Duration::from_secs(100))
            .json(&payload)
            .send()
            .await
        {
            Ok(response) => response,
            Err(_) => return Ok(ScrapedContent::empty()),
        };
        if response.status().as_u16() != 200 {
            return Ok(ScrapedContent::empty());
        }
        let body: Value = match response.json().await {
            Ok(body) => body,
            Err(_) => return Ok(ScrapedContent::empty()),
        };
        let failed = body
            .get("failed_results")
            .and_then(Value::as_array)
            .is_some_and(|results| !results.is_empty());
        if failed {
            return Ok(ScrapedContent::empty());
        }
        let Some(content) = body
            .get("results")
            .and_then(Value::as_array)
            .and_then(|results| results.first())
            .and_then(|result| result.get("raw_content"))
            .and_then(Value::as_str)
            .map(str::to_string)
        else {
            return Ok(ScrapedContent::empty());
        };
        // Python reads the title from a second plain GET of the page.
        let title_response = match self
            .client
            .get(url)
            .timeout(Duration::from_secs(4))
            .send()
            .await
        {
            Ok(response) => response,
            Err(_) => return Ok(ScrapedContent::empty()),
        };
        let content_type = title_response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let bytes = match title_response.bytes().await {
            Ok(bytes) => bytes,
            Err(_) => return Ok(ScrapedContent::empty()),
        };
        let html = decode_html(&bytes, content_type.as_deref());
        let title = super::html::extract_title(&html);
        Ok(ScrapedContent::new(content, title))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrape::StubServer;

    #[tokio::test]
    async fn maps_extract_response_and_fetches_title() {
        let server = StubServer::start(2, |request| {
            if request.starts_with("POST /extract") {
                (
                    200,
                    vec![("Content-Type".into(), "application/json".into())],
                    r#"{"results":[{"url":"https://example.com/page","raw_content":"Extracted raw content here.","title":"Ignored Title"}],"failed_results":[],"response_time":0.5}"#
                        .to_string(),
                )
            } else {
                (
                    200,
                    vec![("Content-Type".into(), "text/html".into())],
                    "<html><head><title>Page Title</title></head><body><p>x</p></body></html>"
                        .to_string(),
                )
            }
        });
        let page_url = server.url("/page");
        let scraper = TavilyExtractScraper::with_endpoint(
            reqwest::Client::new(),
            Some("tavily-key".to_string()),
            server.url(""),
        );
        let out = scraper.scrape(&page_url).await.expect("scrape ok");
        assert_eq!(out.content, "Extracted raw content here.");
        assert_eq!(out.title, "Page Title");

        let recorded = server.recorded();
        assert_eq!(recorded.len(), 2);
        assert!(recorded[0].starts_with("POST /extract"), "{}", recorded[0]);
        let body = recorded[0].split("\r\n\r\n").nth(1).unwrap_or("");
        let sent: Value = serde_json::from_str(body).expect("json body");
        // Pinned tavily-python 0.5.1: {"urls": <link string>} with
        // bearer-only authorization (no api_key in the JSON body).
        assert_eq!(sent["urls"], serde_json::json!(page_url));
        assert!(sent.get("api_key").is_none(), "{sent}");
        assert!(
            recorded[0]
                .to_lowercase()
                .contains("authorization: bearer tavily-key"),
            "{}",
            recorded[0]
        );
        assert!(recorded[1].starts_with("GET /page"), "{}", recorded[1]);
    }

    #[tokio::test]
    async fn failed_results_returns_empty_without_title_fetch() {
        let server = StubServer::start(1, |_| {
            (
                200,
                vec![("Content-Type".into(), "application/json".into())],
                r#"{"results":[],"failed_results":[{"url":"https://example.com/page","error":"boom"}]}"#
                    .to_string(),
            )
        });
        let scraper = TavilyExtractScraper::with_endpoint(
            reqwest::Client::new(),
            Some("tavily-key".to_string()),
            server.url(""),
        );
        let out = scraper
            .scrape(&server.url("/page"))
            .await
            .expect("scrape ok");
        assert_eq!(out, ScrapedContent::empty());
        assert_eq!(server.hit_count(), 1);
    }

    #[tokio::test]
    async fn missing_key_errors_with_python_message() {
        let server = StubServer::start(0, |_| (200, vec![], String::new()));
        let scraper =
            TavilyExtractScraper::with_endpoint(reqwest::Client::new(), None, server.url(""));
        let err = scraper
            .scrape("https://example.com/page")
            .await
            .expect_err("missing key");
        assert_eq!(
            err.to_string(),
            "Tavily API key not found. Please set the TAVILY_API_KEY environment variable."
        );
        assert_eq!(server.hit_count(), 0);
    }

    #[tokio::test]
    async fn title_fetch_honors_iso_8859_1_charset() {
        let server = StubServer::start_bytes(2, |request| {
            if request.starts_with("POST /extract") {
                (
                    200,
                    vec![("Content-Type".into(), "application/json".into())],
                    br#"{"results":[{"url":"x","raw_content":"Extracted content"}],"failed_results":[]}"#
                        .to_vec(),
                )
            } else {
                (
                    200,
                    vec![(
                        "Content-Type".into(),
                        "text/html; charset=ISO-8859-1".into(),
                    )],
                    b"<html><head><title>Caf\xe9 R\xe9sum\xe9</title></head><body><p>x</p></body></html>"
                        .to_vec(),
                )
            }
        });
        let scraper = TavilyExtractScraper::with_endpoint(
            reqwest::Client::new(),
            Some("tavily-key".to_string()),
            server.url(""),
        );
        let out = scraper
            .scrape(&server.url("/page"))
            .await
            .expect("scrape ok");
        assert_eq!(out.content, "Extracted content");
        assert_eq!(out.title, "Café Résumé");
    }
}
