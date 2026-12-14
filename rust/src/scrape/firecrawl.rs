//! Firecrawl adapter ported from
//! `ii_researcher/tool_clients/scraper/firecrawl/firecrawl.py`
//! (`FirecrawlScraper`).
//!
//! Python POSTs `{"url", "onlyMainContent": false, "formats":
//! ["markdown"]}` to `https://api.firecrawl.dev/v1/scrape` with a
//! bearer key read from `FIRECRAWL_API_KEY`; a 200 response yields
//! `(data.markdown, data.metadata.title)` and any other status
//! yields `("", "")`. In Rust a missing/empty key is a
//! configuration error raised before any request (Python would have
//! sent `Bearer None` and received an error status, which the
//! public boundary maps to the same empty result).

use reqwest::Client;
use serde_json::Value;

use super::{env_key, missing_key_error, ScrapeAdapter, ScrapeError, ScrapedContent};

/// Default Firecrawl scrape endpoint.
pub const DEFAULT_BASE_URL: &str = "https://api.firecrawl.dev/v1/scrape";

/// Firecrawl markdown extraction adapter (the `"firecrawl"` provider).
#[derive(Debug, Clone)]
pub struct FirecrawlScraper {
    client: Client,
    api_key: Option<String>,
    base_url: String,
}

impl FirecrawlScraper {
    /// Adapter with the `FIRECRAWL_API_KEY` environment key.
    pub fn new(client: Client) -> Self {
        Self::with_api_key(client, env_key("FIRECRAWL_API_KEY"))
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
impl ScrapeAdapter for FirecrawlScraper {
    fn name(&self) -> &'static str {
        "FirecrawlScraper"
    }

    async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
        let Some(api_key) = self.api_key.as_deref() else {
            return Err(missing_key_error("Firecrawl", "FIRECRAWL_API_KEY"));
        };
        let payload = serde_json::json!({
            "url": url,
            "onlyMainContent": false,
            "formats": ["markdown"],
        });
        let response = match self
            .client
            .post(&self.base_url)
            .bearer_auth(api_key)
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
        let Some(data) = body.get("data") else {
            return Ok(ScrapedContent::empty());
        };
        let markdown = data.get("markdown").and_then(Value::as_str).unwrap_or("");
        let title = data
            .get("metadata")
            .and_then(|metadata| metadata.get("title"))
            .and_then(Value::as_str)
            .unwrap_or("");
        Ok(ScrapedContent::new(markdown, title))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrape::StubServer;

    #[tokio::test]
    async fn posts_request_and_maps_markdown_title() {
        let server = StubServer::start(1, |_| {
            (
                200,
                vec![("Content-Type".into(), "application/json".into())],
                r##"{"success":true,"data":{"markdown":"# Hello\n\nBody text.","metadata":{"title":"Doc Title"}}}"##
                    .to_string(),
            )
        });
        let scraper = FirecrawlScraper::with_endpoint(
            reqwest::Client::new(),
            Some("test-key".to_string()),
            server.url("/v1/scrape"),
        );
        let out = scraper
            .scrape("https://example.com/page")
            .await
            .expect("scrape ok");
        assert_eq!(out.content, "# Hello\n\nBody text.");
        assert_eq!(out.title, "Doc Title");

        let recorded = server.recorded();
        assert_eq!(recorded.len(), 1);
        let request = &recorded[0];
        assert!(request.starts_with("POST /v1/scrape"), "{request}");
        assert!(
            request
                .to_lowercase()
                .contains("authorization: bearer test-key"),
            "{request}"
        );
        let body = request.split("\r\n\r\n").nth(1).unwrap_or("");
        let sent: Value = serde_json::from_str(body).expect("json body");
        assert_eq!(sent["url"], "https://example.com/page");
        assert_eq!(sent["onlyMainContent"], false);
        assert_eq!(sent["formats"], serde_json::json!(["markdown"]));
    }

    #[tokio::test]
    async fn missing_key_errors_without_request() {
        let server = StubServer::start(0, |_| (200, vec![], String::new()));
        let scraper =
            FirecrawlScraper::with_endpoint(reqwest::Client::new(), None, server.url("/v1/scrape"));
        let err = scraper
            .scrape("https://example.com/page")
            .await
            .expect_err("missing key");
        assert!(matches!(err, ScrapeError::MissingApiKey(_)));
        assert!(err.to_string().contains("FIRECRAWL_API_KEY"), "{err}");
        assert_eq!(server.hit_count(), 0);
    }

    #[tokio::test]
    async fn unsuccessful_response_returns_empty_pair() {
        let server = StubServer::start(1, |_| {
            (401, vec![], r#"{"error":"unauthorized"}"#.to_string())
        });
        let scraper = FirecrawlScraper::with_endpoint(
            reqwest::Client::new(),
            Some("bad-key".to_string()),
            server.url("/v1/scrape"),
        );
        let out = scraper
            .scrape("https://example.com/page")
            .await
            .expect("scrape ok");
        assert_eq!(out, ScrapedContent::empty());
    }
}
