//! Jina Reader adapter ported from
//! `ii_researcher/tool_clients/scraper/jina/jina.py` (`JinaScraper`).
//!
//! Python wraps the target as `https://r.jina.ai/{link}` and GETs it
//! with `Accept: application/json`, `Authorization: Bearer
//! $JINA_API_KEY`, `X-Engine: browser` and `X-Return-Format:
//! markdown` headers, returning `(data.content, data.title)` from a
//! 200 JSON response. Every other Python outcome (missing key,
//! non-200, transport error) leaves the `"bs"`-style pair empty via
//! the fallthrough/except paths; in Rust a missing key is a
//! configuration error raised before any request.

use reqwest::Client;
use serde_json::Value;

use super::{env_key, missing_key_error, ScrapeAdapter, ScrapeError, ScrapedContent};

/// Default Jina Reader base (`https://r.jina.ai/{link}` wrapping).
pub const DEFAULT_BASE_URL: &str = "https://r.jina.ai";

/// Jina Reader adapter (the `"jina"` provider).
#[derive(Debug, Clone)]
pub struct JinaScraper {
    client: Client,
    api_key: Option<String>,
    base_url: String,
}

impl JinaScraper {
    /// Adapter with the `JINA_API_KEY` environment key.
    pub fn new(client: Client) -> Self {
        Self::with_api_key(client, env_key("JINA_API_KEY"))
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
impl ScrapeAdapter for JinaScraper {
    fn name(&self) -> &'static str {
        "JinaScraper"
    }

    async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
        let Some(api_key) = self.api_key.as_deref() else {
            return Err(missing_key_error("Jina", "JINA_API_KEY"));
        };
        let request_url = format!("{}/{url}", self.base_url.trim_end_matches('/'));
        let response = match self
            .client
            .get(&request_url)
            .header("Accept", "application/json")
            .bearer_auth(api_key)
            .header("X-Engine", "browser")
            .header("X-Return-Format", "markdown")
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
        let content = data.get("content").and_then(Value::as_str);
        let title = data.get("title").and_then(Value::as_str);
        match (content, title) {
            (Some(content), Some(title)) => {
                Ok(ScrapedContent::new(content.to_string(), title.to_string()))
            }
            _ => Ok(ScrapedContent::empty()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrape::StubServer;

    #[tokio::test]
    async fn wraps_url_sends_headers_and_maps_result() {
        let server = StubServer::start(1, |_| {
            (
                200,
                vec![("Content-Type".into(), "application/json".into())],
                r##"{"code":200,"status":20000,"message":"Success","data":{"title":"Jina Title","content":"# Jina Body\n\nMarkdown content."}}"##
                    .to_string(),
            )
        });
        let scraper = JinaScraper::with_endpoint(
            reqwest::Client::new(),
            Some("jina-key".to_string()),
            server.url(""),
        );
        let out = scraper
            .scrape("https://example.com/page")
            .await
            .expect("scrape ok");
        assert_eq!(out.content, "# Jina Body\n\nMarkdown content.");
        assert_eq!(out.title, "Jina Title");

        let recorded = server.recorded();
        assert_eq!(recorded.len(), 1);
        let request = &recorded[0];
        assert!(
            request.starts_with("GET /https://example.com/page"),
            "{request}"
        );
        let lowered = request.to_lowercase();
        assert!(lowered.contains("accept: application/json"), "{request}");
        assert!(
            lowered.contains("authorization: bearer jina-key"),
            "{request}"
        );
        assert!(lowered.contains("x-engine: browser"), "{request}");
        assert!(lowered.contains("x-return-format: markdown"), "{request}");
    }

    #[tokio::test]
    async fn missing_key_errors_without_request() {
        let server = StubServer::start(0, |_| (200, vec![], String::new()));
        let scraper = JinaScraper::with_endpoint(reqwest::Client::new(), None, server.url(""));
        let err = scraper
            .scrape("https://example.com/page")
            .await
            .expect_err("missing key");
        assert!(matches!(err, ScrapeError::MissingApiKey(_)));
        assert!(err.to_string().contains("JINA_API_KEY"), "{err}");
        assert_eq!(server.hit_count(), 0);
    }

    #[tokio::test]
    async fn upstream_error_returns_empty_pair() {
        let server = StubServer::start(1, |_| (500, vec![], "boom".to_string()));
        let scraper = JinaScraper::with_endpoint(
            reqwest::Client::new(),
            Some("jina-key".to_string()),
            server.url(""),
        );
        let out = scraper
            .scrape("https://example.com/page")
            .await
            .expect("scrape ok");
        assert_eq!(out, ScrapedContent::empty());
    }
}
