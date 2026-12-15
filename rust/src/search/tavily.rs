//! Tavily search provider.
//!
//! Port of `SearchClient._search_query_by_tavily`. The request
//! reproduces the wire format of the pinned `tavily-python` 0.5.1
//! client (`uv.lock`), whose `search()` defaults ride along with the
//! three arguments `SearchClient` passes: a JSON POST to `/search`
//! with `Content-Type: application/json` and bearer authorization,
//! body `search_depth: "basic"`, `topic: "general"`, `days: 3`,
//! `include_answer: false`, `include_domains: null`,
//! `exclude_domains: null` and `include_images: false`, sent with a
//! 100-second timeout (`requests.post(..., timeout=100)`). Confirmed
//! against a local stub driven by the actual 0.5.1 wheel. Responses
//! return their `results` in provider order. A missing or empty key
//! (Python's `MissingAPIKeyError`) and any credential or transport
//! failure (Python's `InvalidAPIKeyError` and catch-all) return an
//! empty list. Unlike SerpAPI, Python applies no client-side cap
//! here; the limit is carried by the request.

use std::time::Duration;

use reqwest::Client;
use serde_json::Value;

use super::SearchResult;

/// Per-request timeout matching tavily-python 0.5.1's
/// `requests.post(..., timeout=100)`.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(100);

/// Search Tavily for `query`, returning mapped results in provider
/// order, or an empty list when the key is missing/empty or the
/// provider fails.
pub async fn search(
    query: &str,
    max_results: usize,
    http: &Client,
    api_key: Option<&str>,
    base_url: &str,
) -> Vec<SearchResult> {
    search_checked(query, max_results, http, api_key, base_url)
        .await
        .unwrap_or_default()
}

pub(super) async fn search_checked(
    query: &str,
    max_results: usize,
    http: &Client,
    api_key: Option<&str>,
    base_url: &str,
) -> Option<Vec<SearchResult>> {
    let api_key = api_key.filter(|key| !key.is_empty())?;
    // Body in tavily-python 0.5.1's `_search` insertion order,
    // including its defaults and explicit nulls.
    let mut fields = serde_json::Map::new();
    fields.insert("query".to_string(), serde_json::json!(query));
    fields.insert("search_depth".to_string(), serde_json::json!("basic"));
    fields.insert("topic".to_string(), serde_json::json!("general"));
    fields.insert("days".to_string(), serde_json::json!(3));
    fields.insert("include_answer".to_string(), serde_json::json!(false));
    fields.insert("include_raw_content".to_string(), serde_json::json!(true));
    fields.insert("max_results".to_string(), serde_json::json!(max_results));
    fields.insert("include_domains".to_string(), Value::Null);
    fields.insert("exclude_domains".to_string(), Value::Null);
    fields.insert("include_images".to_string(), serde_json::json!(false));
    let body = Value::Object(fields);
    let response = match http
        .post(base_url)
        .bearer_auth(api_key)
        .timeout(REQUEST_TIMEOUT)
        .json(&body)
        .send()
        .await
    {
        Ok(response) => response,
        Err(_) => return None,
    };
    if response.status().as_u16() != 200 {
        return None;
    }
    let body: Value = match response.json().await {
        Ok(body) => body,
        Err(_) => return None,
    };
    let results = body.get("results").and_then(Value::as_array)?;
    Some(
        results
            .iter()
            .map(|result| {
                SearchResult::new(
                    result.get("title").and_then(Value::as_str).unwrap_or(""),
                    result.get("url").and_then(Value::as_str).unwrap_or(""),
                    result.get("content").and_then(Value::as_str).unwrap_or(""),
                )
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::super::test_support::StubServer;
    use super::*;

    #[tokio::test]
    async fn captures_request_and_returns_results_in_provider_order() {
        let stub = StubServer::start(
            200,
            r#"{"results":[{"title":"Test1","url":"http://test1.com","content":"Content 1"},{"title":"Test2","url":"http://test2.com","content":"Content 2"}]}"#,
        )
        .await;
        let results = search(
            "test query",
            3,
            &Client::new(),
            Some("test-tavily-key"),
            &stub.base_url,
        )
        .await;
        assert_eq!(
            results,
            vec![
                SearchResult::new("Test1", "http://test1.com", "Content 1"),
                SearchResult::new("Test2", "http://test2.com", "Content 2"),
            ]
        );
        let captured = stub.captured();
        assert_eq!(captured.len(), 1);
        let raw = &captured[0];
        assert!(raw.starts_with("POST "), "expected POST: {raw}");
        assert!(
            raw.to_lowercase()
                .contains("authorization: bearer test-tavily-key"),
            "bearer auth missing: {raw}"
        );
        let body: Value = serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        // Exact tavily-python 0.5.1 wire body (captured from the
        // pinned wheel against a local stub): the three explicit
        // arguments plus the client's defaults and nulls.
        assert_eq!(body["query"], "test query");
        assert_eq!(body["search_depth"], "basic");
        assert_eq!(body["topic"], "general");
        assert_eq!(body["days"], 3);
        assert_eq!(body["include_answer"], false);
        assert_eq!(body["include_raw_content"], true);
        assert_eq!(body["max_results"], 3);
        assert_eq!(body["include_domains"], Value::Null);
        assert_eq!(body["exclude_domains"], Value::Null);
        assert_eq!(body["include_images"], false);
        assert_eq!(body.as_object().unwrap().len(), 10);
        assert_eq!(REQUEST_TIMEOUT, Duration::from_secs(100));
        stub.stop();
    }

    #[tokio::test]
    async fn missing_or_empty_key_returns_empty_without_request() {
        let stub = StubServer::start(200, r#"{"results":[]}"#).await;
        assert_eq!(
            search("q", 10, &Client::new(), None, &stub.base_url).await,
            vec![]
        );
        assert_eq!(
            search("q", 10, &Client::new(), Some(""), &stub.base_url).await,
            vec![]
        );
        assert_eq!(stub.hits(), 0);
        stub.stop();
    }

    #[tokio::test]
    async fn credential_and_upstream_failures_return_empty() {
        let unauthorized = StubServer::start(401, r#"{"detail":"Unauthorized"}"#).await;
        assert_eq!(
            search(
                "q",
                10,
                &Client::new(),
                Some("invalid-key"),
                &unauthorized.base_url,
            )
            .await,
            vec![]
        );
        unauthorized.stop();

        let malformed = StubServer::start(200, "not json").await;
        assert_eq!(
            search("q", 10, &Client::new(), Some("k"), &malformed.base_url).await,
            vec![]
        );
        malformed.stop();

        let refused = search(
            "q",
            10,
            &Client::new(),
            Some("k"),
            "http://127.0.0.1:1/search",
        )
        .await;
        assert_eq!(refused, vec![]);
    }
}
