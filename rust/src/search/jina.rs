//! Jina search provider.
//!
//! Port of `SearchClient._search_query_by_jina`: a GET carrying `q`
//! and `num` query parameters with `Authorization: Bearer`,
//! `X-Respond-With: no-content` and `Accept: application/json`
//! headers, mapping each item's `description` to `content`. A missing
//! or empty key returns an empty list without a request, as do a
//! non-200 status, a malformed body, or a missing/non-list `data`
//! field (Python's broad `except` boundary).

use reqwest::Client;
use serde_json::Value;

use super::SearchResult;

/// Search Jina for `query`, returning mapped results in provider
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
    let mut url = reqwest::Url::parse(base_url).ok()?;
    {
        let num = max_results.to_string();
        let mut pairs = url.query_pairs_mut();
        pairs.append_pair("q", query).append_pair("num", &num);
    }
    let response = match http
        .get(url)
        .bearer_auth(api_key)
        .header("X-Respond-With", "no-content")
        .header("Accept", "application/json")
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
    let data = body.get("data").and_then(Value::as_array)?;
    let mut mapped = Vec::new();
    for result in data {
        let result = result.as_object()?;
        mapped.push(SearchResult::new(
            result.get("title").and_then(Value::as_str).unwrap_or(""),
            result.get("url").and_then(Value::as_str).unwrap_or(""),
            result
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or(""),
        ));
    }
    Some(mapped)
}

#[cfg(test)]
mod tests {
    use super::super::test_support::StubServer;
    use super::*;

    #[tokio::test]
    async fn captures_params_and_headers_and_maps_description() {
        let stub = StubServer::start(
            200,
            r#"{"data":[{"title":"Test1","url":"http://test1.com","description":"Content 1"},{"title":"Test2","url":"http://test2.com","description":"Content 2"}]}"#,
        )
        .await;
        let base = format!("{}/", stub.base_url);
        let results = search(
            "test query",
            3,
            &Client::new(),
            Some("test-jina-key"),
            &base,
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
        let request_line = raw.lines().next().unwrap();
        assert!(
            request_line.contains("q=test+query"),
            "q param missing: {request_line}"
        );
        assert!(
            request_line.contains("num=3"),
            "num param missing: {request_line}"
        );
        let lower = raw.to_lowercase();
        assert!(
            lower.contains("authorization: bearer test-jina-key"),
            "bearer auth missing: {raw}"
        );
        assert!(
            lower.contains("x-respond-with: no-content"),
            "no-content header missing: {raw}"
        );
        assert!(
            lower.contains("accept: application/json"),
            "accept header missing: {raw}"
        );
        stub.stop();
    }

    #[tokio::test]
    async fn missing_or_empty_credentials_return_empty_without_request() {
        let stub = StubServer::start(200, r#"{"data":[]}"#).await;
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
    async fn bad_responses_return_empty() {
        let server_error = StubServer::start(500, "boom").await;
        assert_eq!(
            search("q", 10, &Client::new(), Some("k"), &server_error.base_url).await,
            vec![]
        );
        server_error.stop();

        let no_data = StubServer::start(200, r#"{"results":[]}"#).await;
        assert_eq!(
            search("q", 10, &Client::new(), Some("k"), &no_data.base_url).await,
            vec![]
        );
        no_data.stop();

        let null_data = StubServer::start(200, r#"{"data":null}"#).await;
        assert_eq!(
            search("q", 10, &Client::new(), Some("k"), &null_data.base_url).await,
            vec![]
        );
        null_data.stop();

        let malformed = StubServer::start(200, "not json").await;
        assert_eq!(
            search("q", 10, &Client::new(), Some("k"), &malformed.base_url).await,
            vec![]
        );
        malformed.stop();

        // Missing description maps to empty content, like Python's .get default.
        let sparse =
            StubServer::start(200, r#"{"data":[{"title":"Only","url":"http://only"}]}"#).await;
        assert_eq!(
            search("q", 10, &Client::new(), Some("k"), &sparse.base_url).await,
            vec![SearchResult::new("Only", "http://only", "")]
        );
        sparse.stop();
    }
}
