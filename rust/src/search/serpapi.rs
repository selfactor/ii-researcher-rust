//! SerpAPI search provider.
//!
//! Port of `SearchClient._search_query_by_serp_api`: a GET to the
//! SerpAPI endpoint with `q` and `api_key` query parameters, mapping
//! `organic_results` (`title`/`link`/`snippet`) to
//! `title`/`url`/`content`, capped at `max_results`. Any provider
//! failure (transport error, non-200 status, malformed body, missing
//! `organic_results`, or a result missing a required field) returns an
//! empty list, matching the Python broad `except` boundary.

use reqwest::Client;
use serde_json::Value;

use super::SearchResult;

/// Search SerpAPI for `query`, returning at most `max_results` mapped
/// results in provider order, or an empty list on any failure. The
/// key mirrors Python's `urlencode` of the raw environment value: a
/// missing key (`None`) encodes as `api_key=None`, an explicitly
/// empty key as `api_key=`.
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
    let mut url = reqwest::Url::parse(base_url).ok()?;
    {
        let mut pairs = url.query_pairs_mut();
        pairs
            .append_pair("q", query)
            .append_pair("api_key", api_key.unwrap_or("None"));
    }
    let response = match http.get(url).send().await {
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
    let results = body.get("organic_results").and_then(Value::as_array)?;
    let mut mapped = Vec::new();
    for result in results {
        if mapped.len() >= max_results {
            break;
        }
        let (Some(title), Some(url), Some(snippet)) = (
            result.get("title").and_then(Value::as_str),
            result.get("link").and_then(Value::as_str),
            result.get("snippet").and_then(Value::as_str),
        ) else {
            return None;
        };
        mapped.push(SearchResult::new(title, url, snippet));
    }
    Some(mapped)
}

#[cfg(test)]
mod tests {
    use super::super::test_support::StubServer;
    use super::*;

    #[tokio::test]
    async fn encodes_query_maps_organic_results_and_caps() {
        let stub = StubServer::start(
            200,
            r#"{"organic_results":[{"title":"Test1","link":"http://test1.com","snippet":"Content 1"},{"title":"Test2","link":"http://test2.com","snippet":"Content 2"},{"title":"Test3","link":"http://test3.com","snippet":"Content 3"}]}"#,
        )
        .await;
        let results = search(
            "a b&c",
            2,
            &Client::new(),
            Some("test-serp-key"),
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
        let request_line = captured[0].lines().next().unwrap();
        assert!(
            request_line.contains("q=a+b%26c"),
            "query not form-encoded: {request_line}"
        );
        assert!(
            request_line.contains("api_key=test-serp-key"),
            "api key missing from URL: {request_line}"
        );
        stub.stop();
    }

    #[tokio::test]
    async fn missing_key_encodes_as_none_empty_key_as_empty() {
        // Python: urlencode({"api_key": None}) -> "api_key=None",
        // urlencode({"api_key": ""}) -> "api_key=".
        let stub = StubServer::start(
            200,
            r#"{"organic_results":[{"title":"T","link":"http://t","snippet":"C"}]}"#,
        )
        .await;
        let missing = search("q", 10, &Client::new(), None, &stub.base_url).await;
        assert_eq!(missing, vec![SearchResult::new("T", "http://t", "C")]);
        let empty = search("q", 10, &Client::new(), Some(""), &stub.base_url).await;
        assert_eq!(empty, vec![SearchResult::new("T", "http://t", "C")]);
        let captured = stub.captured();
        assert_eq!(captured.len(), 2);
        let missing_line = captured[0].lines().next().unwrap();
        assert!(
            missing_line.contains("api_key=None"),
            "missing key must encode as None: {missing_line}"
        );
        let empty_line = captured[1].lines().next().unwrap();
        assert!(
            empty_line.contains("api_key= HTTP/1.1"),
            "empty key must encode as empty: {empty_line}"
        );
        assert!(
            !empty_line.contains("api_key=None"),
            "empty key must not encode as None: {empty_line}"
        );
        stub.stop();
    }

    #[tokio::test]
    async fn provider_failure_returns_empty_list() {
        // Transport failure: nothing listens on this port.
        let refused = search(
            "test query",
            10,
            &Client::new(),
            Some("test-serp-key"),
            "http://127.0.0.1:1/search.json",
        )
        .await;
        assert_eq!(refused, vec![]);
    }

    #[tokio::test]
    async fn non_200_missing_results_and_bad_items_return_empty() {
        let server_error = StubServer::start(500, "boom").await;
        assert_eq!(
            search("q", 10, &Client::new(), Some("k"), &server_error.base_url).await,
            vec![]
        );
        server_error.stop();

        let no_organic = StubServer::start(200, r#"{"error":"bad key"}"#).await;
        assert_eq!(
            search("q", 10, &Client::new(), Some("k"), &no_organic.base_url).await,
            vec![]
        );
        no_organic.stop();

        let missing_snippet = StubServer::start(
            200,
            r#"{"organic_results":[{"title":"T","link":"http://t"}]}"#,
        )
        .await;
        assert_eq!(
            search(
                "q",
                10,
                &Client::new(),
                Some("k"),
                &missing_snippet.base_url
            )
            .await,
            vec![]
        );
        missing_snippet.stop();

        let malformed = StubServer::start(200, "not json").await;
        assert_eq!(
            search("q", 10, &Client::new(), Some("k"), &malformed.base_url).await,
            vec![]
        );
        malformed.stop();
    }
}
