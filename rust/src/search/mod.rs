//! Web search adapters and provider dispatch.
//!
//! Port of `ii_researcher/tool_clients/search_client.py` (`SearchClient`).
//! The client stores an optional query, a result limit (default 10) and a
//! provider name (default `"tavily"`, lowercased at construction, matching
//! the Python constructor). Per-call overrides fall back to the stored
//! values exactly like Python's `query or self.query` and
//! `max_results or self.max_results`: empty-string queries and a zero
//! limit never override. An empty effective query performs no request.
//! Each provider adapter mirrors its Python counterpart's failure
//! boundary and returns an empty list on provider failure, while an
//! unknown configured provider surfaces as the typed
//! [`SearchError::UnknownProvider`] (Python printed an error and
//! returned `{}`).

pub mod jina;
pub mod serpapi;
pub mod tavily;

use std::fmt;
use std::str::FromStr;

use reqwest::Client;

/// Default result limit, matching `SearchClient.__init__(max_results=10)`.
pub const DEFAULT_MAX_RESULTS: usize = 10;
/// Default provider, matching `SearchClient.__init__(search_provider="tavily")`.
pub const DEFAULT_SEARCH_PROVIDER: &str = "tavily";
/// Default SerpAPI endpoint.
pub const SERPAPI_DEFAULT_BASE_URL: &str = "https://serpapi.com/search.json";
/// Default Tavily endpoint.
pub const TAVILY_DEFAULT_BASE_URL: &str = "https://api.tavily.com/search";
/// Default Jina search endpoint.
pub const JINA_DEFAULT_BASE_URL: &str = "https://s.jina.ai/";

/// One search result, carrying the `title`/`url`/`content` keys every
/// Python provider path produces.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub content: String,
}

impl SearchResult {
    pub fn new(
        title: impl Into<String>,
        url: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            title: title.into(),
            url: url.into(),
            content: content.into(),
        }
    }
}

/// Errors returned by [`SearchClient::search`]. Provider failures are not
/// errors here: each adapter converts them to an empty result list, as
/// the Python providers do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchError {
    /// The configured provider name is not `tavily`, `serpapi` or `jina`.
    /// Carries the lowercased provider name as stored on the client.
    UnknownProvider(String),
}

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SearchError::UnknownProvider(provider) => {
                write!(f, "Error: Invalid search provider specified {provider}")
            }
        }
    }
}

impl std::error::Error for SearchError {}

/// A recognized search provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchProvider {
    Tavily,
    SerpApi,
    Jina,
}

impl SearchProvider {
    /// Parse a provider name case-insensitively, as the Python client
    /// lowercases the name at construction and compares lowercase.
    pub fn parse(name: &str) -> Result<Self, SearchError> {
        match name.to_lowercase().as_str() {
            "tavily" => Ok(SearchProvider::Tavily),
            "serpapi" => Ok(SearchProvider::SerpApi),
            "jina" => Ok(SearchProvider::Jina),
            other => Err(SearchError::UnknownProvider(other.to_string())),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            SearchProvider::Tavily => "tavily",
            SearchProvider::SerpApi => "serpapi",
            SearchProvider::Jina => "jina",
        }
    }
}

impl FromStr for SearchProvider {
    type Err = SearchError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        SearchProvider::parse(s)
    }
}

fn env_key(name: &str) -> Option<String> {
    // Python resolves credentials per call inside each provider method.
    // An empty value is falsy there (`if not jina_api_key`, and the
    // Tavily client rejecting an empty key), so treat it as missing.
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

fn serpapi_env_key() -> Option<String> {
    // SerpAPI differs: Python passes the raw environment value into
    // `urllib.parse.urlencode`, so an unset variable encodes as
    // `api_key=None` while an explicitly empty one encodes as
    // `api_key=`. Preserve that distinction here (no empty
    // filtering); the SerpAPI adapter encodes `None` as `"None"`.
    std::env::var("SERPAPI_API_KEY").ok()
}

/// Web search client mirroring Python's `SearchClient` state: a stored
/// query/limit/provider that per-call arguments may override.
#[derive(Debug, Clone)]
pub struct SearchClient {
    query: Option<String>,
    max_results: usize,
    search_provider: String,
    http: Client,
    serpapi_base_url: String,
    tavily_base_url: String,
    jina_base_url: String,
    serpapi_api_key: Option<String>,
    tavily_api_key: Option<String>,
    jina_api_key: Option<String>,
}

impl Default for SearchClient {
    fn default() -> Self {
        SearchClient::new()
    }
}

impl SearchClient {
    /// Defaults matching `SearchClient()`: no query, 10 results,
    /// provider `"tavily"`.
    pub fn new() -> Self {
        Self {
            query: None,
            max_results: DEFAULT_MAX_RESULTS,
            search_provider: DEFAULT_SEARCH_PROVIDER.to_string(),
            http: Client::new(),
            serpapi_base_url: SERPAPI_DEFAULT_BASE_URL.to_string(),
            tavily_base_url: TAVILY_DEFAULT_BASE_URL.to_string(),
            jina_base_url: JINA_DEFAULT_BASE_URL.to_string(),
            serpapi_api_key: None,
            tavily_api_key: None,
            jina_api_key: None,
        }
    }

    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.query = Some(query.into());
        self
    }

    pub fn with_max_results(mut self, max_results: usize) -> Self {
        self.max_results = max_results;
        self
    }

    /// Store the provider name lowercased, like the Python constructor.
    pub fn with_provider(mut self, provider: impl Into<String>) -> Self {
        self.search_provider = provider.into().to_lowercase();
        self
    }

    pub fn with_http_client(mut self, http: Client) -> Self {
        self.http = http;
        self
    }

    pub fn with_serpapi_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.serpapi_base_url = base_url.into();
        self
    }

    pub fn with_tavily_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.tavily_base_url = base_url.into();
        self
    }

    pub fn with_jina_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.jina_base_url = base_url.into();
        self
    }

    pub fn with_serpapi_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.serpapi_api_key = Some(api_key.into());
        self
    }

    pub fn with_tavily_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.tavily_api_key = Some(api_key.into());
        self
    }

    pub fn with_jina_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.jina_api_key = Some(api_key.into());
        self
    }

    pub fn query(&self) -> Option<&str> {
        self.query.as_deref()
    }

    pub fn max_results(&self) -> usize {
        self.max_results
    }

    /// The stored, lowercased provider name.
    pub fn provider(&self) -> &str {
        &self.search_provider
    }

    /// Effective query for one call: a non-empty override wins, an
    /// empty or absent override falls back to the stored query
    /// (Python's `query or self.query`).
    fn effective_query<'a>(&'a self, query: Option<&'a str>) -> Option<&'a str> {
        query
            .filter(|q| !q.is_empty())
            .or(self.query.as_deref())
            .filter(|q| !q.is_empty())
    }

    /// Effective limit for one call: a non-zero override wins, a zero
    /// or absent override falls back to the stored limit (Python's
    /// `max_results or self.max_results`).
    fn effective_max_results(&self, max_results: Option<usize>) -> usize {
        max_results.filter(|&m| m != 0).unwrap_or(self.max_results)
    }

    /// Execute a search using the configured provider. `None` arguments
    /// (and falsy overrides) use the stored query/limit. An empty
    /// effective query returns an empty list without any request. An
    /// unknown configured provider returns [`SearchError::UnknownProvider`].
    /// Provider failures return an empty list from the adapter.
    pub async fn search(
        &self,
        query: Option<&str>,
        max_results: Option<usize>,
    ) -> Result<Vec<SearchResult>, SearchError> {
        Ok(self
            .search_checked(query, max_results)
            .await?
            .unwrap_or_default())
    }

    /// Keeps a successful empty response distinct from a provider failure.
    pub(crate) async fn search_checked(
        &self,
        query: Option<&str>,
        max_results: Option<usize>,
    ) -> Result<Option<Vec<SearchResult>>, SearchError> {
        let Some(query) = self.effective_query(query) else {
            return Ok(None);
        };
        let max_results = self.effective_max_results(max_results);
        match SearchProvider::parse(&self.search_provider)? {
            SearchProvider::Tavily => {
                let env = env_key("TAVILY_API_KEY");
                let api_key = self.tavily_api_key.as_deref().or(env.as_deref());
                Ok(tavily::search_checked(
                    query,
                    max_results,
                    &self.http,
                    api_key,
                    &self.tavily_base_url,
                )
                .await)
            }
            SearchProvider::SerpApi => {
                let env = serpapi_env_key();
                let api_key = self.serpapi_api_key.as_deref().or(env.as_deref());
                Ok(serpapi::search_checked(
                    query,
                    max_results,
                    &self.http,
                    api_key,
                    &self.serpapi_base_url,
                )
                .await)
            }
            SearchProvider::Jina => {
                let env = env_key("JINA_API_KEY");
                let api_key = self.jina_api_key.as_deref().or(env.as_deref());
                Ok(jina::search_checked(
                    query,
                    max_results,
                    &self.http,
                    api_key,
                    &self.jina_base_url,
                )
                .await)
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// Minimal loopback HTTP/1.1 stub: records each raw request and
    /// replies with the same configured status/body to every request
    /// until aborted.
    pub struct StubServer {
        pub base_url: String,
        captured: Arc<Mutex<Vec<String>>>,
        hits: Arc<AtomicUsize>,
        handle: tokio::task::JoinHandle<()>,
    }

    impl StubServer {
        pub async fn start(status: u16, body: impl Into<String>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let captured = Arc::new(Mutex::new(Vec::new()));
            let hits = Arc::new(AtomicUsize::new(0));
            let body = body.into();
            let reason = match status {
                200 => "OK",
                401 => "Unauthorized",
                _ => "Internal Server Error",
            };
            let response = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let (cap, hit) = (Arc::clone(&captured), Arc::clone(&hits));
            let handle = tokio::spawn(async move {
                loop {
                    let Ok((mut socket, _)) = listener.accept().await else {
                        break;
                    };
                    let (cap, hit, response) =
                        (Arc::clone(&cap), Arc::clone(&hit), response.clone());
                    tokio::spawn(async move {
                        let mut buf: Vec<u8> = Vec::new();
                        let mut chunk = [0u8; 4096];
                        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
                        loop {
                            match tokio::time::timeout_at(deadline, socket.read(&mut chunk)).await {
                                Ok(Ok(0)) | Err(_) => break,
                                Ok(Ok(n)) => {
                                    buf.extend_from_slice(&chunk[..n]);
                                    if request_complete(&buf) {
                                        break;
                                    }
                                }
                                Ok(Err(_)) => break,
                            }
                        }
                        cap.lock()
                            .unwrap()
                            .push(String::from_utf8_lossy(&buf).into_owned());
                        hit.fetch_add(1, Ordering::SeqCst);
                        let _ = socket.write_all(response.as_bytes()).await;
                        let _ = socket.shutdown().await;
                    });
                }
            });
            Self {
                base_url: format!("http://127.0.0.1:{port}"),
                captured,
                hits,
                handle,
            }
        }

        pub fn hits(&self) -> usize {
            self.hits.load(Ordering::SeqCst)
        }

        pub fn captured(&self) -> Vec<String> {
            self.captured.lock().unwrap().clone()
        }

        pub fn stop(&self) {
            self.handle.abort();
        }
    }

    fn request_complete(buf: &[u8]) -> bool {
        let text = String::from_utf8_lossy(buf);
        let Some(header_end) = text.find("\r\n\r\n") else {
            return false;
        };
        let mut content_length = 0usize;
        for line in text[..header_end].lines() {
            if let Some((name, value)) = line.split_once(':') {
                if name.trim().eq_ignore_ascii_case("content-length") {
                    content_length = value.trim().parse().unwrap_or(0);
                }
            }
        }
        header_end + 4 + content_length <= buf.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_python_constructor() {
        let client = SearchClient::new();
        assert_eq!(client.query(), None);
        assert_eq!(client.max_results(), 10);
        assert_eq!(client.provider(), "tavily");
    }

    #[test]
    fn custom_values_and_provider_lowercasing() {
        let client = SearchClient::new()
            .with_query("test query")
            .with_max_results(3)
            .with_provider("SERPAPI");
        assert_eq!(client.query(), Some("test query"));
        assert_eq!(client.max_results(), 3);
        assert_eq!(client.provider(), "serpapi");
    }

    #[test]
    fn provider_parsing_is_case_insensitive() {
        assert_eq!(SearchProvider::parse("TaViLy"), Ok(SearchProvider::Tavily));
        assert_eq!(
            SearchProvider::parse("SERPAPI"),
            Ok(SearchProvider::SerpApi)
        );
        assert_eq!(SearchProvider::parse("Jina"), Ok(SearchProvider::Jina));
        assert_eq!(
            SearchProvider::parse("invalid"),
            Err(SearchError::UnknownProvider("invalid".to_string()))
        );
        assert_eq!(
            SearchError::UnknownProvider("invalid".to_string()).to_string(),
            "Error: Invalid search provider specified invalid"
        );
    }

    #[test]
    fn override_rules_match_python_or_semantics() {
        let client = SearchClient::new().with_query("stored").with_max_results(7);
        // Absent and empty overrides fall back to stored values.
        assert_eq!(client.effective_query(None), Some("stored"));
        assert_eq!(client.effective_query(Some("")), Some("stored"));
        assert_eq!(client.effective_query(Some("call")), Some("call"));
        assert_eq!(client.effective_max_results(None), 7);
        assert_eq!(client.effective_max_results(Some(0)), 7);
        assert_eq!(client.effective_max_results(Some(2)), 2);
        // No stored query and no usable override means no query.
        let bare = SearchClient::new();
        assert_eq!(bare.effective_query(None), None);
        assert_eq!(bare.effective_query(Some("")), None);
        let empty_stored = SearchClient::new().with_query("");
        assert_eq!(empty_stored.effective_query(Some("")), None);
        assert_eq!(empty_stored.effective_query(None), None);
    }

    #[test]
    fn result_serializes_with_python_keys() {
        let result = SearchResult::new("T", "http://x", "C");
        let value: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap();
        assert_eq!(value["title"], "T");
        assert_eq!(value["url"], "http://x");
        assert_eq!(value["content"], "C");
    }

    #[tokio::test]
    async fn empty_query_performs_zero_requests() {
        let stub = test_support::StubServer::start(200, r#"{"results":[]}"#).await;
        let client = SearchClient::new()
            .with_tavily_base_url(&stub.base_url)
            .with_tavily_api_key("test-tavily-key");
        assert_eq!(client.search(None, None).await, Ok(vec![]));
        assert_eq!(client.search(Some(""), None).await, Ok(vec![]));
        assert_eq!(stub.hits(), 0);
        stub.stop();
    }

    #[tokio::test]
    async fn unknown_provider_is_typed_error_and_makes_no_request() {
        let stub = test_support::StubServer::start(200, r#"{}"#).await;
        let client = SearchClient::new()
            .with_provider("invalid")
            .with_tavily_base_url(&stub.base_url);
        assert_eq!(
            client.search(Some("test query"), None).await,
            Err(SearchError::UnknownProvider("invalid".to_string()))
        );
        assert_eq!(stub.hits(), 0);
        stub.stop();
    }

    #[tokio::test]
    async fn dispatch_selects_each_provider_case_insensitively() {
        let tavily_stub = test_support::StubServer::start(
            200,
            r#"{"results":[{"title":"T","url":"http://t","content":"C"}]}"#,
        )
        .await;
        let serp_stub = test_support::StubServer::start(
            200,
            r#"{"organic_results":[{"title":"S","link":"http://s","snippet":"SC"}]}"#,
        )
        .await;
        let jina_stub = test_support::StubServer::start(
            200,
            r#"{"data":[{"title":"J","url":"http://j","description":"JC"}]}"#,
        )
        .await;
        let base = SearchClient::new()
            .with_tavily_base_url(&tavily_stub.base_url)
            .with_serpapi_base_url(&serp_stub.base_url)
            .with_jina_base_url(&jina_stub.base_url)
            .with_tavily_api_key("k")
            .with_serpapi_api_key("k")
            .with_jina_api_key("k");

        let tv = base.clone().with_provider("TaViLy");
        assert_eq!(
            tv.search(Some("q"), None).await.unwrap(),
            vec![SearchResult::new("T", "http://t", "C")]
        );
        assert_eq!(tavily_stub.hits(), 1);
        assert_eq!(serp_stub.hits(), 0);
        assert_eq!(jina_stub.hits(), 0);

        let sp = base.clone().with_provider("SERPAPI");
        assert_eq!(
            sp.search(Some("q"), None).await.unwrap(),
            vec![SearchResult::new("S", "http://s", "SC")]
        );
        assert_eq!(serp_stub.hits(), 1);

        let jn = base.with_provider("Jina");
        assert_eq!(
            jn.search(Some("q"), None).await.unwrap(),
            vec![SearchResult::new("J", "http://j", "JC")]
        );
        assert_eq!(jina_stub.hits(), 1);

        tavily_stub.stop();
        serp_stub.stop();
        jina_stub.stop();
    }
}
