//! Model HTTP transport (R20).
//!
//! Ports the constructor and `generate_completion` call path of
//! `ii_researcher/reasoning/clients/openai_client.py`: given the
//! configured API key and base URL, POST a JSON chat-completions body
//! to `{base_url}/chat/completions` with a bearer header, and surface
//! failures through [`ServiceError`] with the HTTP status and the
//! operation as context. Credentials never appear in error messages.
//!
//! The Python client passes no explicit timeout, so the OpenAI SDK
//! default of 600 seconds applies; it remains configurable here and
//! is enforced around both sending the request and reading the body.
//! Reasoning-message assembly (R21) and streaming decode (R22) are
//! separate adapters built on [`ModelTransport`].
//!
//! Retry parity with the locked OpenAI SDK (1.65.5): the SDK retries
//! by default twice (`DEFAULT_MAX_RETRIES = 2`) on statuses 408,
//! 409, 429, and any 5xx, unless the `x-should-retry` response header
//! overrides (`true` forces a retry, `false` forbids one). Delays
//! honour `retry-after-ms` / `retry-after` when within 60 seconds,
//! otherwise exponential backoff from 0.5s capped at 8s with jitter.
//! Connection and timeout failures are not retried here.

use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{ServiceError, REDACTED};

/// Default provider base URL, from `LLMConfig` in the Python baseline.
pub const DEFAULT_BASE_URL: &str = "http://localhost:4000";
/// Default API key placeholder, from `LLMConfig` in the Python baseline.
pub const DEFAULT_API_KEY: &str = "empty";
/// Default request timeout: the OpenAI SDK default the Python client
/// inherits by passing no explicit timeout.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);
/// Default retry count: the OpenAI SDK `DEFAULT_MAX_RETRIES` the
/// Python client inherits.
pub const DEFAULT_MAX_RETRIES: usize = 2;
/// First exponential-backoff delay, the SDK `INITIAL_RETRY_DELAY`.
pub const INITIAL_RETRY_DELAY: Duration = Duration::from_millis(500);
/// Backoff cap, the SDK `MAX_RETRY_DELAY`.
pub const MAX_RETRY_DELAY: Duration = Duration::from_secs(8);

/// Operation name attached to transport failures.
pub const OPERATION: &str = "model chat completion";

/// Maximum upstream body excerpt retained in a status error message.
const MAX_BODY_EXCERPT: usize = 512;

/// Configuration for [`ModelTransport`].
///
/// Mirrors the `api_key` / `base_url` fields the Python constructor
/// reads from `LLMConfig`. The settings module (R04) remains the
/// owner of environment parsing; callers build this from it.
#[derive(Clone, Debug)]
pub struct TransportConfig {
    base_url: String,
    api_key: String,
    timeout: Duration,
    max_retries: usize,
    retry_initial_delay: Duration,
    retry_max_delay: Duration,
}

impl TransportConfig {
    /// Configure the transport with an explicit base URL and API key,
    /// using [`DEFAULT_TIMEOUT`] and [`DEFAULT_MAX_RETRIES`].
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        TransportConfig {
            base_url: base_url.into(),
            api_key: api_key.into(),
            timeout: DEFAULT_TIMEOUT,
            max_retries: DEFAULT_MAX_RETRIES,
            retry_initial_delay: INITIAL_RETRY_DELAY,
            retry_max_delay: MAX_RETRY_DELAY,
        }
    }

    /// Override the request timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Override the bounded retry count for retryable statuses.
    /// `0` disables retries, matching the SDK contract.
    pub fn with_max_retries(mut self, max_retries: usize) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Override the exponential-backoff bounds used when the server
    /// sends no usable `retry-after` header.
    pub fn with_retry_backoff(mut self, initial: Duration, max: Duration) -> Self {
        self.retry_initial_delay = initial;
        self.retry_max_delay = max;
        self
    }

    /// Provider base URL as configured, before path joining.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Per-request timeout enforced by the transport.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Configured API key. Callers must never serialize it into a
    /// public error or log; the streaming adapter uses it only to
    /// scrub the verbatim credential from upstream error text.
    pub fn api_key(&self) -> &str {
        &self.api_key
    }

    /// Maximum number of retries after the first attempt.
    pub fn max_retries(&self) -> usize {
        self.max_retries
    }
}

impl Default for TransportConfig {
    fn default() -> Self {
        TransportConfig::new(DEFAULT_BASE_URL, DEFAULT_API_KEY)
    }
}

/// One chat message in a completion request.
///
/// `content` is plain text, matching every Python call site in this
/// port. `prefix` is emitted only when set (the reasoning adapter
/// sets it on the assistant turn, as `_get_messages` does).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Message role, for example `"system"`, `"user"`, or `"assistant"`.
    pub role: String,
    /// Text content of the message.
    pub content: String,
    /// Assistant-prefix flag, omitted from the wire when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<bool>,
}

impl ChatMessage {
    /// A message without a prefix flag.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        ChatMessage {
            role: role.into(),
            content: content.into(),
            prefix: None,
        }
    }

    /// A message with an explicit prefix flag.
    pub fn with_prefix(role: impl Into<String>, content: impl Into<String>, prefix: bool) -> Self {
        ChatMessage {
            role: role.into(),
            content: content.into(),
            prefix: Some(prefix),
        }
    }
}

/// Async HTTP transport for OpenAI-compatible chat completions.
pub struct ModelTransport {
    config: TransportConfig,
    client: reqwest::Client,
}

impl ModelTransport {
    /// Build a transport from `config`.
    pub fn new(config: TransportConfig) -> Result<Self, ServiceError> {
        let client = reqwest::Client::builder()
            .timeout(config.timeout)
            .user_agent(concat!("ii-researcher/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| {
                ServiceError::config(format!(
                    "{OPERATION}: failed to build HTTP client: {}",
                    sanitize(&e.to_string(), &config.api_key)
                ))
            })?;
        Ok(ModelTransport { config, client })
    }

    /// Build a transport from a base URL and API key with the default
    /// timeout.
    pub fn from_parts(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Result<Self, ServiceError> {
        Self::new(TransportConfig::new(base_url, api_key))
    }

    /// Transport configuration in use.
    pub fn config(&self) -> &TransportConfig {
        &self.config
    }

    /// Full chat-completions endpoint for the configured base URL.
    ///
    /// The Python SDK appends `/chat/completions` to the configured
    /// base URL, so a base of `http://localhost:4000` and a base of
    /// `https://example.com/v1` (with or without a trailing slash)
    /// both resolve under their configured prefix.
    pub fn chat_completions_url(&self) -> String {
        format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        )
    }

    /// POST `body` as JSON to the chat-completions endpoint and decode
    /// the response body as JSON.
    ///
    /// Non-success statuses become [`ServiceError::Upstream`] carrying
    /// the HTTP status, operation, and a truncated, redacted excerpt
    /// of the response body. A success status with a non-JSON body
    /// becomes [`ServiceError::MalformedResponse`].
    pub async fn post_chat_completions(&self, body: &Value) -> Result<Value, ServiceError> {
        let response = self.send(body).await?;
        let status = response.status();
        let text = match tokio::time::timeout(self.config.timeout, response.text()).await {
            Err(_) => return Err(self.timeout_error()),
            Ok(Err(e)) => {
                return Err(ServiceError::upstream(
                    Some("model".to_string()),
                    Some(status.as_u16()),
                    format!(
                        "{OPERATION} failed while reading response body: {}",
                        sanitize(&e.to_string(), &self.config.api_key)
                    ),
                ))
            }
            Ok(Ok(text)) => text,
        };
        if !status.is_success() {
            return Err(ServiceError::upstream(
                Some("model".to_string()),
                Some(status.as_u16()),
                format!(
                    "{OPERATION} failed with HTTP {}: {}",
                    status.as_u16(),
                    excerpt(&sanitize(&text, &self.config.api_key))
                ),
            ));
        }
        serde_json::from_str(&text).map_err(|e| {
            ServiceError::malformed_response(
                OPERATION,
                format!("response body is not valid JSON: {e}"),
            )
        })
    }

    /// POST `body` and return the raw response on any status.
    ///
    /// This is the seam the streaming adapter (R22) builds on; the
    /// caller owns status checking and body consumption, so the
    /// timeout here covers only sending the request.
    pub async fn post_chat_completions_response(
        &self,
        body: &Value,
    ) -> Result<reqwest::Response, ServiceError> {
        self.send(body).await
    }

    async fn send(&self, body: &Value) -> Result<reqwest::Response, ServiceError> {
        let url = self.chat_completions_url();
        let mut retries_done = 0usize;
        loop {
            let pending = self
                .client
                .post(&url)
                .bearer_auth(&self.config.api_key)
                .json(body)
                .send();
            let response = match tokio::time::timeout(self.config.timeout, pending).await {
                Err(_) => return Err(self.timeout_error()),
                Ok(Err(e)) => return Err(self.classify_send_error(&e)),
                Ok(Ok(response)) => response,
            };
            if retries_done >= self.config.max_retries
                || !should_retry(response.status().as_u16(), response.headers())
            {
                return Ok(response);
            }
            let delay = self.retry_delay(retries_done, response.headers());
            retries_done += 1;
            drop(response);
            tokio::time::sleep(delay).await;
        }
    }

    /// Delay before retry number `retries_done` (0-based), honouring
    /// a usable `retry-after` header like the SDK, else exponential
    /// backoff with jitter in `[0.75, 1.0)` of the nominal delay.
    fn retry_delay(&self, retries_done: usize, headers: &reqwest::header::HeaderMap) -> Duration {
        if let Some(retry_after) = parse_retry_after(headers) {
            return retry_after;
        }
        let factor = 2f64.powi(retries_done.min(30) as i32);
        let nominal_ms = (self.config.retry_initial_delay.as_secs_f64() * 1000.0 * factor)
            .min(self.config.retry_max_delay.as_secs_f64() * 1000.0);
        Duration::from_secs_f64(nominal_ms / 1000.0 * jitter_factor(retries_done))
    }

    fn timeout_error(&self) -> ServiceError {
        ServiceError::timeout_with_message(
            OPERATION,
            format!(
                "{OPERATION} timed out after {}s",
                format_secs(self.config.timeout)
            ),
        )
    }

    fn classify_send_error(&self, error: &reqwest::Error) -> ServiceError {
        if error.is_timeout() {
            return self.timeout_error();
        }
        let detail = sanitize(&error.to_string(), &self.config.api_key);
        if error.is_connect() {
            ServiceError::upstream(
                Some("model".to_string()),
                None,
                format!("{OPERATION} failed to connect: {detail}"),
            )
        } else if error.is_request() {
            ServiceError::upstream(
                Some("model".to_string()),
                None,
                format!("{OPERATION} request failed: {detail}"),
            )
        } else {
            ServiceError::upstream(
                Some("model".to_string()),
                None,
                format!("{OPERATION} failed: {detail}"),
            )
        }
    }
}

/// Operation name attached to embeddings transport failures.
pub const EMBEDDINGS_OPERATION: &str = "model embeddings";

impl ModelTransport {
    /// Full embeddings endpoint for the configured base URL, joined
    /// exactly like [`ModelTransport::chat_completions_url`].
    pub fn embeddings_url(&self) -> String {
        format!("{}/embeddings", self.config.base_url.trim_end_matches('/'))
    }

    /// POST `body` as JSON to the embeddings endpoint and decode the
    /// response body as JSON, with the same status, timeout, retry,
    /// and redaction handling as [`ModelTransport::post_chat_completions`]
    /// but embeddings-scoped error context. This is the seam the
    /// embedding compressor (R49) builds on.
    pub async fn post_embeddings(&self, body: &Value) -> Result<Value, ServiceError> {
        let response = self.send_embeddings(body).await?;
        let status = response.status();
        let text = match tokio::time::timeout(self.config.timeout, response.text()).await {
            Err(_) => return Err(self.embeddings_timeout_error()),
            Ok(Err(e)) => {
                return Err(ServiceError::upstream(
                    Some("model".to_string()),
                    Some(status.as_u16()),
                    format!(
                        "{EMBEDDINGS_OPERATION} failed while reading response body: {}",
                        sanitize(&e.to_string(), &self.config.api_key)
                    ),
                ))
            }
            Ok(Ok(text)) => text,
        };
        if !status.is_success() {
            return Err(ServiceError::upstream(
                Some("model".to_string()),
                Some(status.as_u16()),
                format!(
                    "{EMBEDDINGS_OPERATION} failed with HTTP {}: {}",
                    status.as_u16(),
                    excerpt(&sanitize(&text, &self.config.api_key))
                ),
            ));
        }
        serde_json::from_str(&text).map_err(|e| {
            ServiceError::malformed_response(
                EMBEDDINGS_OPERATION,
                format!("response body is not valid JSON: {e}"),
            )
        })
    }

    async fn send_embeddings(&self, body: &Value) -> Result<reqwest::Response, ServiceError> {
        let url = self.embeddings_url();
        let mut retries_done = 0usize;
        loop {
            let pending = self
                .client
                .post(&url)
                .bearer_auth(&self.config.api_key)
                .json(body)
                .send();
            let response = match tokio::time::timeout(self.config.timeout, pending).await {
                Err(_) => return Err(self.embeddings_timeout_error()),
                Ok(Err(e)) => return Err(self.classify_embeddings_error(&e)),
                Ok(Ok(response)) => response,
            };
            if retries_done >= self.config.max_retries
                || !should_retry(response.status().as_u16(), response.headers())
            {
                return Ok(response);
            }
            let delay = self.retry_delay(retries_done, response.headers());
            retries_done += 1;
            drop(response);
            tokio::time::sleep(delay).await;
        }
    }

    fn embeddings_timeout_error(&self) -> ServiceError {
        ServiceError::timeout_with_message(
            EMBEDDINGS_OPERATION,
            format!(
                "{EMBEDDINGS_OPERATION} timed out after {}s",
                format_secs(self.config.timeout)
            ),
        )
    }

    fn classify_embeddings_error(&self, error: &reqwest::Error) -> ServiceError {
        if error.is_timeout() {
            return self.embeddings_timeout_error();
        }
        let detail = sanitize(&error.to_string(), &self.config.api_key);
        if error.is_connect() {
            ServiceError::upstream(
                Some("model".to_string()),
                None,
                format!("{EMBEDDINGS_OPERATION} failed to connect: {detail}"),
            )
        } else if error.is_request() {
            ServiceError::upstream(
                Some("model".to_string()),
                None,
                format!("{EMBEDDINGS_OPERATION} request failed: {detail}"),
            )
        } else {
            ServiceError::upstream(
                Some("model".to_string()),
                None,
                format!("{EMBEDDINGS_OPERATION} failed: {detail}"),
            )
        }
    }
}

/// Whether a response status should be retried, mirroring the SDK
/// `_should_retry`: an `x-should-retry` header decides outright,
/// otherwise 408, 409, 429, and any 5xx retry.
fn should_retry(status: u16, headers: &reqwest::header::HeaderMap) -> bool {
    if let Some(value) = headers.get("x-should-retry") {
        if let Ok(value) = value.to_str() {
            let value = value.trim();
            if value.eq_ignore_ascii_case("true") {
                return true;
            }
            if value.eq_ignore_ascii_case("false") {
                return false;
            }
        }
    }
    status == 408 || status == 409 || status == 429 || status >= 500
}

/// Server-directed retry delay from `retry-after-ms` (preferred) or
/// numeric `retry-after` seconds, used only when in `(0, 60]` seconds
/// like the SDK. The HTTP-date form of `retry-after` is not parsed;
/// such responses fall back to exponential backoff.
fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let header_secs = |name: &str| -> Option<f64> {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<f64>().ok())
    };
    let secs = match header_secs("retry-after-ms") {
        Some(ms) => ms / 1000.0,
        None => header_secs("retry-after")?,
    };
    if secs > 0.0 && secs <= 60.0 {
        Some(Duration::from_secs_f64(secs))
    } else {
        None
    }
}

/// Jitter multiplier in `[0.75, 1.0)`, seeded from the wall clock and
/// the retry index (the SDK draws from a uniform RNG).
fn jitter_factor(retries_done: usize) -> f64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut state = nanos
        ^ (std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ ((retries_done as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    // xorshift64*
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    let unit = state.wrapping_mul(0x2545_F491_4F6C_DD1D) as f64 / u64::MAX as f64;
    1.0 - 0.25 * unit
}

/// Remove the configured credential from `text` when it appears
/// verbatim. The shared redactor in [`crate::error`] handles token
/// shapes; this covers a bare configured key echoed by a peer. The
/// placeholder default (`"empty"`) is exempt so ordinary words are
/// not mangled.
fn sanitize(text: &str, api_key: &str) -> String {
    if api_key.is_empty() || api_key == DEFAULT_API_KEY {
        return text.to_string();
    }
    text.replace(api_key, REDACTED)
}

/// Truncate `text` to [`MAX_BODY_EXCERPT`] bytes on a char boundary.
fn excerpt(text: &str) -> String {
    if text.len() <= MAX_BODY_EXCERPT {
        return text.to_string();
    }
    let mut end = MAX_BODY_EXCERPT;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

/// Format a duration in seconds without losing sub-second values.
fn format_secs(timeout: Duration) -> String {
    let secs = timeout.as_secs_f64();
    if secs.fract() == 0.0 {
        format!("{}", timeout.as_secs())
    } else {
        format!("{secs}")
    }
}

/// Loopback HTTP stub shared by the model-module tests. Each server
/// accepts one request, captures it, optionally delays, then replies
/// with the canned response bytes.
#[cfg(test)]
pub(crate) mod test_support {
    use std::net::SocketAddr;
    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::task::JoinHandle;

    /// One HTTP request captured by [`serve_once`].
    pub(crate) struct CapturedRequest {
        pub method: String,
        pub path: String,
        /// Header name/value pairs with names lowercased.
        pub headers: Vec<(String, String)>,
        pub body: String,
    }

    impl CapturedRequest {
        /// Case-insensitive header lookup.
        pub fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(n, _)| n.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
        }
    }

    /// Build a minimal HTTP/1.1 response with a JSON body.
    pub(crate) fn http_response(status: u16, body: &str) -> Vec<u8> {
        http_response_with_headers(status, body, &[])
    }

    /// Build a response with extra headers, for retry directives.
    pub(crate) fn http_response_with_headers(
        status: u16,
        body: &str,
        headers: &[(&str, &str)],
    ) -> Vec<u8> {
        let reason = match status {
            200 => "OK",
            400 => "Bad Request",
            401 => "Unauthorized",
            408 => "Request Timeout",
            409 => "Conflict",
            429 => "Too Many Requests",
            500 => "Internal Server Error",
            503 => "Service Unavailable",
            _ => "Status",
        };
        let mut head = format!(
            "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n",
            body.len()
        );
        for (name, value) in headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("connection: close\r\n\r\n");
        format!("{head}{body}").into_bytes()
    }

    /// Serve a sequence of responses on successive connections.
    /// Returns the bound address and a handle yielding every captured
    /// request in arrival order.
    ///
    /// The server is bounded: the first accept waits up to 5s, and
    /// each later accept waits only an idle window (500ms, longer
    /// than the millisecond backoffs used in these tests) before the
    /// handle resolves with whatever was captured. A client that
    /// stops early therefore never hangs the test, and any
    /// unexpected extra call is served from the remaining canned
    /// responses and counted, so length assertions reject it.
    pub(crate) async fn serve_sequence(
        responses: Vec<Vec<u8>>,
    ) -> (SocketAddr, JoinHandle<Vec<CapturedRequest>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback stub");
        let addr = listener.local_addr().expect("stub addr");
        let handle = tokio::spawn(async move {
            let mut captured = Vec::new();
            for response in responses {
                let idle = if captured.is_empty() {
                    Duration::from_secs(5)
                } else {
                    Duration::from_millis(500)
                };
                let accepted = tokio::time::timeout(idle, listener.accept()).await;
                let (mut socket, _) = match accepted {
                    Ok(Ok(pair)) => pair,
                    _ => break,
                };
                let request = read_request(&mut socket).await;
                let _ = socket.write_all(&response).await;
                let _ = socket.flush().await;
                captured.push(request);
            }
            captured
        });
        (addr, handle)
    }

    /// Serve one request on a loopback port. Returns the bound
    /// address and a handle yielding the captured request.
    pub(crate) async fn serve_once(
        response: Vec<u8>,
        delay: Duration,
    ) -> (SocketAddr, JoinHandle<CapturedRequest>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback stub");
        let addr = listener.local_addr().expect("stub addr");
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept stub request");
            let request = read_request(&mut socket).await;
            if !delay.is_zero() {
                // The client under test may time out and drop the
                // connection first; failing to write is expected then.
                tokio::time::sleep(delay).await;
                let _ = socket.write_all(&response).await;
                let _ = socket.flush().await;
                return request;
            }
            let _ = socket.write_all(&response).await;
            let _ = socket.flush().await;
            request
        });
        (addr, handle)
    }

    async fn read_request(socket: &mut tokio::net::TcpStream) -> CapturedRequest {
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = find_subsequence(&buf, b"\r\n\r\n") {
                break pos + 4;
            }
            let n = socket.read(&mut chunk).await.expect("read stub request");
            if n == 0 {
                break buf.len();
            }
            buf.extend_from_slice(&chunk[..n]);
        };
        let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).into_owned();
        let mut lines = head.lines();
        let first = lines.next().unwrap_or_default();
        let mut first_parts = first.split_whitespace();
        let method = first_parts.next().unwrap_or_default().to_string();
        let path = first_parts.next().unwrap_or_default().to_string();
        let mut headers = Vec::new();
        let mut content_length = 0usize;
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                let name = name.trim().to_ascii_lowercase();
                let value = value.trim().to_string();
                if name == "content-length" {
                    content_length = value.parse().unwrap_or(0);
                }
                headers.push((name, value));
            }
        }
        while buf.len() - header_end < content_length && buf.len() >= header_end {
            let n = socket.read(&mut chunk).await.expect("read stub body");
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        let body_end = (header_end + content_length).min(buf.len());
        CapturedRequest {
            method,
            path,
            headers,
            body: String::from_utf8_lossy(&buf[header_end..body_end]).into_owned(),
        }
    }

    fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack
            .windows(needle.len())
            .position(|window| window == needle)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{
        http_response, http_response_with_headers, serve_once, serve_sequence,
    };
    use super::*;
    use crate::error::ServiceError;
    use serde_json::json;

    fn status_of(error: &ServiceError) -> Option<u16> {
        match error {
            ServiceError::Upstream { status, .. } => *status,
            _ => None,
        }
    }

    #[test]
    fn endpoint_joins_configured_base_path() {
        let transport = ModelTransport::from_parts("http://localhost:4000", "k").unwrap();
        assert_eq!(
            transport.chat_completions_url(),
            "http://localhost:4000/chat/completions"
        );
        let transport = ModelTransport::from_parts("https://example.com/v1/", "k").unwrap();
        assert_eq!(
            transport.chat_completions_url(),
            "https://example.com/v1/chat/completions"
        );
    }

    #[test]
    fn default_config_matches_python_llm_config() {
        let config = TransportConfig::default();
        assert_eq!(config.base_url(), "http://localhost:4000");
        assert_eq!(config.timeout(), Duration::from_secs(600));
        assert_eq!(config.max_retries(), DEFAULT_MAX_RETRIES);
    }

    #[test]
    fn chat_message_prefix_serializes_only_when_set() {
        let plain = ChatMessage::new("user", "hi");
        let value = serde_json::to_value(&plain).unwrap();
        assert!(value.get("prefix").is_none());
        let prefixed = ChatMessage::with_prefix("assistant", "go", true);
        let value = serde_json::to_value(&prefixed).unwrap();
        assert_eq!(value["prefix"], json!(true));
        assert_eq!(value["role"], json!("assistant"));
    }

    #[tokio::test]
    async fn loopback_stub_receives_base_path_bearer_json_and_timeout() {
        let body = json!({
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}]
        })
        .to_string();
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let transport = ModelTransport::new(
            TransportConfig::new(format!("http://{addr}/v1"), "test-key")
                .with_timeout(Duration::from_secs(5)),
        )
        .unwrap();
        assert_eq!(transport.config().timeout(), Duration::from_secs(5));

        let request = json!({
            "model": "r1",
            "messages": [{"role": "user", "content": "Test query"}],
            "temperature": 0.2,
        });
        let response = transport.post_chat_completions(&request).await.unwrap();
        assert_eq!(response["choices"][0]["message"]["content"], json!("hello"));

        let captured = captured.await.unwrap();
        assert_eq!(captured.method, "POST");
        assert_eq!(captured.path, "/v1/chat/completions");
        assert_eq!(captured.header("authorization"), Some("Bearer test-key"));
        let content_type = captured.header("content-type").unwrap_or_default();
        assert!(content_type.contains("application/json"), "{content_type}");
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("r1"));
        assert_eq!(sent["messages"][0]["content"], json!("Test query"));
    }

    #[tokio::test]
    async fn configured_timeout_bounds_a_slow_stub() {
        let (addr, captured) =
            serve_once(http_response(200, "{}"), Duration::from_millis(500)).await;
        let transport = ModelTransport::new(
            TransportConfig::new(format!("http://{addr}"), "test-key")
                .with_timeout(Duration::from_millis(50)),
        )
        .unwrap();
        let started = std::time::Instant::now();
        let error = transport
            .post_chat_completions(&json!({"model": "r1"}))
            .await
            .unwrap_err();
        assert!(error.is_timeout(), "expected timeout, got {error:?}");
        assert!(error.public_message().contains(OPERATION));
        assert!(!error.public_message().contains("test-key"));
        assert!(
            started.elapsed() < Duration::from_millis(400),
            "timeout not enforced: {:?}",
            started.elapsed()
        );
        let _ = captured.await.unwrap();
    }

    #[tokio::test]
    async fn http_error_retains_safe_status_and_context_without_secret() {
        let (addr, captured) = serve_once(
            http_response(500, "{\"error\":\"boom test-key Bearer test-key\"}"),
            Duration::ZERO,
        )
        .await;
        // Retries disabled here: bounded-retry behavior has its own
        // tests below; this one pins the final error shape.
        let transport = ModelTransport::new(
            TransportConfig::new(format!("http://{addr}/v1"), "test-key").with_max_retries(0),
        )
        .unwrap();
        let error = transport
            .post_chat_completions(&json!({"model": "r1"}))
            .await
            .unwrap_err();
        assert_eq!(status_of(&error), Some(500));
        let message = error.public_message();
        assert!(message.contains("500"), "{message}");
        assert!(message.contains(OPERATION), "{message}");
        assert!(!message.contains("test-key"), "secret leaked: {message}");
        assert!(!error.to_public_json().to_string().contains("test-key"));
        let _ = captured.await.unwrap();
    }

    fn fast_transport(addr: std::net::SocketAddr) -> ModelTransport {
        ModelTransport::new(
            TransportConfig::new(format!("http://{addr}/v1"), "test-key")
                .with_retry_backoff(Duration::from_millis(1), Duration::from_millis(2)),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn retries_429_then_succeeds() {
        let ok = json!({"choices": [{"message": {"content": "hello"}}]}).to_string();
        let (addr, captured) = serve_sequence(vec![
            http_response(429, "{\"error\":\"slow down\"}"),
            http_response(200, &ok),
        ])
        .await;
        let transport = fast_transport(addr);
        let response = transport
            .post_chat_completions(&json!({"model": "r1"}))
            .await
            .unwrap();
        assert_eq!(response["choices"][0]["message"]["content"], json!("hello"));
        let captured = captured.await.unwrap();
        assert_eq!(captured.len(), 2);
        let expected_auth = format!("Bearer {}", "test-key");
        for request in &captured {
            assert_eq!(
                request.header("authorization"),
                Some(expected_auth.as_str())
            );
            assert_eq!(request.path, "/v1/chat/completions");
        }
    }

    #[tokio::test]
    async fn x_should_retry_false_forbids_retry_on_429() {
        let (addr, captured) = serve_sequence(vec![http_response_with_headers(
            429,
            "{\"error\":\"slow down\"}",
            &[("x-should-retry", "false")],
        )])
        .await;
        let transport = fast_transport(addr);
        let error = transport
            .post_chat_completions(&json!({"model": "r1"}))
            .await
            .unwrap_err();
        assert_eq!(status_of(&error), Some(429));
        let captured = captured.await.unwrap();
        assert_eq!(captured.len(), 1);
    }

    #[tokio::test]
    async fn x_should_retry_true_forces_retry_on_400() {
        let ok = json!({"choices": [{"message": {"content": "hello"}}]}).to_string();
        let (addr, captured) = serve_sequence(vec![
            http_response_with_headers(400, "{\"error\":\"bad\"}", &[("x-should-retry", "true")]),
            http_response(200, &ok),
        ])
        .await;
        let transport = fast_transport(addr);
        let response = transport
            .post_chat_completions(&json!({"model": "r1"}))
            .await
            .unwrap();
        assert_eq!(response["choices"][0]["message"]["content"], json!("hello"));
        let captured = captured.await.unwrap();
        assert_eq!(captured.len(), 2);
    }

    #[tokio::test]
    async fn non_retryable_status_is_not_retried() {
        let (addr, captured) =
            serve_sequence(vec![http_response(401, "{\"error\":\"nope\"}")]).await;
        let transport = fast_transport(addr);
        let error = transport
            .post_chat_completions(&json!({"model": "r1"}))
            .await
            .unwrap_err();
        assert_eq!(status_of(&error), Some(401));
        let captured = captured.await.unwrap();
        assert_eq!(captured.len(), 1);
    }

    #[tokio::test]
    async fn retries_are_bounded_by_max_retries() {
        // Eight canned 503s are available, so an over-eager client
        // could keep retrying; the bounded stub resolves after its
        // idle window and the count assertion rejects any request
        // beyond the configured bound (1 attempt + 1 retry).
        let responses = vec![http_response(503, "{\"error\":\"down\"}"); 8];
        let (addr, captured) = serve_sequence(responses).await;
        let transport = ModelTransport::new(
            TransportConfig::new(format!("http://{addr}"), "test-key")
                .with_max_retries(1)
                .with_retry_backoff(Duration::from_millis(1), Duration::from_millis(2)),
        )
        .unwrap();
        let error = transport
            .post_chat_completions(&json!({"model": "r1"}))
            .await
            .unwrap_err();
        assert_eq!(status_of(&error), Some(503));
        let captured = captured.await.unwrap();
        assert_eq!(captured.len(), 2);
    }

    #[tokio::test]
    async fn retry_after_ms_is_honoured() {
        let ok = json!({"choices": [{"message": {"content": "hello"}}]}).to_string();
        let (addr, captured) = serve_sequence(vec![
            http_response_with_headers(
                429,
                "{\"error\":\"slow down\"}",
                &[("retry-after-ms", "5")],
            ),
            http_response(200, &ok),
        ])
        .await;
        let transport = fast_transport(addr);
        let started = std::time::Instant::now();
        let response = transport
            .post_chat_completions(&json!({"model": "r1"}))
            .await
            .unwrap();
        assert_eq!(response["choices"][0]["message"]["content"], json!("hello"));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "retry-after delay not bounded in practice: {:?}",
            started.elapsed()
        );
        let captured = captured.await.unwrap();
        assert_eq!(captured.len(), 2);
    }

    #[tokio::test]
    async fn non_json_success_body_is_malformed() {
        let (addr, captured) = serve_once(http_response(200, "not json"), Duration::ZERO).await;
        let transport = ModelTransport::from_parts(format!("http://{addr}"), "test-key").unwrap();
        let error = transport
            .post_chat_completions(&json!({"model": "r1"}))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "malformed_response");
        assert!(!error.public_message().contains("test-key"));
        let _ = captured.await.unwrap();
    }

    #[tokio::test]
    async fn connect_failure_is_an_upstream_error_without_secret() {
        // Bind then drop a listener to obtain a port nothing serves.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let transport =
            ModelTransport::from_parts(format!("http://{addr}/v1"), "test-key").unwrap();
        let error = transport
            .post_chat_completions(&json!({"model": "r1"}))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "upstream");
        assert!(error.public_message().contains(OPERATION));
        assert!(!error.public_message().contains("test-key"));
    }
}
