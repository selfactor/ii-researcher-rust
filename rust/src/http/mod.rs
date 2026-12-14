//! HTTP surface: `GET /search` router, CORS, and server bind (R80).
//!
//! Port of the FastAPI app construction and `__main__` block in
//! `api.py`:
//!
//! * One route, `GET /search`, handled in [`search`]; the stream
//!   itself lives in [`sse`].
//! * CORS mirrors the Python `CORSMiddleware` configuration
//!   (`allow_origins=["*"]`, `allow_credentials=True`,
//!   `allow_methods=["*"]`, `allow_headers=["*"]`), following
//!   Starlette's actual header construction: simple responses
//!   start from `Access-Control-Allow-Origin: *` but, because
//!   credentials are allowed, the request `Origin` is reflected
//!   explicitly (with `Vary: Origin` appended even without an
//!   `Origin`); preflights expand `allow_methods=["*"]` to the
//!   full `ALL_METHODS` list, mirror requested headers, use the
//!   long `Vary` value, and answer `200 OK` (or `400` for a
//!   disallowed method / private-network request). This is what
//!   lets the browser's `EventSource` simple `GET /search`
//!   succeed: no preflight, reflected origin, and
//!   `text/event-stream` content type.
//! * The server binds `0.0.0.0:8000` by default (uvicorn in
//!   `api.py`). [`resolve_listen_addr`] overrides host/port from
//!   `II_RESEARCHER_API_HOST` / `II_RESEARCHER_API_PORT` (or
//!   `PORT`), and [`serve_listener`] takes a caller-bound
//!   listener, so tests inject a loopback port (`127.0.0.1:0`)
//!   without touching the default.

pub mod search;
pub mod sse;

use std::net::SocketAddr;

use axum::extract::Request;
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use tokio::net::TcpListener;

use crate::error::{Result, ServiceError};
use crate::reasoning::agent::RunService;

/// Default bind host (uvicorn `host="0.0.0.0"` in `api.py`).
pub const DEFAULT_HOST: &str = "0.0.0.0";
/// Default bind port (uvicorn `port=8000` in `api.py`).
pub const DEFAULT_PORT: u16 = 8000;
/// Environment key overriding the bind host.
pub const HOST_ENV_KEY: &str = "II_RESEARCHER_API_HOST";
/// Environment key overriding the bind port.
pub const PORT_ENV_KEY: &str = "II_RESEARCHER_API_PORT";
/// Fallback port environment key (hosting platforms inject `PORT`).
pub const FALLBACK_PORT_ENV_KEY: &str = "PORT";

/// Starlette `ALL_METHODS`: the expansion of
/// `allow_methods=["*"]` in preflight responses.
pub const PREFLIGHT_ALLOW_METHODS: &str = "DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT, QUERY";
/// Starlette preflight `Vary` value.
pub const PREFLIGHT_VARY: &str = "Origin, Access-Control-Request-Method, \
    Access-Control-Request-Headers, Access-Control-Request-Private-Network";

/// Build the HTTP router for one injectable research service:
/// `GET /search` plus the CORS middleware.
pub fn build_router(service: RunService) -> Router {
    Router::new()
        .route("/search", get(search::stream_search))
        .with_state(service)
        .layer(axum::middleware::from_fn(cors_middleware))
}

/// CORS middleware mirroring the Python `CORSMiddleware` setup;
/// see the module docs for the reflected-origin rules.
async fn cors_middleware(request: Request, next: Next) -> Response {
    let origin = request
        .headers()
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);

    let is_preflight = request.method() == Method::OPTIONS
        && origin.is_some()
        && request
            .headers()
            .contains_key(header::ACCESS_CONTROL_REQUEST_METHOD);
    if is_preflight {
        // Starlette preflight_response: origin always allowed
        // (allow_all_origins) and reflected explicitly because
        // credentials are allowed; requested method must be in
        // ALL_METHODS; requested headers are mirrored
        // (allow_all_headers); private-network is not allowed.
        let origin = origin.expect("preflight has an Origin");
        let requested_method = request
            .headers()
            .get(header::ACCESS_CONTROL_REQUEST_METHOD)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("");
        let requested_headers = request
            .headers()
            .get(header::ACCESS_CONTROL_REQUEST_HEADERS)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let mut failures: Vec<&str> = Vec::new();
        if !PREFLIGHT_ALLOW_METHODS
            .split(", ")
            .any(|method| method == requested_method)
        {
            failures.push("method");
        }
        if request
            .headers()
            .contains_key("access-control-request-private-network")
        {
            failures.push("private-network");
        }
        // Starlette PlainTextResponse("OK") on success, else
        // "Disallowed CORS " + ", ".join(failures) with 400.
        let (status, body_text): (StatusCode, String) = if failures.is_empty() {
            (StatusCode::OK, "OK".to_string())
        } else {
            (
                StatusCode::BAD_REQUEST,
                format!("Disallowed CORS {}", failures.join(", ")),
            )
        };
        let mut response = Response::new(axum::body::Body::from(body_text));
        *response.status_mut() = status;
        let headers = response.headers_mut();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; charset=utf-8"),
        );
        headers.insert(header::VARY, HeaderValue::from_static(PREFLIGHT_VARY));
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_ORIGIN,
            HeaderValue::from_str(&origin).unwrap_or(HeaderValue::from_static("*")),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
            HeaderValue::from_static("true"),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static(PREFLIGHT_ALLOW_METHODS),
        );
        if let Some(requested) = requested_headers {
            if let Ok(value) = HeaderValue::from_str(&requested) {
                headers.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, value);
            }
        }
        headers.insert(
            header::ACCESS_CONTROL_MAX_AGE,
            HeaderValue::from_static("600"),
        );
        return response;
    }

    let mut response = next.run(request).await;
    {
        let headers = response.headers_mut();
        if let Some(origin) = &origin {
            // allow_all_origins + allow_credentials: Starlette
            // overwrites the simple "*" with the explicit origin.
            if let Ok(value) = HeaderValue::from_str(origin) {
                headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, value);
            }
            headers.insert(
                header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
                HeaderValue::from_static("true"),
            );
        }
        // Starlette appends Vary: Origin on every simple response.
        headers.append(header::VARY, HeaderValue::from_static("Origin"));
    }
    response
}

/// Resolve the listen address from an environment lookup: host
/// from `II_RESEARCHER_API_HOST` (default `0.0.0.0`), port from
/// `II_RESEARCHER_API_PORT` or `PORT` (default `8000`).
/// Empty values count as unset. A malformed port is a typed
/// config error naming the key.
pub fn resolve_listen_addr<F: Fn(&str) -> Option<String>>(lookup: F) -> Result<SocketAddr> {
    let host = lookup(HOST_ENV_KEY)
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_HOST.to_string());
    let (port_raw, port_key) = match lookup(PORT_ENV_KEY).filter(|v| !v.trim().is_empty()) {
        Some(raw) => (raw, PORT_ENV_KEY),
        None => match lookup(FALLBACK_PORT_ENV_KEY).filter(|v| !v.trim().is_empty()) {
            Some(raw) => (raw, FALLBACK_PORT_ENV_KEY),
            None => (DEFAULT_PORT.to_string(), PORT_ENV_KEY),
        },
    };
    let port: u16 = port_raw.trim().parse().map_err(|_| {
        ServiceError::config_invalid(port_key, format!("{port_raw:?} is not a valid port"))
    })?;
    format!("{host}:{port}")
        .parse::<SocketAddr>()
        .map_err(|error| ServiceError::config(HOST_ENV_KEY.to_string() + ": " + &error.to_string()))
}

/// Resolve the listen address from the process environment.
pub fn listen_addr_from_env() -> Result<SocketAddr> {
    resolve_listen_addr(|key| std::env::var(key).ok())
}

/// Serve `service` on an already-bound listener until it closes
/// or the task is dropped. Tests bind `127.0.0.1:0` and read the
/// assigned port back from the listener.
pub async fn serve_listener(listener: TcpListener, service: RunService) -> Result<()> {
    axum::serve(listener, build_router(service))
        .await
        .map_err(ServiceError::from)
}

/// Bind `addr` and serve `service` on it (the binary path).
pub async fn serve(addr: SocketAddr, service: RunService) -> Result<()> {
    let listener = TcpListener::bind(addr).await.map_err(ServiceError::from)?;
    serve_listener(listener, service).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::settings::AgentConfig;
    use crate::reasoning::agent::{
        FixedClock, ModelClient, ReportGenerator, ReportType, TurnSleeper,
    };
    use crate::reasoning::stream::{token_channel, RunCancellation, TokenCallback, TokenReceiver};
    use crate::reasoning::trace::Trace;
    use crate::tools::history::ToolHistory;
    use crate::tools::registry::ToolStreamEvent;
    use async_trait::async_trait;
    use serde_json::Value;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::Duration;

    struct NoopSleeper;
    #[async_trait]
    impl TurnSleeper for NoopSleeper {
        async fn sleep(&self, _duration: Duration) {}
    }

    struct FakeModel;
    #[async_trait]
    impl ModelClient for FakeModel {
        async fn complete(
            &self,
            _config: &AgentConfig,
            _trace: &mut Trace,
            _instructions: &str,
            _available_tools: &str,
            _current_date: &str,
            _cancellation: &RunCancellation,
        ) -> Result<String> {
            Ok("terminal answer".to_string())
        }

        async fn stream(
            &self,
            _config: &AgentConfig,
            _trace: &mut Trace,
            _instructions: &str,
            _available_tools: &str,
            _current_date: &str,
            _cancellation: &RunCancellation,
        ) -> Result<TokenReceiver> {
            let (sender, receiver) = token_channel(16);
            tokio::spawn(async move {
                for token in ["reasoning one ", "reasoning two"] {
                    if sender.send(Ok(token.to_string())).await.is_err() {
                        break;
                    }
                }
            });
            Ok(receiver)
        }
    }

    struct FakeReporter;
    #[async_trait]
    impl ReportGenerator for FakeReporter {
        async fn generate(
            &self,
            _tool_history: &mut ToolHistory,
            _trace: &mut Trace,
            _report_type: ReportType,
            stream_event: Option<ToolStreamEvent<'_>>,
            _on_token: Option<TokenCallback<'_>>,
            _cancellation: &RunCancellation,
        ) -> Result<String> {
            if let Some(emit) = stream_event {
                emit(
                    "writing_report",
                    serde_json::json!({ "final_report": "# Report" }),
                );
            }
            Ok("# Report".to_string())
        }

        async fn generate_stream(
            &self,
            tool_history: &mut ToolHistory,
            trace: &mut Trace,
            report_type: ReportType,
            stream_event: Option<ToolStreamEvent<'_>>,
            on_token: Option<TokenCallback<'_>>,
            cancellation: &RunCancellation,
        ) -> Result<String> {
            self.generate(
                tool_history,
                trace,
                report_type,
                stream_event,
                on_token,
                cancellation,
            )
            .await
        }
    }

    fn test_service() -> RunService {
        let reporter: Arc<dyn ReportGenerator> = Arc::new(FakeReporter);
        RunService::new(Arc::new(FakeModel), reporter)
            .unwrap()
            .with_base_config(AgentConfig::default())
            .with_clock(Arc::new(FixedClock::new("Mon, 01 Jan 2024 00:00:00 GMT")))
            .with_sleeper(Arc::new(NoopSleeper))
            .with_inter_turn_delay(Duration::ZERO)
    }

    async fn spawn_server() -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = serve_listener(listener, test_service()).await;
        });
        addr
    }

    fn parse_sse_events(body: &str) -> Vec<Value> {
        body.split("\n\n")
            .filter(|chunk| !chunk.is_empty())
            .map(|chunk| {
                let payload = chunk.strip_prefix("data: ").expect("data frame");
                serde_json::from_str(payload).expect("event JSON")
            })
            .collect()
    }

    #[test]
    fn listen_addr_defaults_to_python_bind() {
        assert_eq!(DEFAULT_HOST, "0.0.0.0");
        assert_eq!(DEFAULT_PORT, 8000);
        let addr = resolve_listen_addr(|_| None).unwrap();
        assert_eq!(addr.to_string(), "0.0.0.0:8000");
    }

    #[test]
    fn listen_addr_env_overrides() {
        let map: HashMap<String, String> = [(HOST_ENV_KEY, "127.0.0.1"), (PORT_ENV_KEY, "8123")]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let addr = resolve_listen_addr(|key| map.get(key).cloned()).unwrap();
        assert_eq!(addr.to_string(), "127.0.0.1:8123");

        let fallback: HashMap<String, String> = [("PORT", "9000")]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let addr = resolve_listen_addr(|key| fallback.get(key).cloned()).unwrap();
        assert_eq!(addr.to_string(), "0.0.0.0:9000");
    }

    #[test]
    fn listen_addr_invalid_port_is_typed_config_error() {
        let error =
            resolve_listen_addr(|key| (key == PORT_ENV_KEY).then(|| "not-a-port".to_string()))
                .unwrap_err();
        assert_eq!(error.kind(), "config");
        assert_eq!(error.to_public_json()["key"], PORT_ENV_KEY);
    }

    #[tokio::test]
    async fn valid_search_streams_sse_with_cors() {
        let addr = spawn_server().await;
        let client = reqwest::Client::new();
        let response = tokio::time::timeout(
            Duration::from_secs(5),
            client
                .get(format!(
                    "http://{addr}/search?question=what+is+rust%3F&is_reasoning=true"
                ))
                .header("Origin", "http://localhost:3000")
                .send(),
        )
        .await
        .expect("response arrives")
        .unwrap();
        assert_eq!(response.status(), 200);
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        assert!(
            content_type.starts_with("text/event-stream"),
            "{content_type}"
        );
        assert_eq!(
            response
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("http://localhost:3000")
        );
        assert_eq!(
            response
                .headers()
                .get("access-control-allow-credentials")
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );

        let mut body = String::new();
        let mut response = response;
        let read = async {
            while let Some(chunk) = response.chunk().await.unwrap() {
                body.push_str(std::str::from_utf8(&chunk).unwrap());
            }
        };
        tokio::time::timeout(Duration::from_secs(5), read)
            .await
            .expect("stream completes");
        let events = parse_sse_events(&body);
        let types: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            types,
            vec!["reasoning", "reasoning", "writing_report", "complete"]
        );
        assert_eq!(
            events[3]["data"],
            serde_json::json!({ "final_report": "# Report" })
        );
    }

    #[tokio::test]
    async fn invalid_search_returns_json_errors_with_cors() {
        let addr = spawn_server().await;
        let client = reqwest::Client::new();

        let missing = client
            .get(format!("http://{addr}/search"))
            .header("Origin", "http://localhost:3000")
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), 200);
        assert_eq!(
            missing
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("http://localhost:3000")
        );
        let body: Value = missing.json().await.unwrap();
        assert_eq!(body, serde_json::json!({ "error": "Question is required" }));

        let malformed = client
            .get(format!("http://{addr}/search?question=q&max_steps=abc"))
            .send()
            .await
            .unwrap();
        let body: Value = malformed.json().await.unwrap();
        assert_eq!(
            body,
            serde_json::json!({ "error": "invalid literal for int() with base 10: 'abc'" })
        );
    }

    #[tokio::test]
    async fn preflight_succeeds_for_browser_origin() {
        let addr = spawn_server().await;
        let client = reqwest::Client::new();
        let response = client
            .request(reqwest::Method::OPTIONS, format!("http://{addr}/search"))
            .header("Origin", "http://localhost:3000")
            .header("Access-Control-Request-Method", "GET")
            .header("Access-Control-Request-Headers", "content-type")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let headers = response.headers();
        assert_eq!(
            headers
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("http://localhost:3000")
        );
        // Starlette expands allow_methods=["*"] to ALL_METHODS.
        assert_eq!(
            headers
                .get("access-control-allow-methods")
                .and_then(|v| v.to_str().ok()),
            Some(PREFLIGHT_ALLOW_METHODS)
        );
        assert_eq!(
            headers
                .get("access-control-allow-headers")
                .and_then(|v| v.to_str().ok()),
            Some("content-type")
        );
        assert_eq!(
            headers
                .get("access-control-allow-credentials")
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );
        assert_eq!(
            headers.get("vary").and_then(|v| v.to_str().ok()),
            Some(PREFLIGHT_VARY)
        );
        assert_eq!(
            headers
                .get("access-control-max-age")
                .and_then(|v| v.to_str().ok()),
            Some("600")
        );
        assert_eq!(response.text().await.unwrap(), "OK");
    }

    #[tokio::test]
    async fn preflight_disallowed_method_is_400_like_starlette() {
        let addr = spawn_server().await;
        let client = reqwest::Client::new();
        let response = client
            .request(reqwest::Method::OPTIONS, format!("http://{addr}/search"))
            .header("Origin", "http://localhost:3000")
            .header("Access-Control-Request-Method", "FROBNICATE")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 400);
        assert_eq!(response.text().await.unwrap(), "Disallowed CORS method");
    }
}
