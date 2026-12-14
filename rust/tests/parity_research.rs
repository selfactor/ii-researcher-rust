//! R88 — report, agent, and stream parity tests.
//!
//! Each test maps one Python baseline case to the Rust public API
//! that ports it. Python sources:
//!
//! * `tests/reasoning/builders/test_report.py` (19 cases)
//! * `tests/reasoning/test_agent.py` (1 case)
//! * `tests/utils/test_stream.py` (5 cases)
//!
//! plus one scripted search → visit → report sequence through the
//! real [`ReasoningAgent`] loop (streaming and non-streaming).
//!
//! Dispositions where the Python shape has no Rust counterpart:
//!
//! * Mocks of the Python `OpenAI` / `AsyncOpenAI` classes become a
//!   local fake implementing the public [`ReportModel`] seam, or a
//!   loopback HTTP stub for the client-level cases
//!   (`_generate_response` / `_generate_stream` and the per-stage
//!   helpers, which have no separate Rust functions: their stages
//!   run inside the basic/advanced assembly (R66/R67) over the
//!   R64 client calls).
//! * `ReportBuilder.stream_event` / `ReportBuilder.config` stored
//!   on the Python instance become per-call callback arguments and
//!   the model bound at construction; `test_init` pins the bound
//!   model's knobs instead.
//! * `mock_trace.to_string.assert_called_once()` becomes an
//!   assertion that the rendered trace text reaches the captured
//!   prompt messages.
//! * Python's `_generate_subtopics_stream` still uses the
//!   non-streaming parse call; the Rust outline parse is likewise
//!   non-streaming in both modes, so the stream and non-stream
//!   subtopics cases share one HTTP path and both assert the
//!   request carries no `stream` key.
//! * Hash-set iteration order in Python references is unstable;
//!   the Rust port sorts within each group (R65), so membership
//!   cases assert exact sorted output.
//! * `StreamManager`'s `asyncio.Queue` becomes a synchronous
//!   channel; queueing is asserted through `try_recv`.
//! * Python patches `asyncio.sleep` for the inter-turn delay; the
//!   Rust loop takes an injectable [`TurnSleeper`] and a zero
//!   delay override.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use ii_researcher::config::settings::{AgentConfig, LlmConfig, ReportConfig};
use ii_researcher::error::{Result, ServiceError};
use ii_researcher::events::{EventMessage, StreamManager};
use ii_researcher::model::transport::{ChatMessage, ModelTransport, TransportConfig};
use ii_researcher::reasoning::agent::{
    FixedClock, ModelClient, ReasoningAgent, ReportGenerator, ReportType, RunOptions, RunRequest,
    TurnSleeper,
};
use ii_researcher::reasoning::stream::{token_channel, RunCancellation, TokenReceiver};
use ii_researcher::reasoning::trace::Trace;
use ii_researcher::report::advanced::{generate_advance_report, generate_advance_report_stream};
use ii_researcher::report::basic::{generate_report, generate_report_stream};
use ii_researcher::report::client::{
    generate_response as client_generate_response, generate_stream as client_generate_stream,
    HttpReportModel, ReportModel, StreamEvent, TokenCallback,
};
use ii_researcher::report::prompts::intro::generate_introduction_messages;
use ii_researcher::report::prompts::outline::generate_subtopics_messages;
use ii_researcher::report::prompts::subtopic::generate_subtopic_report_messages;
use ii_researcher::report::references::{generate_references, generate_references_stream};
use ii_researcher::report::ReportBuilder;
use ii_researcher::tools::history::ToolHistory;
use ii_researcher::tools::registry::{
    page_visit_metadata, web_search_metadata, Tool, ToolArguments, ToolMetadata, ToolRegistry,
};

const DATE: &str = "December 13, 2026";
const FIXED_DATE: &str = "Mon, 01 Jan 2024 00:00:00 GMT";

fn trace_text() -> String {
    Trace::new("Test query", vec![]).to_string(None)
}

fn make_trace() -> Trace {
    Trace::new("Test query", vec![])
}

/// The Python `mock_tool_history` fixture: two visited URLs and
/// two searched entries (query strings in the Python mock).
fn mock_history() -> ToolHistory {
    let mut history = ToolHistory::new();
    history.add_visited_urls(["https://example.com", "https://test.com"]);
    history.add_searched_queries(["search query 1", "search query 2"]);
    history
}

// ---------------------------------------------------------------------------
// Fake report model (the Python `OpenAI` / `AsyncOpenAI` mocks)
// ---------------------------------------------------------------------------

/// Classify a prompt by its system text, as the crate's report
/// test support does, so call order can be asserted exactly.
fn classify(messages: &[ChatMessage]) -> String {
    let system = messages.first().map(|m| m.content.as_str()).unwrap_or("");
    if system.contains("generate a list of subtopics") {
        "subtopics".to_string()
    } else if system.contains("report introduction") {
        "intro".to_string()
    } else if system.contains("detailed report on the subtopic") {
        let user = messages.get(1).map(|m| m.content.as_str()).unwrap_or("");
        let marker = "currently writing the report on the subtopic: ";
        let topic = user
            .split(marker)
            .nth(1)
            .and_then(|rest| rest.split('.').next())
            .unwrap_or("?");
        format!("subtopic:{topic}")
    } else if system.contains("specialized document structuring") {
        "basic".to_string()
    } else {
        "other".to_string()
    }
}

#[derive(Clone)]
struct FakeReportModel {
    calls: Arc<Mutex<Vec<String>>>,
    seen: Arc<Mutex<Vec<Vec<ChatMessage>>>>,
    response: String,
    intro: String,
    stream_chunks: Vec<String>,
    subtopics: Result<Vec<String>>,
    fail_response: bool,
    fail_stream: bool,
}

impl FakeReportModel {
    fn new() -> Self {
        FakeReportModel {
            calls: Arc::new(Mutex::new(Vec::new())),
            seen: Arc::new(Mutex::new(Vec::new())),
            response: "Test report content".to_string(),
            intro: "Test introduction".to_string(),
            stream_chunks: Vec::new(),
            subtopics: Ok(vec!["Topic 1".to_string(), "Topic 2".to_string()]),
            fail_response: false,
            fail_stream: false,
        }
    }

    fn call_log(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }

    fn record(&self, messages: &[ChatMessage], streamed: bool) -> String {
        let kind = classify(messages);
        let suffix = if streamed { ":stream" } else { "" };
        self.calls.lock().unwrap().push(format!("{kind}{suffix}"));
        self.seen.lock().unwrap().push(messages.to_vec());
        kind
    }

    fn canned(&self, kind: &str) -> String {
        if kind == "intro" {
            self.intro.clone()
        } else if let Some(topic) = kind.strip_prefix("subtopic:") {
            format!("SECTION[{topic}]")
        } else {
            self.response.clone()
        }
    }

    fn failing() -> ServiceError {
        ServiceError::upstream(Some("model".to_string()), Some(500), "fake report failure")
    }
}

#[async_trait]
impl ReportModel for FakeReportModel {
    async fn generate_response(&self, messages: &[ChatMessage]) -> Result<String> {
        let kind = self.record(messages, false);
        if self.fail_response {
            return Err(Self::failing());
        }
        Ok(self.canned(&kind))
    }

    async fn generate_stream(
        &self,
        messages: &[ChatMessage],
        callback: Option<TokenCallback<'_>>,
        stream_event: Option<StreamEvent<'_>>,
    ) -> Result<String> {
        let kind = self.record(messages, true);
        if self.fail_stream {
            return Err(Self::failing());
        }
        if self.stream_chunks.is_empty() {
            let text = self.canned(&kind);
            if let Some(on_token) = callback {
                on_token(&text);
            }
            if let Some(emit) = stream_event {
                emit("writing_report", json!({ "final_report": text.clone() }));
            }
            return Ok(text);
        }
        let mut full = String::new();
        for chunk in &self.stream_chunks {
            full.push_str(chunk);
            if let Some(on_token) = callback {
                on_token(chunk);
            }
            if let Some(emit) = stream_event {
                emit("writing_report", json!({ "final_report": full.clone() }));
            }
        }
        Ok(full)
    }

    async fn generate_subtopics(&self, messages: &[ChatMessage]) -> Result<Vec<String>> {
        self.calls.lock().unwrap().push("subtopics".to_string());
        self.seen.lock().unwrap().push(messages.to_vec());
        self.subtopics.clone()
    }
}

// ---------------------------------------------------------------------------
// Loopback HTTP stub (integration tests serve their own stub; the
// crate's transport `test_support` helper is crate-private)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct CapturedRequest {
    path: String,
    body: String,
}

impl CapturedRequest {
    fn json_body(&self) -> Value {
        serde_json::from_str(&self.body).expect("request body is JSON")
    }
}

fn http_response(status: u16, body: &str, content_type: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn completion_body(content: &str) -> String {
    json!({
        "choices": [{ "message": { "content": content }, "finish_reason": "stop" }]
    })
    .to_string()
}

fn sse_body(chunks: &[&str]) -> String {
    let mut body = String::new();
    for chunk in chunks {
        let payload = json!({ "choices": [{ "delta": { "content": chunk } }] });
        body.push_str(&format!("data: {payload}\n\n"));
    }
    body.push_str("data: [DONE]\n\n");
    body
}

/// Serve one HTTP response per connection, in order, capturing
/// each request. The handle resolves with the captured requests
/// once every queued response has been served.
async fn serve_sequence(responses: Vec<Vec<u8>>) -> (SocketAddr, JoinHandle<Vec<CapturedRequest>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let handle = tokio::spawn(async move {
        let mut captured = Vec::new();
        for response in responses {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let mut buffer: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                let read = socket.read(&mut chunk).await.expect("read request");
                assert!(read > 0, "stub saw EOF before complete headers");
                buffer.extend_from_slice(&chunk[..read]);
                if let Some(pos) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let header_text = String::from_utf8_lossy(&buffer[..header_end]).to_string();
            let mut lines = header_text.lines();
            let request_line = lines.next().expect("request line");
            let path = request_line
                .split_whitespace()
                .nth(1)
                .expect("request path")
                .to_string();
            let mut content_length = 0usize;
            for line in lines {
                if let Some((name, value)) = line.split_once(':') {
                    if name.trim().eq_ignore_ascii_case("content-length") {
                        content_length = value.trim().parse().expect("content-length");
                    }
                }
            }
            while buffer.len() < header_end + content_length {
                let read = socket.read(&mut chunk).await.expect("read body");
                assert!(read > 0, "stub saw EOF before complete body");
                buffer.extend_from_slice(&chunk[..read]);
            }
            let body = String::from_utf8_lossy(&buffer[header_end..header_end + content_length])
                .to_string();
            socket.write_all(&response).await.expect("write response");
            socket.shutdown().await.expect("shutdown stub socket");
            captured.push(CapturedRequest { path, body });
        }
        captured
    });
    (addr, handle)
}

fn report_transport(addr: SocketAddr) -> ModelTransport {
    ModelTransport::new(
        TransportConfig::new(format!("http://{addr}/v1"), "test-key")
            .with_timeout(Duration::from_secs(10))
            .with_max_retries(0),
    )
    .expect("transport")
}

fn report_llm() -> LlmConfig {
    LlmConfig {
        report_model: "report-x".to_string(),
        ..Default::default()
    }
}

fn http_report_model(addr: SocketAddr) -> HttpReportModel {
    HttpReportModel::new(report_transport(addr), report_llm())
}

// ---------------------------------------------------------------------------
// tests/utils/test_stream.py
// ---------------------------------------------------------------------------

fn parse_sse_frame(frame: &str) -> Value {
    assert!(frame.starts_with("data: "), "frame: {frame:?}");
    assert!(frame.ends_with("\n\n"), "frame: {frame:?}");
    serde_json::from_str(frame.strip_prefix("data: ").unwrap().trim()).expect("SSE payload is JSON")
}

/// Python: `test_event_message_creation`.
#[test]
fn event_message_creation() {
    let before = ii_researcher::events::epoch_seconds();
    let message = EventMessage::new("test_event", json!({ "key": "value" }));
    let after = ii_researcher::events::epoch_seconds();
    assert_eq!(message.event_type, "test_event");
    assert_eq!(message.data, json!({ "key": "value" }));
    assert!(message.timestamp.is_finite() && (before..=after).contains(&message.timestamp));

    let value = serde_json::to_value(&message).unwrap();
    assert_eq!(value["type"], "test_event");
    assert_eq!(value["data"], json!({ "key": "value" }));
    assert!(value["timestamp"].is_number());
    let mut keys: Vec<&str> = value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["data", "timestamp", "type"]);
}

/// Python: `test_stream_manager_create_event_message`.
#[test]
fn stream_manager_create_event_message() {
    let manager = StreamManager::new();
    manager.create_event_message("test_event", json!({ "key": "value" }));
    let event = manager.try_recv().expect("queued event");
    assert_eq!(event.event_type, "test_event");
    assert_eq!(event.data, json!({ "key": "value" }));
    assert!(event.timestamp.is_finite());
}

/// Python: `test_stream_manager_create_error_event`.
#[test]
fn stream_manager_create_error_event() {
    let manager = StreamManager::new();
    let event_data = parse_sse_frame(&manager.create_error_event("Test error"));
    assert_eq!(event_data["type"], "error");
    assert_eq!(event_data["data"]["message"], "Test error");
    assert!(event_data["timestamp"].is_number());
}

/// Python: `test_stream_manager_create_complete_event`.
#[test]
fn stream_manager_create_complete_event() {
    let manager = StreamManager::new();
    let final_report = json!({ "status": "completed" });
    let event_data = parse_sse_frame(&manager.create_complete_event(final_report.clone()));
    assert_eq!(event_data["type"], "complete");
    assert_eq!(event_data["data"]["final_report"], final_report);
    assert!(event_data["timestamp"].is_number());
}

/// Python: `test_stream_manager_create_close_event`.
#[test]
fn stream_manager_create_close_event() {
    let manager = StreamManager::new();
    let event_data = parse_sse_frame(&manager.create_close_event());
    assert_eq!(event_data["type"], "stream_closed");
    assert_eq!(event_data["data"]["reason"], "Connection closed");
    assert!(event_data["timestamp"].is_number());
}

// ---------------------------------------------------------------------------
// tests/reasoning/builders/test_report.py — TestReportBuilder
// ---------------------------------------------------------------------------

/// Python: `test_init`. The Python builder stores `stream_event`
/// and `config` and constructs sync/async clients; the Rust
/// builder binds one model at construction (callbacks are
/// per-call), so the bound model's report knobs are pinned here.
#[test]
fn report_builder_init_binds_model_and_config_knobs() {
    let llm = LlmConfig {
        report_model: "gpt-4o".to_string(),
        base_url: "http://localhost:4000".to_string(),
        ..Default::default()
    };
    let config = ReportConfig { llm };
    // The builder binds a transport-backed model built from the
    // config (construction only; no request is made).
    let _builder = ReportBuilder::from_config(&config).unwrap();
    let model = HttpReportModel::from_config(&config).unwrap();
    assert_eq!(model.llm().report_model, "gpt-4o");
    assert_eq!(model.llm().base_url, "http://localhost:4000");
    assert_eq!(model.llm(), &config.llm);
}

/// Python: `test_generate_report`.
#[tokio::test]
async fn generate_report_returns_canned_completion() {
    let fake = FakeReportModel::new();
    let mut trace = make_trace();
    let report = generate_report(&fake, &mut trace).await.unwrap();
    assert_eq!(report, "Test report content");
    assert_eq!(fake.call_log(), vec!["basic".to_string()]);
    let seen = fake.seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    // Python asserts `trace.to_string()` was called once; the
    // rendered trace reaches the prompt instead.
    assert!(
        seen[0][1].content.contains("Test query"),
        "{}",
        seen[0][1].content
    );
    assert!(seen[0][1].content.contains("### Original Question"));
}

/// Python: `test_generate_report_error`.
#[tokio::test]
async fn generate_report_error_propagates() {
    let fake = FakeReportModel {
        fail_response: true,
        ..FakeReportModel::new()
    };
    let mut trace = make_trace();
    let error = generate_report(&fake, &mut trace).await.unwrap_err();
    assert_eq!(error.kind(), "upstream");
    assert_eq!(fake.call_log(), vec!["basic".to_string()]);
}

/// Python: `test_generate_report_stream` (chunks `Test ` /
/// `report ` / `content`, callback fired per chunk) plus the
/// cumulative `writing_report` events of R64.
#[tokio::test]
async fn generate_report_stream_forwards_chunks_once() {
    let mut fake = FakeReportModel::new();
    fake.stream_chunks = vec![
        "Test ".to_string(),
        "report ".to_string(),
        "content".to_string(),
    ];
    let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let tokens_cb = tokens.clone();
    let events_cb = events.clone();
    let mut trace = make_trace();
    let report = generate_report_stream(
        &fake,
        &mut trace,
        Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
        Some(&move |kind: &str, data: Value| {
            assert_eq!(kind, "writing_report");
            events_cb
                .lock()
                .unwrap()
                .push(data["final_report"].as_str().unwrap().to_string());
        }),
    )
    .await
    .unwrap();
    assert_eq!(report, "Test report content");
    assert_eq!(*tokens.lock().unwrap(), vec!["Test ", "report ", "content"]);
    assert_eq!(
        *events.lock().unwrap(),
        vec!["Test ", "Test report ", "Test report content"]
    );
    assert_eq!(fake.call_log(), vec!["basic:stream".to_string()]);
}

/// Python: `test_generate_report_stream_error`.
#[tokio::test]
async fn generate_report_stream_error_propagates() {
    let fake = FakeReportModel {
        fail_stream: true,
        ..FakeReportModel::new()
    };
    let mut trace = make_trace();
    let error = generate_report_stream(&fake, &mut trace, None, None)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), "upstream");
    assert_eq!(fake.call_log(), vec!["basic:stream".to_string()]);
}

/// Python: `test_generate_advance_report`.
#[tokio::test]
async fn generate_advance_report_assembles_sections_and_references() {
    let fake = FakeReportModel::new();
    let mut trace = make_trace();
    let report = generate_advance_report(&fake, &mock_history(), &mut trace, DATE)
        .await
        .unwrap();
    assert!(report.contains("Test introduction"), "{report}");
    assert!(report.contains("SECTION[Topic 1]"), "{report}");
    assert!(report.contains("SECTION[Topic 2]"), "{report}");
    assert!(report.contains("## References"), "{report}");
    assert_eq!(
        fake.call_log(),
        vec![
            "subtopics".to_string(),
            "intro".to_string(),
            "subtopic:Topic 1".to_string(),
            "subtopic:Topic 2".to_string()
        ]
    );
    // Accumulated prior content reaches each subtopic prompt:
    // Topic 1 sees only the introduction, Topic 2 sees both.
    let seen = fake.seen.lock().unwrap();
    assert!(seen[2][1]
        .content
        .contains("Content from previous subtopics:\nTest introduction\n"));
    assert!(seen[3][1]
        .content
        .contains("Content from previous subtopics:\nTest introduction\n\nSECTION[Topic 1]\n"));
}

/// Python: `test_generate_advance_report_error`.
#[tokio::test]
async fn generate_advance_report_error_stops_at_outline() {
    let mut fake = FakeReportModel::new();
    fake.subtopics = Err(FakeReportModel::failing());
    let mut trace = make_trace();
    let error = generate_advance_report(&fake, &mock_history(), &mut trace, DATE)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), "upstream");
    assert_eq!(fake.call_log(), vec!["subtopics".to_string()]);
}

/// Python: `test_generate_advance_report_stream`.
#[tokio::test]
async fn generate_advance_report_stream_assembles_sections_and_references() {
    let fake = FakeReportModel::new();
    let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let tokens_cb = tokens.clone();
    let events_cb = events.clone();
    let mut trace = make_trace();
    let report = generate_advance_report_stream(
        &fake,
        &mock_history(),
        &mut trace,
        DATE,
        Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
        Some(&move |kind: &str, data: Value| {
            assert_eq!(kind, "writing_report");
            events_cb
                .lock()
                .unwrap()
                .push(data["final_report"].as_str().unwrap().to_string());
        }),
    )
    .await
    .unwrap();
    assert!(report.contains("Test introduction"), "{report}");
    assert!(report.contains("SECTION[Topic 1]"), "{report}");
    assert!(report.contains("SECTION[Topic 2]"), "{report}");
    assert!(report.contains("## References"), "{report}");
    assert_eq!(
        fake.call_log(),
        vec![
            "subtopics".to_string(),
            "intro:stream".to_string(),
            "subtopic:Topic 1:stream".to_string(),
            "subtopic:Topic 2:stream".to_string()
        ]
    );
    // Each stage forwards its text once; the streaming
    // references then forward one line per unioned entry.
    assert_eq!(
        *tokens.lock().unwrap(),
        vec![
            "Test introduction".to_string(),
            "SECTION[Topic 1]".to_string(),
            "SECTION[Topic 2]".to_string(),
            "- [https://example.com](https://example.com)\n".to_string(),
            "- [https://test.com](https://test.com)\n".to_string(),
            "- [search query 1](search query 1)\n".to_string(),
            "- [search query 2](search query 2)\n".to_string(),
        ]
    );
    assert!(!events.lock().unwrap().is_empty());
}

/// Python: `test_generate_advance_report_stream_error`.
#[tokio::test]
async fn generate_advance_report_stream_error_stops_at_outline() {
    let mut fake = FakeReportModel::new();
    fake.subtopics = Err(FakeReportModel::failing());
    let mut trace = make_trace();
    let error =
        generate_advance_report_stream(&fake, &mock_history(), &mut trace, DATE, None, None)
            .await
            .unwrap_err();
    assert_eq!(error.kind(), "upstream");
    assert_eq!(fake.call_log(), vec!["subtopics".to_string()]);
}

/// Python: `test_generate_introduction_stream`. The Rust stage
/// runs inside the advanced assembly over the R64 streaming
/// client call; here that call is driven directly over a
/// loopback stub with the introduction prompt.
#[tokio::test]
async fn introduction_stream_stage_forwards_single_chunk_once() {
    let (addr, captured) = serve_sequence(vec![http_response(
        200,
        &sse_body(&["Test introduction"]),
        "text/event-stream",
    )])
    .await;
    let model = http_report_model(addr);
    let messages = generate_introduction_messages(&trace_text(), "Test query", DATE);
    let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let tokens_cb = tokens.clone();
    let intro = model
        .generate_stream(
            &messages,
            Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
            None,
        )
        .await
        .unwrap();
    assert_eq!(intro, "Test introduction");
    assert_eq!(
        *tokens.lock().unwrap(),
        vec!["Test introduction".to_string()]
    );
    let captured = captured.await.unwrap();
    assert_eq!(captured.len(), 1);
    let sent = captured[0].json_body();
    assert_eq!(sent["stream"], json!(true));
    assert!(sent["messages"][1]["content"]
        .as_str()
        .unwrap()
        .contains("report introduction on the topic"));
}

/// Python: `test_generate_subtopics_stream` (and, over the same
/// non-streaming Rust parse, `test_generate_subtopics`).
#[tokio::test]
async fn subtopics_stage_decodes_ordered_topics_over_http() {
    let content = json!({ "subtopics": ["Topic 1", "Topic 2"] }).to_string();
    let (addr, captured) = serve_sequence(vec![http_response(
        200,
        &completion_body(&content),
        "application/json",
    )])
    .await;
    let model = http_report_model(addr);
    let messages = generate_subtopics_messages(&trace_text(), "Test query");
    let subtopics = model.generate_subtopics(&messages).await.unwrap();
    assert_eq!(
        subtopics,
        vec!["Topic 1".to_string(), "Topic 2".to_string()]
    );
    let captured = captured.await.unwrap();
    let sent = captured[0].json_body();
    assert_eq!(
        sent["response_format"]["json_schema"]["name"],
        json!("Subtopics")
    );
    assert!(
        sent.get("stream").is_none(),
        "parse call is non-streaming: {sent}"
    );
}

/// Python: `test_generate_subtopic_report_stream`.
#[tokio::test]
async fn subtopic_report_stream_stage_forwards_single_chunk_once() {
    let (addr, captured) = serve_sequence(vec![http_response(
        200,
        &sse_body(&["Test subtopic content"]),
        "text/event-stream",
    )])
    .await;
    let model = http_report_model(addr);
    let outline = vec!["Topic 1".to_string(), "Topic 2".to_string()];
    let messages = generate_subtopic_report_messages(
        &trace_text(),
        "Previous content",
        &outline,
        "Test Topic",
        "Test query",
        DATE,
    );
    let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let tokens_cb = tokens.clone();
    let content = model
        .generate_stream(
            &messages,
            Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
            None,
        )
        .await
        .unwrap();
    assert_eq!(content, "Test subtopic content");
    assert_eq!(
        *tokens.lock().unwrap(),
        vec!["Test subtopic content".to_string()]
    );
    let captured = captured.await.unwrap();
    let sent = captured[0].json_body();
    assert!(sent["messages"][1]["content"]
        .as_str()
        .unwrap()
        .contains("Content from previous subtopics:\nPrevious content\n"));
}

/// Python: `test_generate_references_stream`.
#[test]
fn generate_references_stream_emits_header_lines_and_cumulative_events() {
    let history = mock_history();
    let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let events: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
    let tokens_cb = tokens.clone();
    let events_cb = events.clone();
    let references = generate_references_stream(
        &history,
        Some(move |line: &str| tokens_cb.lock().unwrap().push(line.to_string())),
        Some(move |kind: &str, data: Value| {
            events_cb.lock().unwrap().push((kind.to_string(), data));
        }),
    );
    assert!(references.contains("## References"), "{references}");
    assert!(references.contains("https://example.com"), "{references}");
    assert!(references.contains("https://test.com"), "{references}");
    assert!(references.contains("search query 1"), "{references}");
    assert!(references.contains("search query 2"), "{references}");
    // Streaming references union both collections (sorted), one
    // callback per line after the header-only stream event.
    assert_eq!(
        *tokens.lock().unwrap(),
        vec![
            "- [https://example.com](https://example.com)\n".to_string(),
            "- [https://test.com](https://test.com)\n".to_string(),
            "- [search query 1](search query 1)\n".to_string(),
            "- [search query 2](search query 2)\n".to_string(),
        ]
    );
    let events = events.lock().unwrap().clone();
    assert!(
        events.len() >= 2,
        "header event plus per-line events: {events:?}"
    );
    assert_eq!(events[0].0, "writing_report");
    assert_eq!(
        events[0].1,
        json!({ "final_report": "\n\n\n## References\n\n" })
    );
    assert_eq!(
        events.last().unwrap().1["final_report"].as_str().unwrap(),
        references
    );
}

/// Python: `test_generate_stream` (the `_generate_stream` helper).
#[tokio::test]
async fn client_generate_stream_forwards_and_emits_cumulative_chunks() {
    let (addr, captured) = serve_sequence(vec![http_response(
        200,
        &sse_body(&["Test ", "stream ", "content"]),
        "text/event-stream",
    )])
    .await;
    let transport = report_transport(addr);
    let llm = report_llm();
    let messages = vec![
        ChatMessage::new("system", "sys"),
        ChatMessage::new("user", "usr"),
    ];
    let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let events: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let tokens_cb = tokens.clone();
    let events_cb = events.clone();
    let content = client_generate_stream(
        &transport,
        &llm,
        &messages,
        Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
        Some(&move |kind: &str, data: Value| {
            assert_eq!(kind, "writing_report");
            events_cb.lock().unwrap().push(data);
        }),
    )
    .await
    .unwrap();
    assert_eq!(content, "Test stream content");
    assert_eq!(*tokens.lock().unwrap(), vec!["Test ", "stream ", "content"]);
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            json!({ "final_report": "Test " }),
            json!({ "final_report": "Test stream " }),
            json!({ "final_report": "Test stream content" }),
        ]
    );
    let captured = captured.await.unwrap();
    let sent = captured[0].json_body();
    assert_eq!(sent["model"], json!("report-x"));
    assert_eq!(sent["stream"], json!(true));
}

/// Python: `test_generate_response` (the `_generate_response` helper).
#[tokio::test]
async fn client_generate_response_returns_first_choice() {
    let (addr, captured) = serve_sequence(vec![http_response(
        200,
        &completion_body("Test response content"),
        "application/json",
    )])
    .await;
    let transport = report_transport(addr);
    let llm = report_llm();
    let messages = vec![
        ChatMessage::new("system", "sys"),
        ChatMessage::new("user", "usr"),
    ];
    let response = client_generate_response(&transport, &llm, &messages)
        .await
        .unwrap();
    assert_eq!(response, "Test response content");
    let captured = captured.await.unwrap();
    assert_eq!(captured[0].path, "/v1/chat/completions");
    let sent = captured[0].json_body();
    assert_eq!(sent["model"], json!("report-x"));
    assert!(
        sent.get("stream").is_none(),
        "normal call has no stream key: {sent}"
    );
}

/// Python: `test_generate_introduction`.
#[tokio::test]
async fn introduction_stage_returns_first_choice_over_http() {
    let (addr, captured) = serve_sequence(vec![http_response(
        200,
        &completion_body("Test introduction content"),
        "application/json",
    )])
    .await;
    let model = http_report_model(addr);
    let messages = generate_introduction_messages(&trace_text(), "Test query", DATE);
    let intro = model.generate_response(&messages).await.unwrap();
    assert_eq!(intro, "Test introduction content");
    let captured = captured.await.unwrap();
    let sent = captured[0].json_body();
    assert!(sent["messages"][1]["content"]
        .as_str()
        .unwrap()
        .contains("report introduction on the topic"));
}

/// Python: `test_generate_subtopic_report`.
#[tokio::test]
async fn subtopic_report_stage_returns_first_choice_over_http() {
    let (addr, captured) = serve_sequence(vec![http_response(
        200,
        &completion_body("Test subtopic report content"),
        "application/json",
    )])
    .await;
    let model = http_report_model(addr);
    let outline = vec!["Topic 1".to_string(), "Topic 2".to_string()];
    let messages = generate_subtopic_report_messages(
        &trace_text(),
        "Previous content",
        &outline,
        "Test Topic",
        "Test query",
        DATE,
    );
    let content = model.generate_response(&messages).await.unwrap();
    assert_eq!(content, "Test subtopic report content");
    let captured = captured.await.unwrap();
    let sent = captured[0].json_body();
    assert!(sent["messages"][1]["content"]
        .as_str()
        .unwrap()
        .contains("currently writing the report on the subtopic: Test Topic."));
}

/// Python: `test_generate_references`.
#[test]
fn generate_references_non_streaming_keeps_separate_groups() {
    let references = generate_references(&mock_history());
    assert!(references.contains("## References"), "{references}");
    assert!(references.contains("https://example.com"), "{references}");
    assert!(references.contains("https://test.com"), "{references}");
    assert!(references.contains("search query 1"), "{references}");
    assert!(references.contains("search query 2"), "{references}");
    // Non-streaming keeps visited then searched as separate
    // sorted groups (R65); the exact string is pinned.
    assert_eq!(
        references,
        "\n\n\n## References\n\n\
         - [https://example.com](https://example.com)\n\
         - [https://test.com](https://test.com)\n\
         - [search query 1](search query 1)\n\
         - [search query 2](search query 2)\n"
    );
}

// ---------------------------------------------------------------------------
// tests/reasoning/test_agent.py + scripted search → visit → report
// ---------------------------------------------------------------------------

struct NoopSleeper;

#[async_trait]
impl TurnSleeper for NoopSleeper {
    async fn sleep(&self, _duration: Duration) {}
}

/// Scripted reasoning model mirroring the Python
/// `MockOpenAIClient`: ordered canned responses, streaming
/// split into 5-character tokens. Every call records the
/// rendered trace it was shown.
#[derive(Default)]
struct ScriptedModel {
    responses: Mutex<VecDeque<String>>,
    complete_calls: AtomicUsize,
    stream_calls: AtomicUsize,
    traces_seen: Mutex<Vec<String>>,
}

impl ScriptedModel {
    fn new(responses: &[&str]) -> Arc<ScriptedModel> {
        Arc::new(ScriptedModel {
            responses: Mutex::new(responses.iter().map(|s| s.to_string()).collect()),
            ..Default::default()
        })
    }

    fn next_response(&self) -> String {
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| "terminal answer".to_string())
    }
}

#[async_trait]
impl ModelClient for ScriptedModel {
    async fn complete(
        &self,
        _config: &AgentConfig,
        trace: &mut Trace,
        instructions: &str,
        _available_tools: &str,
        _current_date: &str,
        _cancellation: &RunCancellation,
    ) -> Result<String> {
        self.complete_calls.fetch_add(1, Ordering::SeqCst);
        self.traces_seen
            .lock()
            .unwrap()
            .push(trace.to_string(Some(instructions)));
        Ok(self.next_response())
    }

    async fn stream(
        &self,
        _config: &AgentConfig,
        trace: &mut Trace,
        instructions: &str,
        _available_tools: &str,
        _current_date: &str,
        _cancellation: &RunCancellation,
    ) -> Result<TokenReceiver> {
        self.stream_calls.fetch_add(1, Ordering::SeqCst);
        self.traces_seen
            .lock()
            .unwrap()
            .push(trace.to_string(Some(instructions)));
        let response = self.next_response();
        let tokens: Vec<String> = response
            .chars()
            .collect::<Vec<_>>()
            .chunks(5)
            .map(|chunk| chunk.iter().collect::<String>())
            .collect();
        let (sender, receiver) = token_channel(64);
        tokio::spawn(async move {
            for token in tokens {
                if sender.send(Ok(token)).await.is_err() {
                    break;
                }
            }
        });
        Ok(receiver)
    }
}

/// Recording tool: logs each execution (name + JSON arguments),
/// optionally records one URL into the run history like the real
/// tools do, and returns a canned result.
struct RecordingTool {
    metadata: ToolMetadata,
    log: Arc<Mutex<Vec<String>>>,
    result: String,
    searched_url: Option<String>,
    visited_url: Option<String>,
}

#[async_trait]
impl Tool for RecordingTool {
    fn metadata(&self) -> &ToolMetadata {
        &self.metadata
    }

    async fn execute(
        &self,
        tool_history: Option<&mut ToolHistory>,
        arguments: &ToolArguments,
        _config: &AgentConfig,
    ) -> Result<String> {
        self.log.lock().unwrap().push(format!(
            "exec:{}:{}",
            self.metadata.name,
            arguments.to_json_value()
        ));
        if let Some(history) = tool_history {
            if let Some(url) = &self.searched_url {
                history.add_searched_queries([url.clone()]);
            }
            if let Some(url) = &self.visited_url {
                history.add_visited_urls([url.clone()]);
            }
        }
        Ok(self.result.clone())
    }
}

/// Reporter stub mirroring the Python `AsyncMock` report
/// builder: counts calls and returns a fixed report.
#[derive(Default, Clone)]
struct FixedReporter {
    calls: Arc<AtomicUsize>,
    report: String,
    seen_types: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl ReportGenerator for FixedReporter {
    async fn generate(
        &self,
        _tool_history: &mut ToolHistory,
        _trace: &mut Trace,
        report_type: ReportType,
        _stream_event: Option<ii_researcher::tools::registry::ToolStreamEvent<'_>>,
        _on_token: Option<ii_researcher::reasoning::stream::TokenCallback<'_>>,
        _cancellation: &RunCancellation,
    ) -> Result<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen_types
            .lock()
            .unwrap()
            .push(report_type.as_str().to_string());
        Ok(self.report.clone())
    }

    async fn generate_stream(
        &self,
        tool_history: &mut ToolHistory,
        trace: &mut Trace,
        report_type: ReportType,
        stream_event: Option<ii_researcher::tools::registry::ToolStreamEvent<'_>>,
        on_token: Option<ii_researcher::reasoning::stream::TokenCallback<'_>>,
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

fn agent_options(registry: ToolRegistry) -> RunOptions {
    RunOptions {
        base_config: Some(AgentConfig::default()),
        registry: Some(registry),
        clock: Some(Arc::new(FixedClock::new(FIXED_DATE))),
        sleeper: Some(Arc::new(NoopSleeper)),
        ..Default::default()
    }
}

/// Python: `test_agent_with_streaming`. The Python mock model
/// cycles two responses (search action, then terminal answer),
/// the mock tool returns `Mock tool response streamed` with
/// suffix `Tool suffix`, and the mocked report builder returns
/// `Mock final report`.
#[tokio::test]
async fn agent_with_streaming_returns_report_and_fires_tokens() {
    let model = ScriptedModel::new(&[
        "I'll search for information to help with your question.\n```py\nweb_search(queries=[\"example query\"])\n```<end_code>",
        "Based on my research, here's the answer to your question.",
    ]);
    let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let tool = RecordingTool {
        metadata: ToolMetadata::new("web_search").with_suffix("Tool suffix"),
        log: log.clone(),
        result: "Mock tool response streamed".to_string(),
        searched_url: None,
        visited_url: None,
    };
    let mut registry = ToolRegistry::new();
    registry.register(Arc::new(tool)).unwrap();
    let reporter = FixedReporter {
        report: "Mock final report".to_string(),
        ..FixedReporter::default()
    };
    let mut agent = ReasoningAgent::new(
        "What is an example question?",
        model.clone(),
        Arc::new(reporter.clone()),
        agent_options(registry),
        RunRequest {
            report_type: ReportType::Advanced,
            inter_turn_delay: Some(Duration::ZERO),
            ..Default::default()
        },
    )
    .unwrap();

    let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let tokens_cb = tokens.clone();
    let result = agent
        .run(
            Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
            true,
        )
        .await
        .unwrap();

    assert_eq!(result, "Mock final report");
    assert!(
        !tokens.lock().unwrap().is_empty(),
        "on_token fired while streaming"
    );
    assert_eq!(reporter.calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        *reporter.seen_types.lock().unwrap(),
        vec!["advanced".to_string()]
    );
    assert_eq!(model.stream_calls.load(Ordering::SeqCst), 2);
    assert_eq!(model.complete_calls.load(Ordering::SeqCst), 0);
    let log = log.lock().unwrap().clone();
    assert_eq!(log.len(), 1, "{log:?}");
    assert!(
        log[0].contains("\"queries\":[\"example query\"]"),
        "{}",
        log[0]
    );
    assert!(
        log[0].contains("\"question\":\"What is an example question?\""),
        "run question injected: {}",
        log[0]
    );
    // Trace: action turn with result + suffix, terminal turn,
    // final report turn.
    assert_eq!(agent.trace.turns.len(), 3);
    assert_eq!(
        agent.trace.turns[0].action_result,
        "Mock tool response streamed"
    );
    assert_eq!(agent.trace.turns[0].suffix.as_deref(), Some("Tool suffix"));
    assert!(agent.trace.turns[1].output.is_last);
}

/// One scripted search → visit → report sequence through the
/// real [`ReasoningAgent`] loop: the model asks for
/// `web_search`, then `page_visit`, then answers; the real
/// report builder (over a fake report model) writes the report.
struct SequenceFixture {
    agent: ReasoningAgent,
    model: Arc<ScriptedModel>,
    fake_report: FakeReportModel,
    order: Arc<Mutex<Vec<String>>>,
    events: Arc<Mutex<Vec<(String, Value)>>>,
}

fn sequence_fixture() -> SequenceFixture {
    let model = ScriptedModel::new(&[
        "I'll search first.\n```py\nweb_search(queries=[\"rust async\"])\n```<end_code>",
        "Now I'll visit the top result.\n```py\npage_visit(urls=[\"https://example.com/rust\"])\n```<end_code>",
        "Based on the visited page, here is the answer.",
    ]);
    let order: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let search_tool = RecordingTool {
        metadata: web_search_metadata(),
        log: order.clone(),
        result: "Query: rust async\nOutput 1:\nTitle: Rust Async\nURL: https://example.com/rust\nSnippet: Async Rust in depth\n".to_string(),
        searched_url: Some("https://example.com/rust".to_string()),
        visited_url: None,
    };
    let visit_tool = RecordingTool {
        metadata: page_visit_metadata(),
        log: order.clone(),
        result: "Title: Rust Async\nURL: https://example.com/rust\nContent: Async Rust in depth content.\n".to_string(),
        searched_url: None,
        visited_url: Some("https://example.com/rust".to_string()),
    };
    let mut registry = ToolRegistry::new();
    registry.register(Arc::new(visit_tool)).unwrap();
    registry.register(Arc::new(search_tool)).unwrap();

    let fake_report = FakeReportModel {
        response: "# Rust async report".to_string(),
        ..FakeReportModel::new()
    };
    let builder = ReportBuilder::new(Arc::new(fake_report.clone()));
    let reporter: Arc<dyn ReportGenerator> = Arc::new(builder);

    let events: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
    let events_cb = events.clone();
    let order_cb = order.clone();
    let stream_event: ii_researcher::reasoning::agent::StreamEventFn =
        Arc::new(move |kind: &str, data: Value| {
            order_cb.lock().unwrap().push(format!(
                "event:{kind}:{}",
                data["name"].as_str().unwrap_or("?")
            ));
            events_cb.lock().unwrap().push((kind.to_string(), data));
        });

    let agent = ReasoningAgent::new(
        "How does async Rust work?",
        model.clone(),
        reporter,
        agent_options(registry),
        RunRequest {
            report_type: ReportType::Basic,
            stream_event: Some(stream_event),
            inter_turn_delay: Some(Duration::ZERO),
            ..Default::default()
        },
    )
    .unwrap();
    SequenceFixture {
        agent,
        model,
        fake_report,
        order,
        events,
    }
}

#[tokio::test]
async fn scripted_search_visit_report_sequence_streaming() {
    let mut fixture = sequence_fixture();
    let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let tokens_cb = tokens.clone();
    let result = fixture
        .agent
        .run(
            Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
            true,
        )
        .await
        .unwrap();

    assert_eq!(result, "# Rust async report");
    assert_eq!(fixture.model.stream_calls.load(Ordering::SeqCst), 3);
    assert_eq!(fixture.model.complete_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        fixture.fake_report.call_log(),
        vec!["basic:stream".to_string()]
    );
    let joined: String = tokens.lock().unwrap().join("");
    assert!(joined.contains("web_search"), "{joined}");
    assert!(joined.contains("page_visit"), "{joined}");

    // Tool events fire before each execution, in sequence order.
    let order = fixture.order.lock().unwrap().clone();
    assert_eq!(
        order
            .iter()
            .map(|e| e.split(':').take(2).collect::<Vec<_>>().join(":"))
            .collect::<Vec<_>>(),
        vec![
            "event:tool".to_string(),
            "exec:web_search".to_string(),
            "event:tool".to_string(),
            "exec:page_visit".to_string(),
            "event:writing_report".to_string(),
        ],
        "{order:?}"
    );
    let events = fixture.events.lock().unwrap().clone();
    let events: Vec<(String, Value)> = events
        .into_iter()
        .filter(|(kind, _)| kind == "tool")
        .collect();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].1["name"], json!("web_search"));
    assert_eq!(events[0].1["arguments"]["queries"], json!(["rust async"]));
    assert_eq!(
        events[0].1["arguments"]["question"],
        json!("How does async Rust work?")
    );
    assert_eq!(events[1].1["name"], json!("page_visit"));
    assert_eq!(
        events[1].1["arguments"]["urls"],
        json!(["https://example.com/rust"])
    );
    assert_eq!(
        events[1].1["arguments"]["question"],
        json!("How does async Rust work?")
    );

    // Trace carries both tool results with their suffixes, the
    // terminal turn, and the appended report turn.
    let agent = &fixture.agent;
    assert_eq!(agent.trace.turns.len(), 4);
    assert!(agent.trace.turns[0]
        .action_result
        .contains("Async Rust in depth"));
    assert_eq!(
        agent.trace.turns[0].suffix.as_deref(),
        Some(ii_researcher::tools::web_search::SUFFIX)
    );
    assert!(agent.trace.turns[1]
        .action_result
        .contains("Async Rust in depth content."));
    assert_eq!(
        agent.trace.turns[1].suffix.as_deref(),
        Some(ii_researcher::tools::page_visit::SUFFIX)
    );
    assert!(agent.trace.turns[2].output.is_last);
    assert_eq!(agent.trace.turns[3].output.raw, "# Rust async report");

    // Later model calls see earlier tool results in the trace,
    // and run history records the searched and visited URL.
    let seen = fixture.model.traces_seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 3);
    assert!(seen[1].contains("Async Rust in depth"), "{}", seen[1]);
    assert!(
        seen[2].contains("Async Rust in depth content."),
        "{}",
        seen[2]
    );
    assert!(agent
        .tool_history
        .get_searched_queries()
        .contains("https://example.com/rust"));
    assert!(agent
        .tool_history
        .get_visited_urls()
        .contains("https://example.com/rust"));
}

#[tokio::test]
async fn scripted_search_visit_report_sequence_non_streaming() {
    let mut fixture = sequence_fixture();
    let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let tokens_cb = tokens.clone();
    let result = fixture
        .agent
        .run(
            Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
            false,
        )
        .await
        .unwrap();

    assert_eq!(result, "# Rust async report");
    assert!(
        tokens.lock().unwrap().is_empty(),
        "non-streaming fires no tokens"
    );
    assert_eq!(fixture.model.complete_calls.load(Ordering::SeqCst), 3);
    assert_eq!(fixture.fake_report.call_log(), vec!["basic".to_string()]);
    assert_eq!(fixture.agent.trace.turns.len(), 4);
    assert!(fixture
        .agent
        .tool_history
        .get_visited_urls()
        .contains("https://example.com/rust"));
}
