//! R89 — existing frontend SSE consumption.
//!
//! Sources: `frontend/app/page.tsx` (`EventSource.onmessage`
//! switch) and `frontend/typings/agent.ts` (`ThoughtType`).
//! The Rust HTTP server (R80, `GET /search`) is started on a
//! loopback port with a scripted model and stub tools; its
//! frames are fed, in small byte slices, through an
//! EventSource-compatible decoder (SSE line/field parsing:
//! `data:` accumulation, comment/`id:`/`retry:` handling, blank
//! line dispatch, named events delivered by type rather than to
//! `onmessage`). A replica of the page's `onmessage` switch then
//! consumes the delivered messages exactly as the browser page
//! does, and the test asserts:
//!
//! * the exact `arguments` (tool), `reasoning`, and
//!   `final_report` keys the page reads, with no extra keys;
//! * terminal behavior: one `complete` event last, closing the
//!   source, with no `stream_closed` after it;
//! * no invented source events: every emitted `type` is one the
//!   real producer can send (`reasoning`, `tool`,
//!   `writing_report`, `complete` — plus `error` /
//!   `stream_closed` on failure). In particular the server never
//!   emits `start`, `step`, `step_completed`, `knowledge`,
//!   `thinking`, `search`, `visit`, `draft_answer`,
//!   `generating_report`, `eval_answer`, or `search_results`,
//!   so the page's `visit` results branch stays unused, exactly
//!   as against the Python baseline (no producer emits those
//!   types on either side).
//!
//! Dispositions:
//!
//! * The page reads `data.data.timestamp` for tool thoughts
//!   (undefined against both baselines; the envelope
//!   `timestamp` is what the producer sends). The replica reads
//!   the envelope timestamp and the test pins it numeric.
//! * Browser `EventSource` auto-reconnect/`onerror` transport
//!   behavior is out of scope: the decoder ends at the final
//!   frame, and the failure case asserts the `error` +
//!   `stream_closed` frames the producer sends over the socket.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::net::TcpListener;

use ii_researcher::config::settings::AgentConfig;
use ii_researcher::error::{Result, ServiceError};
use ii_researcher::http::serve_listener;
use ii_researcher::model::transport::ChatMessage;
use ii_researcher::reasoning::agent::{
    FixedClock, ModelClient, ReportType, RunService, TurnSleeper,
};
use ii_researcher::reasoning::stream::{token_channel, RunCancellation, TokenReceiver};
use ii_researcher::reasoning::trace::Trace;
use ii_researcher::report::basic::generate_report_stream;
use ii_researcher::report::client::{ReportModel, StreamEvent, TokenCallback};
use ii_researcher::tools::history::ToolHistory;
use ii_researcher::tools::registry::{
    web_search_metadata, Tool, ToolArguments, ToolMetadata, ToolRegistry,
};

// ---------------------------------------------------------------------------
// EventSource-compatible SSE decoder
// ---------------------------------------------------------------------------

/// One dispatched SSE message, as delivered to `onmessage` (for
/// the default `message` type) or to a named-type listener.
#[derive(Debug, Clone, PartialEq)]
struct SseMessage {
    /// Event type: the `event:` field value, or `message`.
    event_type: String,
    /// Accumulated `data:` payload with the trailing newline
    /// removed, per the SSE dispatch rules.
    data: String,
}

/// Incremental decoder mirroring the browser `EventSource`
/// parsing algorithm closely enough for this producer: lines
/// end at LF, CR, or CRLF; a blank line dispatches; `data:`
/// lines append value + LF; one leading space after the colon
/// is stripped; lines starting with `:` are comments; fields
/// without a colon use the whole line as the field name with an
/// empty value; unknown fields are ignored. Bytes are buffered
/// so frames split across chunks (including mid-line and
/// mid-UTF-8) dispatch only when complete.
#[derive(Default)]
struct EventSourceDecoder {
    buffer: Vec<u8>,
    data: String,
    event_type: String,
}

impl EventSourceDecoder {
    fn feed(&mut self, bytes: &[u8]) -> Vec<SseMessage> {
        self.buffer.extend_from_slice(bytes);
        let mut messages = Vec::new();
        loop {
            let Some(line_end) = self.line_end() else {
                break;
            };
            let mut raw: Vec<u8> = self.buffer.drain(..line_end).collect();
            while matches!(raw.last(), Some(b'\n' | b'\r')) {
                raw.pop();
            }
            let line = String::from_utf8_lossy(&raw).into_owned();
            if line.is_empty() {
                if let Some(message) = self.dispatch() {
                    messages.push(message);
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix(':') {
                let _ = rest; // comment: ignored
                continue;
            }
            let (field, value) = match line.split_once(':') {
                Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
                None => (line.as_str(), ""),
            };
            match field {
                "data" => {
                    self.data.push_str(value);
                    self.data.push('\n');
                }
                "event" => self.event_type = value.to_string(),
                // id / retry / unknown fields do not affect
                // message delivery for this consumer.
                _ => {}
            }
        }
        messages
    }

    /// Byte length of the first complete line including its
    /// terminator; `None` when the buffer holds only a partial
    /// line. A trailing CR is held back because the next byte
    /// may complete a CRLF pair.
    fn line_end(&self) -> Option<usize> {
        let pos = self
            .buffer
            .iter()
            .position(|b| *b == b'\n' || *b == b'\r')?;
        if self.buffer[pos] == b'\r' && pos + 1 == self.buffer.len() {
            return None;
        }
        if self.buffer[pos] == b'\r' && self.buffer.get(pos + 1) == Some(&b'\n') {
            Some(pos + 2)
        } else {
            Some(pos + 1)
        }
    }

    fn dispatch(&mut self) -> Option<SseMessage> {
        if self.data.is_empty() && self.event_type.is_empty() {
            return None;
        }
        let mut data = std::mem::take(&mut self.data);
        if data.ends_with('\n') {
            data.pop();
        }
        let event_type = if self.event_type.is_empty() {
            "message".to_string()
        } else {
            std::mem::take(&mut self.event_type)
        };
        Some(SseMessage { event_type, data })
    }
}

// ---------------------------------------------------------------------------
// Replica of the page's `EventSource.onmessage` switch
// (frontend/app/page.tsx), reduced to the state it drives.
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct FrontendState {
    searches: Vec<Value>,
    tool_visits: Vec<Value>,
    reasoning_entries: Vec<String>,
    streamed_response: String,
    is_streaming_thought: bool,
    visit_branch_hits: usize,
    unknowns: Vec<Value>,
    closed: bool,
    complete_count: usize,
}

impl Default for FrontendState {
    fn default() -> Self {
        FrontendState {
            searches: Vec::new(),
            tool_visits: Vec::new(),
            reasoning_entries: vec![String::new()],
            streamed_response: String::new(),
            is_streaming_thought: true,
            visit_branch_hits: 0,
            unknowns: Vec::new(),
            closed: false,
            complete_count: 0,
        }
    }
}

impl FrontendState {
    /// Mirror of `eventSource.onmessage`: `data` is the parsed
    /// JSON of the SSE payload.
    fn on_message(&mut self, data: &Value) {
        match data["type"].as_str().unwrap_or("") {
            // start | step | step_completed | knowledge: no-op.
            "start" | "step" | "step_completed" | "knowledge" => {}
            "tool" => {
                match data["data"]["name"].as_str().unwrap_or("") {
                    "web_search" => self
                        .searches
                        .push(data["data"]["arguments"]["queries"].clone()),
                    "page_visit" => self
                        .tool_visits
                        .push(data["data"]["arguments"]["urls"].clone()),
                    _ => {}
                }
                self.reasoning_entries.push(String::new());
            }
            "reasoning" => {
                let token = data["data"]["reasoning"].as_str().unwrap_or("");
                if let Some(last) = self.reasoning_entries.last_mut() {
                    last.push_str(token);
                }
            }
            "visit" => {
                self.visit_branch_hits += 1;
            }
            "writing_report" => {
                self.is_streaming_thought = false;
                self.streamed_response = data["data"]["final_report"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
            }
            "complete" => {
                self.complete_count += 1;
                self.streamed_response = data["data"]["final_report"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                self.closed = true;
            }
            _ => self.unknowns.push(data.clone()),
        }
    }
}

/// Every `ThoughtType` value from `frontend/typings/agent.ts`
/// the producer must never invent, plus the failure terminals.
const INVENTED_TYPES: &[&str] = &[
    "start",
    "step",
    "step_completed",
    "knowledge",
    "thinking",
    "search",
    "visit",
    "draft_answer",
    "generating_report",
    "eval_answer",
    "search_results",
];

fn assert_envelope(event: &Value) {
    let keys: Vec<&str> = event
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(
        sorted,
        vec!["data", "timestamp", "type"],
        "envelope keys: {event}"
    );
    assert!(event["timestamp"].is_number(), "timestamp numeric: {event}");
}

fn data_keys(event: &Value) -> Vec<String> {
    let mut keys: Vec<String> = event["data"]
        .as_object()
        .expect("data object")
        .keys()
        .cloned()
        .collect();
    keys.sort();
    keys
}

// ---------------------------------------------------------------------------
// Scripted model, stub tools, and streaming reporter
// ---------------------------------------------------------------------------

struct NoopSleeper;

#[async_trait]
impl TurnSleeper for NoopSleeper {
    async fn sleep(&self, _duration: Duration) {}
}

enum ModelMode {
    Scripted(Vec<Vec<String>>),
    Failing,
}

/// Reasoning model replaying queued token lists, one list per
/// turn; `Failing` emits one upstream error token.
struct ScriptedModel {
    mode: ModelMode,
    next: Mutex<usize>,
}

impl ScriptedModel {
    fn scripted(turns: Vec<Vec<String>>) -> Arc<ScriptedModel> {
        Arc::new(ScriptedModel {
            mode: ModelMode::Scripted(turns),
            next: Mutex::new(0),
        })
    }

    fn failing() -> Arc<ScriptedModel> {
        Arc::new(ScriptedModel {
            mode: ModelMode::Failing,
            next: Mutex::new(0),
        })
    }
}

#[async_trait]
impl ModelClient for ScriptedModel {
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
        match &self.mode {
            ModelMode::Scripted(turns) => {
                let mut index = self.next.lock().unwrap();
                let tokens = turns.get(*index).cloned().unwrap_or_default();
                *index += 1;
                drop(index);
                tokio::spawn(async move {
                    for token in tokens {
                        if sender.send(Ok(token)).await.is_err() {
                            break;
                        }
                    }
                });
            }
            ModelMode::Failing => {
                tokio::spawn(async move {
                    let _ = sender
                        .send(Err(ServiceError::upstream(
                            None,
                            Some(503),
                            "model exploded",
                        )))
                        .await;
                });
            }
        }
        Ok(receiver)
    }
}

/// Stub tool returning fixed text under real built-in metadata.
struct StubTool {
    metadata: ToolMetadata,
    result: String,
}

#[async_trait]
impl Tool for StubTool {
    fn metadata(&self) -> &ToolMetadata {
        &self.metadata
    }

    async fn execute(
        &self,
        _tool_history: Option<&mut ToolHistory>,
        _arguments: &ToolArguments,
        _config: &AgentConfig,
    ) -> Result<String> {
        Ok(self.result.clone())
    }
}

/// Report model replaying fixed streaming chunks through the
/// R64 contract (token callback, then cumulative
/// `writing_report` event, per chunk).
struct ChunkReporterModel {
    chunks: Vec<String>,
}

#[async_trait]
impl ReportModel for ChunkReporterModel {
    async fn generate_response(&self, _messages: &[ChatMessage]) -> Result<String> {
        Ok(self.chunks.concat())
    }

    async fn generate_stream(
        &self,
        _messages: &[ChatMessage],
        callback: Option<TokenCallback<'_>>,
        stream_event: Option<StreamEvent<'_>>,
    ) -> Result<String> {
        let mut full = String::new();
        for chunk in &self.chunks {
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

    async fn generate_subtopics(&self, _messages: &[ChatMessage]) -> Result<Vec<String>> {
        Ok(Vec::new())
    }
}

/// Reporter seam over the real basic streaming assembly (R66):
/// the agent's selected mode is metadata for this double; the
/// frames it produces are the R64 frames the page consumes.
struct FrontendReporter {
    model: ChunkReporterModel,
}

#[async_trait]
impl ii_researcher::reasoning::agent::ReportGenerator for FrontendReporter {
    async fn generate(
        &self,
        _tool_history: &mut ToolHistory,
        trace: &mut Trace,
        _report_type: ReportType,
        _stream_event: Option<ii_researcher::tools::registry::ToolStreamEvent<'_>>,
        _on_token: Option<TokenCallback<'_>>,
        _cancellation: &RunCancellation,
    ) -> Result<String> {
        generate_report_stream(&self.model, trace, None, None).await
    }

    async fn generate_stream(
        &self,
        _tool_history: &mut ToolHistory,
        trace: &mut Trace,
        _report_type: ReportType,
        stream_event: Option<ii_researcher::tools::registry::ToolStreamEvent<'_>>,
        on_token: Option<TokenCallback<'_>>,
        _cancellation: &RunCancellation,
    ) -> Result<String> {
        generate_report_stream(&self.model, trace, on_token, stream_event).await
    }
}

fn frontend_service(model: Arc<ScriptedModel>) -> RunService {
    let mut registry = ToolRegistry::new();
    registry
        .register(Arc::new(StubTool {
            metadata: web_search_metadata(),
            result: "Query: rust async\nOutput 1:\nTitle: Rust Async\nURL: https://example.com/rust\nSnippet: Async Rust in depth\n".to_string(),
        }))
        .unwrap();
    registry
        .register(Arc::new(StubTool {
            metadata: ii_researcher::tools::registry::page_visit_metadata(),
            result: "Title: Rust Async\nURL: https://example.com/rust\nContent: Async Rust in depth content.\n".to_string(),
        }))
        .unwrap();
    let reporter: Arc<dyn ii_researcher::reasoning::agent::ReportGenerator> =
        Arc::new(FrontendReporter {
            model: ChunkReporterModel {
                chunks: vec!["# Final ".to_string(), "report".to_string()],
            },
        });
    RunService::new(model, reporter)
        .unwrap()
        .with_base_config(AgentConfig::default())
        .with_clock(Arc::new(FixedClock::new("Mon, 01 Jan 2024 00:00:00 GMT")))
        .with_sleeper(Arc::new(NoopSleeper))
        .with_inter_turn_delay(Duration::ZERO)
        .with_registry(registry)
}

async fn spawn_server(service: RunService) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("server addr");
    tokio::spawn(async move {
        let _ = serve_listener(listener, service).await;
    });
    addr
}

/// GET the search stream the way the page does and decode every
/// frame through [`EventSourceDecoder`], feeding the response
/// body in 5-byte slices so frames split across chunks.
async fn fetch_messages(addr: SocketAddr, question_url: &str) -> (FrontendState, Vec<Value>) {
    let client = reqwest::Client::new();
    let mut response = tokio::time::timeout(
        Duration::from_secs(5),
        client
            .get(format!(
                "http://{addr}/search?question={question_url}&is_reasoning=true"
            ))
            .header("Origin", "http://localhost:3000")
            .send(),
    )
    .await
    .expect("response arrives")
    .expect("request succeeds");
    assert_eq!(response.status(), 200);
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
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

    let mut decoder = EventSourceDecoder::default();
    let mut messages: Vec<SseMessage> = Vec::new();
    let read = async {
        while let Some(chunk) = response.chunk().await.unwrap() {
            for slice in chunk.chunks(5) {
                messages.extend(decoder.feed(slice));
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(10), read)
        .await
        .expect("stream completes");

    // The producer sends no `event:`/`id:` fields: every frame
    // is a default message delivered to `onmessage`.
    for message in &messages {
        assert_eq!(message.event_type, "message", "unnamed event: {message:?}");
    }
    let mut state = FrontendState::default();
    let mut events = Vec::new();
    for message in &messages {
        let event: Value = serde_json::from_str(&message.data)
            .unwrap_or_else(|e| panic!("SSE payload is JSON ({e}): {}", message.data));
        assert_envelope(&event);
        state.on_message(&event);
        events.push(event);
    }
    (state, events)
}

// ---------------------------------------------------------------------------
// Decoder conformance (the EventSource surface the page relies on)
// ---------------------------------------------------------------------------

#[test]
fn decoder_handles_crlf_comments_multiline_data_and_split_chunks() {
    let raw = b": heartbeat\r\ndata: {\"type\":\"reasoning\",\r\ndata: \"data\":{\"reasoning\":\"hi\"},\"timestamp\":1}\r\n\r\n";
    let mut decoder = EventSourceDecoder::default();
    let mut messages = Vec::new();
    for slice in raw.chunks(3) {
        messages.extend(decoder.feed(slice));
    }
    assert_eq!(messages.len(), 1, "{messages:?}");
    assert_eq!(messages[0].event_type, "message");
    let event: Value = serde_json::from_str(&messages[0].data).expect("joined data is JSON");
    assert_eq!(event["type"], "reasoning");
    assert_eq!(event["data"]["reasoning"], "hi");
}

#[test]
fn decoder_holds_partial_frames_and_named_events_skip_onmessage() {
    let mut decoder = EventSourceDecoder::default();
    // No blank line yet: nothing dispatches.
    assert!(decoder.feed(b"data: {\"a\":1}\n").is_empty());
    let dispatched = decoder.feed(b"\n");
    assert_eq!(dispatched.len(), 1);
    assert_eq!(dispatched[0].data, "{\"a\":1}");

    // A named event is delivered by type, not to `onmessage`;
    // the Rust producer never sends `event:` fields (asserted
    // over the wire in the end-to-end tests below). `id:` and
    // `retry:` fields are ignored for delivery.
    let named = decoder.feed(b"id: 7\nretry: 100\nevent: tool\ndata: {}\n\n");
    assert_eq!(named.len(), 1);
    assert_eq!(named[0].event_type, "tool");
}

// ---------------------------------------------------------------------------
// End-to-end: Rust server frames through the page's handler
// ---------------------------------------------------------------------------

#[tokio::test]
async fn frontend_consumes_search_visit_report_stream() {
    let model = ScriptedModel::scripted(vec![
        vec![
            "I'll search. ".to_string(),
            "```py\nweb_search(queries=[\"rust async\"])\n```<end_code>".to_string(),
        ],
        vec![
            "Now visiting. ".to_string(),
            "```py\npage_visit(urls=[\"https://example.com/rust\"])\n```<end_code>".to_string(),
        ],
        vec!["Done researching.".to_string()],
    ]);
    let addr = spawn_server(frontend_service(model)).await;
    let (state, events) = fetch_messages(addr, "How%20does%20async%20Rust%20work%3F").await;

    let types: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(
        types,
        vec![
            "reasoning",
            "reasoning",
            "tool",
            "reasoning",
            "reasoning",
            "tool",
            "reasoning",
            "reasoning",
            "writing_report",
            "reasoning",
            "writing_report",
            "complete",
        ],
        "{events:?}"
    );
    for event in &events {
        let ty = event["type"].as_str().unwrap();
        assert!(
            !INVENTED_TYPES.contains(&ty),
            "invented source event type: {ty}"
        );
    }

    // Exact reasoning key.
    for event in events.iter().filter(|e| e["type"] == "reasoning") {
        assert_eq!(data_keys(event), vec!["reasoning".to_string()], "{event}");
    }
    assert_eq!(events[0]["data"], json!({ "reasoning": "I'll search. " }));

    // Exact tool keys the page reads: name + arguments.queries /
    // arguments.urls (plus the dispatch-injected question).
    let tools: Vec<&Value> = events.iter().filter(|e| e["type"] == "tool").collect();
    assert_eq!(tools.len(), 2);
    for tool in &tools {
        assert_eq!(
            data_keys(tool),
            vec!["arguments".to_string(), "name".to_string()]
        );
    }
    assert_eq!(tools[0]["data"]["name"], json!("web_search"));
    assert_eq!(
        tools[0]["data"]["arguments"]["queries"],
        json!(["rust async"])
    );
    assert_eq!(
        tools[0]["data"]["arguments"]["question"],
        json!("How does async Rust work?")
    );
    assert_eq!(tools[1]["data"]["name"], json!("page_visit"));
    assert_eq!(
        tools[1]["data"]["arguments"]["urls"],
        json!(["https://example.com/rust"])
    );
    assert_eq!(
        tools[1]["data"]["arguments"]["question"],
        json!("How does async Rust work?")
    );
    assert_eq!(state.searches, vec![json!(["rust async"])]);
    assert_eq!(state.tool_visits, vec![json!(["https://example.com/rust"])]);

    // Reasoning entries: one fresh entry per tool event, tokens
    // appended to the last entry (report tokens included, as in
    // the baseline where report deltas ride the token callback).
    assert_eq!(state.reasoning_entries.len(), 3);
    assert_eq!(
        state.reasoning_entries[0],
        "I'll search. ```py\nweb_search(queries=[\"rust async\"])\n```<end_code>"
    );
    assert_eq!(
        state.reasoning_entries[1],
        "Now visiting. ```py\npage_visit(urls=[\"https://example.com/rust\"])\n```<end_code>"
    );
    assert_eq!(
        state.reasoning_entries[2],
        "Done researching.# Final report"
    );

    // Exact final_report key on writing_report + complete.
    let writing: Vec<&Value> = events
        .iter()
        .filter(|e| e["type"] == "writing_report")
        .collect();
    assert_eq!(writing.len(), 2);
    for event in &writing {
        assert_eq!(data_keys(event), vec!["final_report".to_string()]);
    }
    assert_eq!(writing[0]["data"]["final_report"], json!("# Final "));
    assert_eq!(writing[1]["data"]["final_report"], json!("# Final report"));

    // Terminal behavior: exactly one complete, last, closing
    // the source; no stream_closed and nothing after it; the
    // page's visit branch and default branch never fire.
    assert_eq!(state.complete_count, 1);
    assert!(state.closed);
    assert_eq!(events.last().unwrap()["type"], "complete");
    assert_eq!(
        data_keys(events.last().unwrap()),
        vec!["final_report".to_string()]
    );
    assert_eq!(
        events.last().unwrap()["data"]["final_report"],
        json!("# Final report")
    );
    assert!(!types.contains(&"stream_closed"));
    assert!(state.unknowns.is_empty(), "{:?}", state.unknowns);
    assert_eq!(state.visit_branch_hits, 0);
    assert_eq!(state.streamed_response, "# Final report");
    assert!(!state.is_streaming_thought);
}

#[tokio::test]
async fn frontend_failure_stream_ends_error_then_stream_closed() {
    let addr = spawn_server(frontend_service(ScriptedModel::failing())).await;
    let (state, events) = fetch_messages(addr, "anything").await;
    let types: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(types, vec!["error", "stream_closed"], "{events:?}");
    assert_eq!(data_keys(&events[0]), vec!["message".to_string()]);
    assert_eq!(events[0]["data"], json!({ "message": "model exploded" }));
    assert_eq!(data_keys(&events[1]), vec!["reason".to_string()]);
    assert_eq!(events[1]["data"], json!({ "reason": "Connection closed" }));
    for event in &events {
        assert!(!INVENTED_TYPES.contains(&event["type"].as_str().unwrap()));
    }
    assert_eq!(state.complete_count, 0);
    assert!(!state.closed);
    // Baseline page behavior: unknown types land in thoughtData
    // via the default branch.
    let unknown_types: Vec<&str> = state
        .unknowns
        .iter()
        .map(|e| e["type"].as_str().unwrap())
        .collect();
    assert_eq!(unknown_types, vec!["error", "stream_closed"]);
}
