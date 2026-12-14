//! R84 — configuration and model-client parity tests.
//!
//! Each test maps one Python baseline test method to the Rust public
//! API that ports it. Python sources:
//!
//! * `tests/reasoning/test_config.py` (`TestConfigConstants`,
//!   `TestToolConfig`, `TestLLMConfig`, `TestAgentConfig`,
//!   `TestReportConfig`, `TestConfigFunctions`)
//! * `tests/reasoning/clients/test_openai_client.py`
//!   (`TestOpenAIClient`, `TestOpenAIClientAsync`)
//!
//! plus the structured-subtopics decoding owned by R24, which the
//! Python client suite does not exercise directly.
//!
//! Rust dispositions where the Python shape has no counterpart:
//!
//! * Environment patching (`patch.dict(os.environ, ...)`) becomes
//!   `LlmConfig::from_lookup` / `ToolConfig::from_lookup` with an
//!   explicit lookup closure; unset variables are `None` lookups.
//! * The module-global singletons behind `get_config` /
//!   `get_report_config` / `update_config` have no Rust counterpart:
//!   configs are owned values and `with_overrides` applies a per-run
//!   copy (deliberate R05 difference — Python overrides leak into
//!   later runs, Rust overrides cannot).
//! * `ReportConfig` prompt builders are free functions in
//!   `report::prompts::*`. The introduction and subtopic builders
//!   take the formatted UTC date explicitly (fixed-clock seam)
//!   instead of reading `datetime.now(timezone.utc)` internally.
//! * Python mocks of the OpenAI SDK (`OpenAI` / `AsyncOpenAI`
//!   classes, `_get_messages`) become real requests against a
//!   loopback HTTP stub: the captured request body and headers are
//!   asserted exactly as the Python tests assert the mock call.
//! * Python's async generator surfaces transport errors during
//!   iteration; the Rust streaming seam checks the HTTP status when
//!   the stream starts, so a non-success status errors from
//!   `generate_completion_stream` itself.

use std::collections::HashMap;
use std::net::SocketAddr;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use ii_researcher::config::settings::{AgentConfig, LlmConfig, ReportConfig, ToolConfig};
use ii_researcher::model::reasoning::{
    completion_request_body, decode_completion, generate_completion, generate_completion_stream,
    get_messages, ReasoningClient,
};
use ii_researcher::model::stream::{decode_delta_payload, DeltaStream, SseDecoder};
use ii_researcher::model::structured::{
    decode_subtopics, generate_subtopics, subtopics_response_format, SubtopicsRequest,
};
use ii_researcher::model::transport::{ChatMessage, ModelTransport, TransportConfig};
use ii_researcher::reasoning::output::ModelOutput;
use ii_researcher::reasoning::prompts as constants;
use ii_researcher::reasoning::trace::{Trace, Turn};
use ii_researcher::report::prompts::basic::generate_report_messages;
use ii_researcher::report::prompts::intro::generate_introduction_messages;
use ii_researcher::report::prompts::outline::generate_subtopics_messages;
use ii_researcher::report::prompts::subtopic::generate_subtopic_report_messages;

const TOOLS: &str = "Tool descriptions";
const DATE: &str = "Mon, 01 Jan 2024 00:00:00 GMT";
const REPORT_DATE: &str = "December 13, 2026";

fn lookup_from(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let map: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |key| map.get(key).cloned()
}

/// The `setUp` mock config from `test_openai_client.py`, as a Rust
/// `AgentConfig` (base URL is replaced per-test with the stub URL).
fn mock_agent_config() -> AgentConfig {
    let mut config = AgentConfig::default();
    config.llm.api_key = "test-api-key".to_string();
    config.llm.base_url = "https://test-url.com/v1".to_string();
    config.llm.model = "test-model".to_string();
    config.llm.temperature = 0.2;
    config.llm.top_p = 0.95;
    config.llm.presence_penalty = 0.0;
    config.llm.stop_sequence = vec!["<end_code>".to_string()];
    config.system_prompt = "Test system prompt {available_tools} {current_date}".to_string();
    config
}

// ---------------------------------------------------------------------------
// Loopback HTTP stub (the transport `test_support` helper is
// crate-private, so integration tests serve their own one-shot stub).
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct CapturedRequest {
    path: String,
    headers: Vec<(String, String)>,
    body: String,
}

impl CapturedRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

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

async fn serve_once(response: Vec<u8>) -> (SocketAddr, JoinHandle<CapturedRequest>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let handle = tokio::spawn(async move {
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
        let mut headers = Vec::new();
        let mut content_length = 0usize;
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                let value = value.trim().to_string();
                if name.eq_ignore_ascii_case("content-length") {
                    content_length = value.parse().expect("content-length");
                }
                headers.push((name.trim().to_string(), value));
            }
        }
        while buffer.len() < header_end + content_length {
            let read = socket.read(&mut chunk).await.expect("read body");
            assert!(read > 0, "stub saw EOF before complete body");
            buffer.extend_from_slice(&chunk[..read]);
        }
        let body =
            String::from_utf8_lossy(&buffer[header_end..header_end + content_length]).to_string();
        socket.write_all(&response).await.expect("write response");
        socket.shutdown().await.expect("shutdown stub socket");
        CapturedRequest {
            path,
            headers,
            body,
        }
    });
    (addr, handle)
}

fn transport_to(addr: SocketAddr, api_key: &str) -> ModelTransport {
    ModelTransport::new(
        TransportConfig::new(format!("http://{addr}/v1"), api_key).with_max_retries(0),
    )
    .expect("transport")
}

async fn collect_deltas(stream: &mut DeltaStream) -> Vec<String> {
    let mut out = Vec::new();
    while let Some(delta) = stream.next_delta().await {
        out.push(delta.expect("delta decodes"));
    }
    out
}

// ---------------------------------------------------------------------------
// tests/reasoning/test_config.py — TestConfigConstants
// ---------------------------------------------------------------------------

/// Python: `TestConfigConstants.test_constants_exist`.
#[test]
fn config_constants_exist() {
    assert_eq!(constants::THINK_TAG_OPEN, "<think>");
    assert_eq!(constants::THINK_TAG_CLOSE, "</think>");
    assert_eq!(constants::TOOL_RESPONSE_OPEN, "<tool_response>");
    assert_eq!(constants::TOOL_RESPONSE_CLOSE, "</tool_response>");
    assert_eq!(constants::CODE_BLOCK_START, "```py");
    assert_eq!(constants::CODE_BLOCK_END, "```");
    assert_eq!(constants::END_CODE, "<end_code>");
    assert_eq!(constants::INSTRUCTIONS_OPEN, "<instructions>");
    assert_eq!(constants::INSTRUCTIONS_CLOSE, "</instructions>");
}

/// Python: `TestConfigConstants.test_constant_values`.
#[test]
fn config_constant_values() {
    assert_eq!(constants::THINK_TAG_OPEN, "<think>");
    assert_eq!(constants::THINK_TAG_CLOSE, "</think>");
    assert_eq!(constants::CODE_BLOCK_START, "```py");
    assert_eq!(constants::CODE_BLOCK_END, "```");
}

/// Python: `TestConfigConstants.test_tool_call_example_format`.
#[test]
fn config_tool_call_example_format() {
    let example = constants::TOOL_CALL_EXAMPLE;
    assert!(example.contains(constants::CODE_BLOCK_START));
    assert!(example.contains(constants::CODE_BLOCK_END));
    assert!(example.contains(constants::END_CODE));
    assert!(example.contains("web_search"));
    assert!(example.contains("page_visit"));
}

// ---------------------------------------------------------------------------
// tests/reasoning/test_config.py — TestToolConfig / TestLLMConfig
// ---------------------------------------------------------------------------

/// Python: `TestToolConfig.test_default_values`. Python asserts
/// `search_provider` is a string because it reads the
/// `SEARCH_PROVIDER` environment variable at import time; Rust pins
/// the unset default (`serpapi`) and the lookup override.
#[test]
fn tool_config_default_values() {
    let config = ToolConfig::default();
    assert_eq!(config.max_search_results, 4);
    assert_eq!(config.max_search_queries, 2);
    assert_eq!(config.max_urls_to_visit, 3);
    assert_eq!(config.search_provider, "serpapi");

    let from_env = ToolConfig::from_lookup(lookup_from(&[("SEARCH_PROVIDER", "tavily")])).unwrap();
    assert_eq!(from_env.search_provider, "tavily");
    assert_eq!(from_env.max_search_results, 4);
}

/// Python: `TestLLMConfig.test_env_variable_config`
/// (`patch.dict(os.environ, {...})` becomes a lookup closure).
#[test]
fn llm_config_env_variable_config() {
    let config = LlmConfig::from_lookup(lookup_from(&[
        ("R_MODEL", "test-model"),
        ("R_TEMPERATURE", "0.5"),
        ("OPENAI_API_KEY", "test-key"),
    ]))
    .unwrap();
    assert_eq!(config.model, "test-model");
    assert_eq!(config.temperature, 0.5);
    assert_eq!(config.api_key, "test-key");
}

/// Python: `TestLLMConfig.test_default_values` (cleared environment
/// becomes an always-`None` lookup), plus a malformed numeric value.
#[test]
fn llm_config_default_values() {
    let config = LlmConfig::from_lookup(|_| None).unwrap();
    assert_eq!(config.model, "r1");
    assert_eq!(config.temperature, 0.2);
    assert_eq!(config.top_p, 0.95);
    assert_eq!(config.presence_penalty, 0.0);
    assert_eq!(
        config.stop_sequence,
        constants::DEFAULT_STOP_SEQUENCE
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
    );

    let err = LlmConfig::from_lookup(lookup_from(&[("R_TEMPERATURE", "hot")])).unwrap_err();
    assert_eq!(err.kind(), "config");
}

/// Python: `TestLLMConfig.test_get_effective_stop_sequence`.
#[test]
fn llm_config_effective_stop_sequence() {
    let config = LlmConfig::default();
    assert_eq!(
        config.get_effective_stop_sequence(false),
        constants::DEFAULT_STOP_SEQUENCE
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
    );

    let with_turns = config.get_effective_stop_sequence(true);
    assert!(with_turns.iter().any(|s| s == constants::THINK_TAG_CLOSE));
    let mut deduped = with_turns.clone();
    deduped.sort();
    deduped.dedup();
    assert_eq!(deduped.len(), with_turns.len());
}

// ---------------------------------------------------------------------------
// tests/reasoning/test_config.py — TestAgentConfig / TestReportConfig
// ---------------------------------------------------------------------------

/// Python: `TestAgentConfig.test_config_initialization`. The
/// `isinstance` checks become typed-field construction checks.
#[test]
fn agent_config_initialization() {
    let config = AgentConfig::default();
    assert_eq!(config.tool.max_search_results, 4);
    assert_eq!(config.llm.model, "r1");
    assert!(config.system_prompt.contains("II Researcher"));
    assert!(config.instructions.contains(constants::INSTRUCTIONS_OPEN));
}

/// Python: `TestAgentConfig.test_templates`.
#[test]
fn agent_config_templates() {
    let config = AgentConfig::default();
    assert_eq!(
        config.duplicate_query_template,
        constants::DUPLICATE_QUERY_TEMPLATE
    );
    assert_eq!(
        config.duplicate_url_template,
        constants::DUPLICATE_URL_TEMPLATE
    );
}

/// Python: `TestReportConfig.test_config_initialization`.
#[test]
fn report_config_initialization() {
    let config = ReportConfig::default();
    assert_eq!(config.llm, LlmConfig::default());
    let from_env = ReportConfig::from_lookup(|_| None).unwrap();
    assert_eq!(from_env, config);
}

// ---------------------------------------------------------------------------
// tests/reasoning/test_config.py — TestReportConfig message builders
// Python methods take (trace, query, ...); Rust free functions take
// the same arguments plus an explicit formatted date where Python
// read the UTC clock internally.
// ---------------------------------------------------------------------------

/// Python: `TestReportConfig.test_generate_introduction_messages`.
#[test]
fn report_messages_introduction() {
    let messages = generate_introduction_messages("Sample trace data", "Sample query", REPORT_DATE);
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[1].role, "user");
    assert!(messages[1].content.contains("Sample query"));
    assert!(messages[1].content.contains("Sample trace data"));
    assert!(messages[1].content.to_lowercase().contains("introduction"));
    // Fixed-clock seam: the explicit date lands in the prompt.
    assert!(messages[1].content.contains(&format!(
        "Assume that the current date is {REPORT_DATE} if required."
    )));
}

/// Python: `TestReportConfig.test_generate_subtopics_messages`.
#[test]
fn report_messages_subtopics() {
    let messages = generate_subtopics_messages("Sample trace data", "Sample query");
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[1].role, "user");
    assert!(messages[1].content.contains("Sample query"));
    assert!(messages[1].content.contains("Sample trace data"));
    assert!(messages[1].content.to_lowercase().contains("subtopics"));
}

/// Python: `TestReportConfig.test_generate_subtopic_report_messages`.
#[test]
fn report_messages_subtopic_report() {
    let subtopics = vec!["Topic 1".to_string(), "Topic 2".to_string()];
    let messages = generate_subtopic_report_messages(
        "Sample trace data",
        "Previous content",
        &subtopics,
        "Topic 1",
        "Sample query",
        REPORT_DATE,
    );
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[1].role, "user");
    assert!(messages[1].content.contains("Sample query"));
    assert!(messages[1].content.contains("Sample trace data"));
    assert!(messages[1].content.contains("Topic 1"));
    assert!(messages[1].content.contains("Previous content"));
}

/// Python: `TestReportConfig.test_generate_report_messages`.
#[test]
fn report_messages_report() {
    let messages = generate_report_messages("Sample trace data", "Sample query");
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[1].role, "user");
    assert!(messages[1].content.contains("Sample query"));
    assert!(messages[1].content.contains("Sample trace data"));
    assert!(messages[1].content.to_lowercase().contains("report"));
}

// ---------------------------------------------------------------------------
// tests/reasoning/test_config.py — TestConfigFunctions
// No global singleton in Rust (see file header); construction and
// per-run overrides carry the same assertions.
// ---------------------------------------------------------------------------

/// Python: `TestConfigFunctions.test_get_config`.
#[test]
fn config_get_config() {
    let config = AgentConfig::default();
    assert_eq!(config.tool.max_search_results, 4);
    assert_eq!(config.llm.model, "r1");
    // Value semantics: two constructions from the same baseline agree.
    assert_eq!(AgentConfig::default(), config);
    assert_eq!(AgentConfig::from_lookup(|_| None).unwrap(), config);
}

/// Python: `TestConfigFunctions.test_get_report_config`.
#[test]
fn config_get_report_config() {
    let config = ReportConfig::default();
    assert_eq!(config.llm, LlmConfig::default());
    assert_eq!(ReportConfig::default(), config);
}

/// Python: `TestConfigFunctions.test_update_config`. Python mutates
/// the singleton in place; Rust applies the same recognized key to a
/// per-run copy and the baseline keeps its original prompt, so a
/// second run sees only its own overrides (R05).
#[test]
fn config_update_config() {
    let baseline = AgentConfig::default();
    let original_prompt = baseline.system_prompt.clone();

    let updated = baseline
        .with_overrides(&json!({"system_prompt": "Test prompt"}))
        .unwrap();
    assert_eq!(updated.system_prompt, "Test prompt");
    assert_eq!(baseline.system_prompt, original_prompt);

    let restored = baseline.with_overrides(&json!({})).unwrap();
    assert_eq!(restored.system_prompt, original_prompt);

    // Unknown keys preserve baseline values.
    let untouched = baseline.with_overrides(&json!({"nope": 123})).unwrap();
    assert_eq!(untouched, baseline);
}

// ---------------------------------------------------------------------------
// tests/reasoning/clients/test_openai_client.py — TestOpenAIClient
// SDK mocks become loopback-stub requests; request-body assertions
// mirror the Python `assert_called_once_with` checks.
// ---------------------------------------------------------------------------

/// Python: `TestOpenAIClient.setUp` constructor wiring (mocked
/// `OpenAI`/`AsyncOpenAI` construction) becomes
/// `ReasoningClient::from_config`: base URL joining is pinned here,
/// bearer auth is pinned by the captured-header checks below.
#[test]
fn client_constructor_wires_transport_url() {
    let mut config = mock_agent_config();
    config.llm.base_url = "https://test-url.com/v1/".to_string();
    let client = ReasoningClient::from_config(config.clone()).unwrap();
    assert_eq!(client.config().llm.model, "test-model");
    assert_eq!(
        client.transport().chat_completions_url(),
        "https://test-url.com/v1/chat/completions"
    );
    assert_eq!(client.transport().config().api_key(), "test-api-key");
}

/// Python: `TestOpenAIClient.test_get_messages` (`format_tool_descriptions`
/// mocked to `"Tool descriptions"` becomes the explicit argument).
#[test]
fn client_get_messages() {
    let config = mock_agent_config();
    let mut trace = Trace::new("Test query", vec![]);
    let messages = get_messages(&config, &mut trace, None, TOOLS, DATE);
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0].role, "system");
    assert!(messages[0].content.contains(TOOLS));
    assert_eq!(messages[1].role, "user");
    assert_eq!(messages[1].content, "Test query");
    assert_eq!(messages[2].role, "assistant");
    let mut expected_trace = Trace::new("Test query", vec![]);
    assert_eq!(messages[2].content, expected_trace.to_string(None));
    assert_eq!(messages[2].prefix, Some(true));

    // With instructions.
    let mut trace = Trace::new("Test query", vec![]);
    let messages = get_messages(&config, &mut trace, Some("Test instructions"), TOOLS, DATE);
    let mut expected_trace = Trace::new("Test query", vec![]);
    assert_eq!(
        messages[2].content,
        expected_trace.to_string(Some("Test instructions"))
    );
}

/// Python: `TestOpenAIClient.test_generate_completion`. The Python
/// test mocks `_get_messages` to a single user message; Rust runs
/// the real message assembly and pins the same knobs on the wire.
#[tokio::test]
async fn client_generate_completion() {
    let body = json!({"choices": [{"message": {"content": "Test completion"}}]}).to_string();
    let (addr, captured) = serve_once(http_response(200, &body, "application/json")).await;
    let transport = transport_to(addr, "test-api-key");
    let config = mock_agent_config();
    let mut trace = Trace::new("Test query", vec![]);
    let result = generate_completion(&transport, &config, &mut trace, None, TOOLS, DATE)
        .await
        .unwrap();
    assert_eq!(result, "Test completion");

    let captured = captured.await.unwrap();
    assert_eq!(captured.path, "/v1/chat/completions");
    assert_eq!(
        captured.header("authorization"),
        Some("Bearer test-api-key")
    );
    let sent = captured.json_body();
    assert_eq!(sent["model"], json!("test-model"));
    assert_eq!(sent["temperature"], json!(0.2));
    assert_eq!(sent["top_p"], json!(0.95));
    assert_eq!(sent["presence_penalty"], json!(0.0));
    assert_eq!(sent["stop"], json!(["<end_code>"]));
    assert!(sent.get("stream").is_none());
    assert_eq!(sent["messages"][1]["content"], json!("Test query"));
    assert_eq!(sent["messages"][2]["prefix"], json!(true));

    // The pure request-body builder pins the same knobs offline.
    let messages = vec![ChatMessage::new("user", "test")];
    let built = completion_request_body(&config.llm, &messages);
    assert_eq!(built["model"], json!("test-model"));
    assert_eq!(
        built["messages"],
        json!([{"role": "user", "content": "test"}])
    );
}

/// Python: `TestOpenAIClient.test_generate_completion_with_instructions`.
#[tokio::test]
async fn client_generate_completion_with_instructions() {
    let body = json!({"choices": [{"message": {"content": "Test completion with instructions"}}]})
        .to_string();
    let (addr, captured) = serve_once(http_response(200, &body, "application/json")).await;
    let transport = transport_to(addr, "test-api-key");
    let config = mock_agent_config();
    let mut trace = Trace::new("Test query", vec![]);
    let result = generate_completion(
        &transport,
        &config,
        &mut trace,
        Some("Test instructions"),
        TOOLS,
        DATE,
    )
    .await
    .unwrap();
    assert_eq!(result, "Test completion with instructions");

    let captured = captured.await.unwrap();
    let sent = captured.json_body();
    let assistant = sent["messages"][2]["content"]
        .as_str()
        .expect("assistant content");
    assert!(assistant.contains("Test instructions"), "{assistant}");
}

/// Python: `TestOpenAIClient.test_generate_completion_error`
/// (SDK exception propagates) becomes typed transport/decode errors,
/// plus first-choice decoding edge cases.
#[tokio::test]
async fn client_generate_completion_error() {
    // Upstream failure status.
    let (addr, captured) = serve_once(http_response(
        500,
        "{\"error\":\"boom\"}",
        "application/json",
    ))
    .await;
    let transport = transport_to(addr, "test-api-key");
    let config = mock_agent_config();
    let mut trace = Trace::new("Test query", vec![]);
    let error = generate_completion(&transport, &config, &mut trace, None, TOOLS, DATE)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), "upstream");
    let _ = captured.await.unwrap();

    // Non-JSON success body is a malformed response.
    let (addr, captured) = serve_once(http_response(200, "not json", "application/json")).await;
    let transport = transport_to(addr, "test-api-key");
    let mut trace = Trace::new("Test query", vec![]);
    let error = generate_completion(&transport, &config, &mut trace, None, TOOLS, DATE)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), "malformed_response");
    let _ = captured.await.unwrap();

    // Missing choice/content decodes as malformed, never panics.
    for response in [
        json!({}),
        json!({"choices": []}),
        json!({"choices": [{"message": {"content": null}}]}),
    ] {
        let error = decode_completion(&response).unwrap_err();
        assert_eq!(error.kind(), "malformed_response", "{response}");
    }
    assert_eq!(
        decode_completion(&json!({"choices": [{"message": {"content": "first"}}, {"message": {"content": "second"}}]}))
            .unwrap(),
        "first"
    );
}

// ---------------------------------------------------------------------------
// tests/reasoning/clients/test_openai_client.py — TestOpenAIClientAsync
// Mocked async SDK chunks become SSE events from a loopback stub.
// ---------------------------------------------------------------------------

fn sse_body(deltas: &[&str]) -> String {
    let mut body = String::new();
    for delta in deltas {
        let payload = json!({"choices": [{"delta": {"content": delta}}]}).to_string();
        body.push_str(&format!("data: {payload}\r\n\r\n"));
    }
    body.push_str("data: [DONE]\r\n\r\n");
    body
}

/// Python: `TestOpenAIClientAsync.test_generate_completion_stream`.
#[tokio::test]
async fn client_generate_completion_stream() {
    let body = sse_body(&["Test ", "stream"]);
    let (addr, captured) = serve_once(http_response(200, &body, "text/event-stream")).await;
    let transport = transport_to(addr, "test-api-key");
    let config = mock_agent_config();
    let mut trace = Trace::new("Test query", vec![]);
    let mut stream = generate_completion_stream(&transport, &config, &mut trace, None, TOOLS, DATE)
        .await
        .unwrap();
    let result = collect_deltas(&mut stream).await;
    assert_eq!(result, vec!["Test ", "stream"]);

    let captured = captured.await.unwrap();
    let sent = captured.json_body();
    assert_eq!(sent["model"], json!("test-model"));
    assert_eq!(sent["temperature"], json!(0.2));
    assert_eq!(sent["top_p"], json!(0.95));
    assert_eq!(sent["presence_penalty"], json!(0.0));
    assert_eq!(sent["stop"], json!(["<end_code>"]));
    assert_eq!(sent["stream"], json!(true));
    assert_eq!(sent["messages"][1]["content"], json!("Test query"));
}

/// Python: `TestOpenAIClientAsync.test_generate_completion_stream_with_turns`
/// (effective stop list adds the closing think tag once turns exist).
#[tokio::test]
async fn client_generate_completion_stream_with_turns() {
    let body = sse_body(&["Test stream"]);
    let (addr, captured) = serve_once(http_response(200, &body, "text/event-stream")).await;
    let transport = transport_to(addr, "test-api-key");
    let config = mock_agent_config();
    let mut trace = Trace::new(
        "Test query",
        vec![Turn::new(
            ModelOutput::new("Test output"),
            "Test result",
            None,
        )],
    );
    let mut stream = generate_completion_stream(&transport, &config, &mut trace, None, TOOLS, DATE)
        .await
        .unwrap();
    let result = collect_deltas(&mut stream).await;
    assert_eq!(result, vec!["Test stream"]);

    let captured = captured.await.unwrap();
    let sent = captured.json_body();
    assert_eq!(sent["stream"], json!(true));
    let stop: Vec<&str> = sent["stop"]
        .as_array()
        .expect("stop list")
        .iter()
        .map(|item| item.as_str().expect("stop entry"))
        .collect();
    assert!(stop.contains(&"<end_code>"), "{stop:?}");
    assert!(stop.contains(&"</think>"), "{stop:?}");
}

/// Python: `TestOpenAIClientAsync.test_generate_completion_stream_error`.
/// The Rust seam surfaces a non-success status when the stream
/// starts; malformed mid-stream payloads surface per-delta instead
/// of being dropped.
#[tokio::test]
async fn client_generate_completion_stream_error() {
    let (addr, captured) = serve_once(http_response(
        500,
        "{\"error\":\"boom\"}",
        "application/json",
    ))
    .await;
    let transport = transport_to(addr, "test-api-key");
    let config = mock_agent_config();
    let mut trace = Trace::new("Test query", vec![]);
    let error = generate_completion_stream(&transport, &config, &mut trace, None, TOOLS, DATE)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), "upstream");
    let _ = captured.await.unwrap();

    // Empty/missing deltas and the sentinel yield nothing; bad JSON
    // and non-text content are malformed-response errors.
    for payload in [
        "",
        "[DONE]",
        "{}",
        "{\"choices\":[]}",
        "{\"choices\":[{\"delta\":{}}]}",
        "{\"choices\":[{\"delta\":{\"content\":null}}]}",
        "{\"choices\":[{\"delta\":{\"content\":\"\"}}]}",
    ] {
        assert_eq!(decode_delta_payload(payload).unwrap(), None, "{payload}");
    }
    assert_eq!(
        decode_delta_payload("{\"choices\":[{\"delta\":{\"content\":\"x\"}}]}").unwrap(),
        Some("x".to_string())
    );
    assert_eq!(
        decode_delta_payload("not json").unwrap_err().kind(),
        "malformed_response"
    );
    assert_eq!(
        decode_delta_payload("{\"choices\":[{\"delta\":{\"content\":7}}]}")
            .unwrap_err()
            .kind(),
        "malformed_response"
    );

    // Split transport chunks (here: mid-line) decode like unsplit
    // bytes once the event blank line arrives.
    let mut decoder = SseDecoder::new();
    assert!(decoder
        .push_bytes(b"data: {\"choices\":[{\"delta\":")
        .is_empty());
    let rest = b"{\"content\":\"hi\"}}]}\r\n\r\n";
    let decoded = decoder.push_bytes(rest);
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].as_ref().unwrap(), "hi");
}

// ---------------------------------------------------------------------------
// R24 structured subtopics — no direct case in the two R84 source
// files; covered here because R84 needs R24 and the report outline
// prompt (`report_messages_subtopics`) feeds this decoder.
// ---------------------------------------------------------------------------

/// R24: the strict `Subtopics` schema request shape.
#[test]
fn structured_schema_request_shape() {
    let format = subtopics_response_format();
    assert_eq!(format["type"], json!("json_schema"));
    assert_eq!(format["json_schema"]["name"], json!("Subtopics"));
    assert_eq!(format["json_schema"]["strict"], json!(true));
    let schema = &format["json_schema"]["schema"];
    assert_eq!(schema["type"], json!("object"));
    assert_eq!(schema["properties"]["subtopics"]["type"], json!("array"));
    assert_eq!(
        schema["properties"]["subtopics"]["items"]["type"],
        json!("string")
    );
    assert_eq!(schema["required"], json!(["subtopics"]));
    assert_eq!(schema["additionalProperties"], json!(false));
}

/// R24: ordered decoding, empty list, and invalid/refused inputs.
#[test]
fn structured_decode_ordered_and_invalid() {
    let response = json!({"choices": [{"message": {"content": "{\"subtopics\": [\"Alpha\", \"Beta\"]}"}, "finish_reason": "stop"}]});
    assert_eq!(
        decode_subtopics(&response).unwrap(),
        vec!["Alpha".to_string(), "Beta".to_string()]
    );

    let empty = json!({"choices": [{"message": {"content": "{\"subtopics\": []}"}, "finish_reason": "stop"}]});
    assert!(decode_subtopics(&empty).unwrap().is_empty());

    for bad in [
        json!({"choices": [{"message": {"content": "not json"}, "finish_reason": "stop"}]}),
        json!({"choices": [{"message": {"content": "{\"subtopics\": [1]}"}, "finish_reason": "stop"}]}),
        json!({"choices": [{"message": {"content": null}, "finish_reason": "stop"}]}),
        json!({"choices": []}),
        json!({}),
    ] {
        let error = decode_subtopics(&bad).unwrap_err();
        assert!(!error.is_refused(), "{bad}");
    }

    let refused = json!({"choices": [{"message": {"content": null, "refusal": "no outline"}, "finish_reason": "refusal"}]});
    let error = decode_subtopics(&refused).unwrap_err();
    assert!(error.is_refused());
    assert!(error.to_string().contains("no outline"), "{error}");
}

/// R24: schema request against a loopback stub returns ordered
/// subtopics and sends the report-model knobs.
#[tokio::test]
async fn structured_generate_subtopics_against_stub() {
    let content = json!({"subtopics": ["Market size", "Key drivers"]}).to_string();
    let body = json!({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})
        .to_string();
    let (addr, captured) = serve_once(http_response(200, &body, "application/json")).await;
    let transport = transport_to(addr, "test-api-key");
    let messages = generate_subtopics_messages("Sample trace data", "Sample query");
    let request = SubtopicsRequest {
        model: "gpt-4o",
        messages: &messages,
        temperature: 0.2,
        top_p: 0.95,
    };
    let subtopics = generate_subtopics(&transport, &request).await.unwrap();
    assert_eq!(
        subtopics,
        vec!["Market size".to_string(), "Key drivers".to_string()]
    );

    let captured = captured.await.unwrap();
    assert_eq!(captured.path, "/v1/chat/completions");
    let sent = captured.json_body();
    assert_eq!(sent["model"], json!("gpt-4o"));
    assert_eq!(sent["temperature"], json!(0.2));
    assert_eq!(sent["top_p"], json!(0.95));
    assert_eq!(
        sent["response_format"]["json_schema"]["name"],
        json!("Subtopics")
    );
    assert_eq!(
        sent["response_format"]["json_schema"]["strict"],
        json!(true)
    );
    assert_eq!(sent["messages"][0]["role"], json!("system"));
    assert_eq!(sent["messages"][1]["role"], json!("user"));

    // Invalid content from the stub is a typed error, not a panic.
    let bad_body =
        json!({"choices": [{"message": {"content": "definitely not json"}, "finish_reason": "stop"}]})
            .to_string();
    let (addr, captured) = serve_once(http_response(200, &bad_body, "application/json")).await;
    let transport = transport_to(addr, "test-api-key");
    let error = generate_subtopics(&transport, &request).await.unwrap_err();
    assert!(!error.is_refused());
    let _ = captured.await.unwrap();
}
