//! Reasoning chat requests and normal completions (R21, R23).
//!
//! Ports `_get_messages`, `generate_completion`, and the request
//! side of `generate_completion_stream` from
//! `ii_researcher/reasoning/clients/openai_client.py`:
//!
//! * Messages are pinned as system (rendered system prompt), user
//!   (the trace query), then assistant (the rendered trace) with
//!   `prefix=true`, so the model continues the assistant turn.
//! * The normal completion body carries the configured model knobs
//!   and the raw configured stop list.
//! * The streaming body carries the effective stop list: the raw
//!   list on the first turn, plus the closing think tag once the
//!   trace has turns (`LlmConfig::get_effective_stop_sequence`),
//!   and `stream=true`.
//!
//! Python reads the tool descriptions from the global registry and
//! the date from `datetime.now()`; here both are explicit arguments
//! (the report prompt builders use the same fixed-clock seam), and
//! [`get_messages_now`] / [`ReasoningClient::get_messages_now`]
//! supply the live GMT date. Streaming decode itself lives in
//! [`super::stream`]; [`generate_completion_stream`] only builds
//! the streaming request and hands the response to it.

use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use super::stream::DeltaStream;
use super::transport::{ChatMessage, ModelTransport};
use crate::config::settings::{AgentConfig, LlmConfig};
use crate::error::ServiceError;
use crate::reasoning::trace::Trace;

/// Context attached to completion decode failures from this module.
pub const CONTEXT: &str = "model completion";

/// Build the reasoning chat messages for `trace`: system, user,
/// assistant with `prefix=true` (Python `_get_messages`).
///
/// `available_tools` is the registry's formatted tool descriptions
/// and `current_date` is the already-formatted date substituted
/// into the config's system prompt template. `instructions` is
/// rendered into the trace exactly as Python renders it.
pub fn get_messages(
    config: &AgentConfig,
    trace: &mut Trace,
    instructions: Option<&str>,
    available_tools: &str,
    current_date: &str,
) -> Vec<ChatMessage> {
    vec![
        ChatMessage::new(
            "system",
            config.render_system_prompt(available_tools, current_date),
        ),
        ChatMessage::new("user", trace.query.clone()),
        ChatMessage::with_prefix("assistant", trace.to_string(instructions), true),
    ]
}

/// [`get_messages`] with the live GMT date (Python's
/// `datetime.now().strftime("%a, %d %b %Y %H:%M:%S GMT")`).
pub fn get_messages_now(
    config: &AgentConfig,
    trace: &mut Trace,
    instructions: Option<&str>,
    available_tools: &str,
) -> Vec<ChatMessage> {
    get_messages(
        config,
        trace,
        instructions,
        available_tools,
        &current_gmt_datetime(),
    )
}

/// Body of a normal (non-streaming) reasoning completion request:
/// the configured model knobs and the raw configured stop list.
/// The `stream` key is absent, as in Python's `generate_completion`.
pub fn completion_request_body(llm: &LlmConfig, messages: &[ChatMessage]) -> Value {
    json!({
        "model": llm.model,
        "messages": messages,
        "temperature": llm.temperature,
        "top_p": llm.top_p,
        "presence_penalty": llm.presence_penalty,
        "stop": llm.stop_sequence,
    })
}

/// Body of a streaming reasoning completion request: the configured
/// model knobs, `stream=true`, and the effective stop list for the
/// turn (`trace_has_turns` selects the later list that also stops
/// on the closing think tag, as in Python's
/// `generate_completion_stream`).
pub fn streaming_request_body(
    llm: &LlmConfig,
    messages: &[ChatMessage],
    trace_has_turns: bool,
) -> Value {
    json!({
        "model": llm.model,
        "messages": messages,
        "temperature": llm.temperature,
        "top_p": llm.top_p,
        "presence_penalty": llm.presence_penalty,
        "stop": llm.get_effective_stop_sequence(trace_has_turns),
        "stream": true,
    })
}

/// Decode a normal completion response into the first choice's
/// text (Python `response.choices[0].message.content`).
///
/// A response with no choices, no message, or no text content is a
/// [`ServiceError::MalformedResponse`]; transport and upstream
/// failures never reach this function (they surface from
/// [`ModelTransport`] as the same public error type).
pub fn decode_completion(response: &Value) -> Result<String, ServiceError> {
    let malformed = |detail: &str| ServiceError::malformed_response(CONTEXT, detail.to_string());
    let choice = response
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| malformed("response has no choices"))?;
    let message = choice
        .get("message")
        .and_then(Value::as_object)
        .ok_or_else(|| malformed("first choice has no message"))?;
    message
        .get("content")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| malformed("message content is missing or not text"))
}

/// Generate one normal reasoning completion and return the first
/// choice's text (Python `generate_completion`).
pub async fn generate_completion(
    transport: &ModelTransport,
    config: &AgentConfig,
    trace: &mut Trace,
    instructions: Option<&str>,
    available_tools: &str,
    current_date: &str,
) -> Result<String, ServiceError> {
    let messages = get_messages(config, trace, instructions, available_tools, current_date);
    let body = completion_request_body(&config.llm, &messages);
    let response = transport.post_chat_completions(&body).await?;
    decode_completion(&response)
}

/// Start a streaming reasoning completion (Python
/// `generate_completion_stream`): builds the streaming request with
/// the effective stop list for this trace and returns the delta
/// stream from [`super::stream`]. Consume it with
/// [`DeltaStream::next_delta`].
pub async fn generate_completion_stream(
    transport: &ModelTransport,
    config: &AgentConfig,
    trace: &mut Trace,
    instructions: Option<&str>,
    available_tools: &str,
    current_date: &str,
) -> Result<DeltaStream, ServiceError> {
    let messages = get_messages(config, trace, instructions, available_tools, current_date);
    let body = streaming_request_body(&config.llm, &messages, !trace.turns.is_empty());
    super::stream::stream_chat_deltas(transport, &body).await
}

/// Reasoning client bound to one transport and one per-run
/// [`AgentConfig`]: the Python `OpenAIClient` shape with the
/// config made explicit per run instead of read from a global.
pub struct ReasoningClient {
    transport: ModelTransport,
    config: AgentConfig,
}

impl ReasoningClient {
    /// Bind `transport` to `config`'s model knobs and prompts.
    pub fn new(transport: ModelTransport, config: AgentConfig) -> ReasoningClient {
        ReasoningClient { transport, config }
    }

    /// Build the transport from `config.llm`'s base URL and API key
    /// (the Python constructor's `OpenAI`/`AsyncOpenAI` wiring).
    pub fn from_config(config: AgentConfig) -> Result<ReasoningClient, ServiceError> {
        let transport =
            ModelTransport::from_parts(config.llm.base_url.clone(), config.llm.api_key.clone())?;
        Ok(ReasoningClient::new(transport, config))
    }

    /// Transport in use.
    pub fn transport(&self) -> &ModelTransport {
        &self.transport
    }

    /// Per-run config in use.
    pub fn config(&self) -> &AgentConfig {
        &self.config
    }

    /// [`get_messages`] with this client's config.
    pub fn get_messages(
        &self,
        trace: &mut Trace,
        instructions: Option<&str>,
        available_tools: &str,
        current_date: &str,
    ) -> Vec<ChatMessage> {
        get_messages(
            &self.config,
            trace,
            instructions,
            available_tools,
            current_date,
        )
    }

    /// [`get_messages_now`] with this client's config.
    pub fn get_messages_now(
        &self,
        trace: &mut Trace,
        instructions: Option<&str>,
        available_tools: &str,
    ) -> Vec<ChatMessage> {
        get_messages_now(&self.config, trace, instructions, available_tools)
    }

    /// [`generate_completion`] with this client's transport/config.
    pub async fn generate_completion(
        &self,
        trace: &mut Trace,
        instructions: Option<&str>,
        available_tools: &str,
        current_date: &str,
    ) -> Result<String, ServiceError> {
        generate_completion(
            &self.transport,
            &self.config,
            trace,
            instructions,
            available_tools,
            current_date,
        )
        .await
    }

    /// [`generate_completion_stream`] with this client's
    /// transport/config.
    pub async fn generate_completion_stream(
        &self,
        trace: &mut Trace,
        instructions: Option<&str>,
        available_tools: &str,
        current_date: &str,
    ) -> Result<DeltaStream, ServiceError> {
        generate_completion_stream(
            &self.transport,
            &self.config,
            trace,
            instructions,
            available_tools,
            current_date,
        )
        .await
    }
}

/// Format `epoch_seconds` (UTC) like Python's
/// `strftime("%a, %d %b %Y %H:%M:%S GMT")`, for example
/// `Mon, 01 Jan 2024 03:04:05 GMT`. Python formats its local naive
/// `datetime.now()`; the port formats UTC, matching the GMT label
/// Python appends literally. The proleptic Gregorian
/// civil-from-days conversion needs no date crate.
pub fn format_gmt_datetime(epoch_seconds: i64) -> String {
    const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let days = epoch_seconds.div_euclid(86_400);
    let secs = epoch_seconds.rem_euclid(86_400);
    // 1970-01-01 (day 0) was a Thursday; index 0 is Sunday.
    let weekday = WEEKDAYS[(days + 4).rem_euclid(7) as usize];
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    format!(
        "{weekday}, {:02} {} {:04} {:02}:{:02}:{:02} GMT",
        day,
        MONTHS[(month - 1) as usize],
        year,
        secs / 3_600,
        (secs / 60) % 60,
        secs % 60,
    )
}

/// The current GMT datetime formatted like [`format_gmt_datetime`].
pub fn current_gmt_datetime() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    format_gmt_datetime(seconds)
}

#[cfg(test)]
mod tests {
    use super::super::transport::test_support::{http_response, serve_once};
    use super::*;
    use crate::model::transport::TransportConfig;
    use crate::reasoning::output::ModelOutput;
    use crate::reasoning::trace::Turn;
    use serde_json::json;
    use std::time::Duration;

    const TOOLS: &str = "Tool descriptions";
    const DATE: &str = "Mon, 01 Jan 2024 00:00:00 GMT";

    fn config() -> AgentConfig {
        AgentConfig {
            system_prompt: "Test system prompt {available_tools} {current_date}".to_string(),
            ..Default::default()
        }
    }

    fn trace_with_turn() -> Trace {
        Trace::new(
            "Test query",
            vec![Turn::new(
                ModelOutput::new("Turn output"),
                "Turn result",
                None,
            )],
        )
    }

    #[test]
    fn messages_pin_system_user_assistant_order_and_prefix() {
        let config = config();
        let mut trace = Trace::new("Test query", vec![]);
        let messages = get_messages(&config, &mut trace, None, TOOLS, DATE);
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, "system");
        assert_eq!(
            messages[0].content,
            "Test system prompt Tool descriptions Mon, 01 Jan 2024 00:00:00 GMT"
        );
        assert_eq!(messages[0].prefix, None);
        assert_eq!(messages[1].role, "user");
        assert_eq!(messages[1].content, "Test query");
        assert_eq!(messages[1].prefix, None);
        assert_eq!(messages[2].role, "assistant");
        assert_eq!(
            messages[2].content,
            "<think>  \nSo, the user's question is: 'Test query' \n"
        );
        assert_eq!(messages[2].prefix, Some(true));

        // Instructions land in the rendered trace, as Python checks.
        let mut trace = Trace::new("Test query", vec![]);
        let messages = get_messages(&config, &mut trace, Some("Test instructions"), TOOLS, DATE);
        let mut expected_trace = Trace::new("Test query", vec![]);
        assert_eq!(
            messages[2].content,
            expected_trace.to_string(Some("Test instructions"))
        );
        assert!(messages[2].content.contains("Test instructions"));
    }

    #[test]
    fn completion_body_pins_knobs_and_raw_stop_without_stream_key() {
        let config = config();
        let mut trace = trace_with_turn();
        let messages = get_messages(&config, &mut trace, None, TOOLS, DATE);
        let body = completion_request_body(&config.llm, &messages);
        assert_eq!(body["model"], json!("r1"));
        assert_eq!(body["temperature"], json!(0.2));
        assert_eq!(body["top_p"], json!(0.95));
        assert_eq!(body["presence_penalty"], json!(0.0));
        // Raw stop list even though the trace has turns.
        assert_eq!(body["stop"], json!(["<end_code>"]));
        assert!(body.get("stream").is_none());
        assert_eq!(body["messages"][2]["prefix"], json!(true));
    }

    #[test]
    fn streaming_body_pins_effective_stop_for_first_and_later_turns() {
        let config = config();
        let messages = vec![ChatMessage::new("user", "q")];
        let first = streaming_request_body(&config.llm, &messages, false);
        assert_eq!(first["stream"], json!(true));
        assert_eq!(first["stop"], json!(["<end_code>"]));
        assert_eq!(first["model"], json!("r1"));
        assert_eq!(first["temperature"], json!(0.2));
        assert_eq!(first["top_p"], json!(0.95));
        assert_eq!(first["presence_penalty"], json!(0.0));

        let later = streaming_request_body(&config.llm, &messages, true);
        let stop: Vec<&str> = later["stop"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap())
            .collect();
        assert!(stop.contains(&"<end_code>"), "{stop:?}");
        assert!(stop.contains(&"</think>"), "{stop:?}");
    }

    #[test]
    fn gmt_datetime_matches_python_strftime_examples() {
        assert_eq!(format_gmt_datetime(0), "Thu, 01 Jan 1970 00:00:00 GMT");
        assert_eq!(
            format_gmt_datetime(1_704_067_200),
            "Mon, 01 Jan 2024 00:00:00 GMT"
        );
        assert_eq!(
            format_gmt_datetime(1_704_067_200 + 3_661),
            "Mon, 01 Jan 2024 01:01:01 GMT"
        );
        // 2024-02-29 12:00:00 UTC (leap day).
        assert_eq!(
            format_gmt_datetime(1_709_208_000),
            "Thu, 29 Feb 2024 12:00:00 GMT"
        );
    }

    fn completion_response(content: Value) -> Value {
        json!({
            "choices": [{
                "message": { "role": "assistant", "content": content },
                "finish_reason": "stop"
            }]
        })
    }

    #[test]
    fn decode_returns_first_choice_text() {
        let response = json!({
            "choices": [
                { "message": { "content": "first" } },
                { "message": { "content": "second" } }
            ]
        });
        assert_eq!(decode_completion(&response).unwrap(), "first");
        assert_eq!(
            decode_completion(&completion_response(json!(""))).unwrap(),
            ""
        );
    }

    #[test]
    fn decode_rejects_missing_choice_and_content_as_malformed() {
        for response in [
            json!({}),
            json!({ "choices": [] }),
            json!({ "choices": [{}] }),
            completion_response(Value::Null),
            json!({ "choices": [{ "message": { "content": 7 } }] }),
        ] {
            let error = decode_completion(&response).unwrap_err();
            assert_eq!(error.kind(), "malformed_response", "{response}");
        }
    }

    #[tokio::test]
    async fn generate_completion_returns_first_choice_and_pins_request() {
        let body = completion_response(json!("Test completion")).to_string();
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let transport = ModelTransport::new(TransportConfig::new(
            format!("http://{addr}/v1"),
            "test-key",
        ))
        .unwrap();
        let config = config();
        let mut trace = Trace::new("Test query", vec![]);
        let result = generate_completion(&transport, &config, &mut trace, None, TOOLS, DATE)
            .await
            .unwrap();
        assert_eq!(result, "Test completion");

        let captured = captured.await.unwrap();
        assert_eq!(captured.path, "/v1/chat/completions");
        assert_eq!(captured.header("authorization"), Some("Bearer test-key"));
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("r1"));
        assert_eq!(sent["temperature"], json!(0.2));
        assert_eq!(sent["top_p"], json!(0.95));
        assert_eq!(sent["presence_penalty"], json!(0.0));
        assert_eq!(sent["stop"], json!(["<end_code>"]));
        assert!(sent.get("stream").is_none());
        assert_eq!(sent["messages"][0]["role"], json!("system"));
        assert_eq!(sent["messages"][1]["role"], json!("user"));
        assert_eq!(sent["messages"][1]["content"], json!("Test query"));
        assert_eq!(sent["messages"][2]["role"], json!("assistant"));
        assert_eq!(sent["messages"][2]["prefix"], json!(true));
    }

    #[tokio::test]
    async fn generate_completion_passes_instructions_into_trace() {
        let body = completion_response(json!("with instructions")).to_string();
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let transport = ModelTransport::from_parts(format!("http://{addr}"), "test-key").unwrap();
        let config = config();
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
        assert_eq!(result, "with instructions");
        let captured = captured.await.unwrap();
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert!(sent["messages"][2]["content"]
            .as_str()
            .unwrap()
            .contains("Test instructions"));
    }

    #[tokio::test]
    async fn generate_completion_missing_choice_and_upstream_failure_are_public_errors() {
        // Missing choice: malformed response through ServiceError.
        let (addr, captured) =
            serve_once(http_response(200, "{\"choices\":[]}"), Duration::ZERO).await;
        let transport = ModelTransport::from_parts(format!("http://{addr}"), "test-key").unwrap();
        let config = config();
        let mut trace = Trace::new("Test query", vec![]);
        let error = generate_completion(&transport, &config, &mut trace, None, TOOLS, DATE)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "malformed_response");
        assert!(!error.public_message().contains("test-key"));
        let _ = captured.await.unwrap();

        // Upstream failure: status retained, secret not leaked.
        // Zero retries: the single-response stub cannot serve the
        // transport's production retries of a 500.
        let (addr, captured) = serve_once(
            http_response(500, "{\"error\":\"boom test-key\"}"),
            Duration::ZERO,
        )
        .await;
        let transport = ModelTransport::new(
            TransportConfig::new(format!("http://{addr}"), "test-key").with_max_retries(0),
        )
        .unwrap();
        let mut trace = Trace::new("Test query", vec![]);
        let error = generate_completion(&transport, &config, &mut trace, None, TOOLS, DATE)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "upstream");
        assert_eq!(error.to_public_json()["status"], json!(500));
        assert!(!error.public_message().contains("test-key"));
        let _ = captured.await.unwrap();
    }

    #[tokio::test]
    async fn generate_completion_stream_uses_effective_stop_and_yields_deltas() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Test \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"stream\"}}]}\n\n",
            "data: [DONE]\n\n",
        );
        let (addr, captured) = serve_once(http_response(200, sse), Duration::ZERO).await;
        let transport = ModelTransport::from_parts(format!("http://{addr}"), "test-key").unwrap();
        let config = config();
        let mut trace = trace_with_turn();
        let mut stream =
            generate_completion_stream(&transport, &config, &mut trace, None, TOOLS, DATE)
                .await
                .unwrap();
        let mut tokens = Vec::new();
        while let Some(delta) = stream.next_delta().await {
            tokens.push(delta.unwrap());
        }
        assert_eq!(tokens, vec!["Test ", "stream"]);

        let captured = captured.await.unwrap();
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["stream"], json!(true));
        let stop: Vec<&str> = sent["stop"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap())
            .collect();
        assert!(stop.contains(&"</think>"), "later stop list: {stop:?}");
        assert!(stop.contains(&"<end_code>"), "later stop list: {stop:?}");
    }
}
