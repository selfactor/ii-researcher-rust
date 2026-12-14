//! Report completion calls (R64).
//!
//! Ports `_generate_response` and `_generate_stream` from
//! `ii_researcher/reasoning/builders/report.py`. Both variants send
//! the configured report model with the configured temperature and
//! top-p over the shared OpenAI-compatible transport:
//!
//! * Normal mode ([`generate_response`]) returns the first choice's
//!   message content, mirroring `response.choices[0].message.content`.
//! * Streaming mode ([`generate_stream`]) consumes the model SSE
//!   delta stream (R22), forwards every non-empty delta to the
//!   token callback exactly once, and after each delta emits a
//!   cumulative `writing_report` stream event carrying the text
//!   accumulated *within this call* (`{"final_report": <so far>}`),
//!   exactly as the Python `_generate_stream` does per stage. The
//!   returned string is the full accumulated content of the call.
//!
//! Message assembly stays with the report prompt builders
//! (R60–R63). Calls go through the [`ReportModel`] seam so the
//! orchestration modules (R66–R68) can run against fake clients in
//! tests; [`HttpReportModel`] is the transport-backed adapter. The
//! retry/timeout behaviour is inherited from the transport (R20),
//! as the Python calls inherit the OpenAI SDK's.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{json, Value};

use crate::config::settings::{LlmConfig, ReportConfig};
use crate::error::{Result, ServiceError};
use crate::events::EVENT_WRITING_REPORT;
use crate::model::stream::stream_chat_deltas;
use crate::model::structured::{self, StructuredError, SubtopicsRequest};
use crate::model::transport::{ChatMessage, ModelTransport};

/// Context attached to completion decode failures from this module.
pub const CONTEXT: &str = "report completion";

/// Synchronous token callback: receives each streamed delta once,
/// in order, exactly as Python's `callback(content)` receives it.
pub type TokenCallback<'a> = &'a (dyn Fn(&str) + Send + Sync);

/// Stream-event callback: receives `(event_type, data)` pairs such
/// as `("writing_report", {"final_report": <cumulative>})`, as
/// Python's `stream_event` callable does.
pub type StreamEvent<'a> = &'a (dyn Fn(&str, Value) + Send + Sync);

/// Body of a normal report completion request: the report model
/// and its sampling knobs (`_generate_response`). The `stream` key
/// is absent, matching the Python call.
pub fn completion_request_body(llm: &LlmConfig, messages: &[ChatMessage]) -> Value {
    json!({
        "model": llm.report_model,
        "messages": messages,
        "temperature": llm.temperature,
        "top_p": llm.top_p,
    })
}

/// Body of a streaming report completion request: the report model
/// knobs plus `stream=true` (`_generate_stream`).
pub fn streaming_request_body(llm: &LlmConfig, messages: &[ChatMessage]) -> Value {
    json!({
        "model": llm.report_model,
        "messages": messages,
        "temperature": llm.temperature,
        "top_p": llm.top_p,
        "stream": true,
    })
}

/// Decode a normal completion response into the first choice's
/// text (Python `response.choices[0].message.content`).
///
/// A response with no choices, no message, or no text content is a
/// [`ServiceError::MalformedResponse`]; transport and upstream
/// failures never reach this function.
pub fn decode_completion(response: &Value) -> Result<String> {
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

/// One normal report completion (Python `_generate_response`):
/// returns the first choice's text.
pub async fn generate_response(
    transport: &ModelTransport,
    llm: &LlmConfig,
    messages: &[ChatMessage],
) -> Result<String> {
    let body = completion_request_body(llm, messages);
    let response = transport.post_chat_completions(&body).await?;
    decode_completion(&response)
}

/// One streaming report completion (Python `_generate_stream`):
/// forwards each delta to `callback` once and emits a cumulative
/// `writing_report` event per delta, then returns the accumulated
/// content of this call.
pub async fn generate_stream(
    transport: &ModelTransport,
    llm: &LlmConfig,
    messages: &[ChatMessage],
    callback: Option<TokenCallback<'_>>,
    stream_event: Option<StreamEvent<'_>>,
) -> Result<String> {
    let body = streaming_request_body(llm, messages);
    let mut stream = stream_chat_deltas(transport, &body).await?;
    let mut full_content = String::new();
    while let Some(delta) = stream.next_delta().await {
        let content = delta?;
        full_content.push_str(&content);
        if let Some(on_token) = callback {
            on_token(&content);
        }
        if let Some(emit) = stream_event {
            emit(
                EVENT_WRITING_REPORT,
                json!({ "final_report": full_content.clone() }),
            );
        }
    }
    Ok(full_content)
}

/// Map a structured-subtopics failure (R24) onto the shared public
/// error type, preserving the refusal text and finish-reason
/// detail in the malformed-response message.
pub fn structured_error_to_service(error: StructuredError) -> ServiceError {
    match error {
        StructuredError::Service(error) => error,
        StructuredError::Refused { refusal } if refusal.is_empty() => {
            ServiceError::malformed_response(structured::CONTEXT, "model refused the request")
        }
        StructuredError::Refused { refusal } => ServiceError::malformed_response(
            structured::CONTEXT,
            format!("model refused the request: {refusal}"),
        ),
        StructuredError::LengthFinishReason => ServiceError::malformed_response(
            structured::CONTEXT,
            "response ended with finish_reason length",
        ),
        StructuredError::ContentFilterFinishReason => ServiceError::malformed_response(
            structured::CONTEXT,
            "response ended with finish_reason content_filter",
        ),
    }
}

/// The report-model seam used by the orchestration modules
/// (R66–R68): the Python `ReportBuilder`'s two completion calls
/// plus the structured subtopics parse the advanced flow starts
/// with. Implementations return the shared [`ServiceError`] type;
/// structured failures are mapped through
/// [`structured_error_to_service`].
#[async_trait]
pub trait ReportModel: Send + Sync {
    /// One normal completion; first-choice text.
    async fn generate_response(&self, messages: &[ChatMessage]) -> Result<String>;

    /// One streaming completion: each delta goes to `callback`
    /// once and each cumulative prefix (within this call) to
    /// `stream_event` as `writing_report`; returns the full text.
    async fn generate_stream(
        &self,
        messages: &[ChatMessage],
        callback: Option<TokenCallback<'_>>,
        stream_event: Option<StreamEvent<'_>>,
    ) -> Result<String>;

    /// Ordered subtopics for a report outline request (R24).
    async fn generate_subtopics(&self, messages: &[ChatMessage]) -> Result<Vec<String>>;
}

/// Transport-backed [`ReportModel`]: the Python `ReportBuilder`'s
/// OpenAI/AsyncOpenAI pair over the one shared Rust transport,
/// bound to one [`LlmConfig`]'s report model and knobs.
pub struct HttpReportModel {
    transport: ModelTransport,
    llm: LlmConfig,
}

impl HttpReportModel {
    /// Bind the adapter to `transport` and `llm`'s report knobs.
    pub fn new(transport: ModelTransport, llm: LlmConfig) -> HttpReportModel {
        HttpReportModel { transport, llm }
    }

    /// Build from a [`ReportConfig`]: transport from its base URL
    /// and API key (the Python constructor's client wiring).
    pub fn from_config(config: &ReportConfig) -> Result<HttpReportModel> {
        let transport =
            ModelTransport::from_parts(config.llm.base_url.clone(), config.llm.api_key.clone())?;
        Ok(HttpReportModel::new(transport, config.llm.clone()))
    }

    /// Transport in use.
    pub fn transport(&self) -> &ModelTransport {
        &self.transport
    }

    /// Report model settings in use.
    pub fn llm(&self) -> &LlmConfig {
        &self.llm
    }
}

#[async_trait]
impl ReportModel for HttpReportModel {
    async fn generate_response(&self, messages: &[ChatMessage]) -> Result<String> {
        generate_response(&self.transport, &self.llm, messages).await
    }

    async fn generate_stream(
        &self,
        messages: &[ChatMessage],
        callback: Option<TokenCallback<'_>>,
        stream_event: Option<StreamEvent<'_>>,
    ) -> Result<String> {
        generate_stream(&self.transport, &self.llm, messages, callback, stream_event).await
    }

    async fn generate_subtopics(&self, messages: &[ChatMessage]) -> Result<Vec<String>> {
        let request = SubtopicsRequest {
            model: &self.llm.report_model,
            messages,
            temperature: self.llm.temperature,
            top_p: self.llm.top_p,
        };
        structured::generate_subtopics(&self.transport, &request)
            .await
            .map_err(structured_error_to_service)
    }
}

#[async_trait]
impl<M: ReportModel + ?Sized> ReportModel for Arc<M> {
    async fn generate_response(&self, messages: &[ChatMessage]) -> Result<String> {
        (**self).generate_response(messages).await
    }

    async fn generate_stream(
        &self,
        messages: &[ChatMessage],
        callback: Option<TokenCallback<'_>>,
        stream_event: Option<StreamEvent<'_>>,
    ) -> Result<String> {
        (**self)
            .generate_stream(messages, callback, stream_event)
            .await
    }

    async fn generate_subtopics(&self, messages: &[ChatMessage]) -> Result<Vec<String>> {
        (**self).generate_subtopics(messages).await
    }
}

/// Shared fake [`ReportModel`] for the report-module tests.
///
/// Records every call in order (classified by the prompt's system
/// text) and every message list it was shown, then answers from
/// canned fields: `response` for basic completions, `intro` for
/// the introduction, `SECTION[<topic>]` for subtopic sections,
/// `stream_chunks` (replayed per streaming stage) for streaming,
/// and `subtopics` for the outline parse. When
/// `fail_if_user_contains` matches a user message, the response
/// and streaming calls fail with an upstream error instead.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::sync::Mutex;

    /// Classify a prompt by its system text for call logging.
    pub(crate) fn classify(messages: &[ChatMessage]) -> String {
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
    pub(crate) struct FakeReportModel {
        pub calls: Arc<Mutex<Vec<String>>>,
        pub seen: Arc<Mutex<Vec<Vec<ChatMessage>>>>,
        pub response: String,
        pub intro: String,
        pub stream_chunks: Vec<String>,
        pub subtopics: std::result::Result<Vec<String>, ServiceError>,
        pub fail_if_user_contains: Option<String>,
    }

    impl FakeReportModel {
        pub(crate) fn new() -> FakeReportModel {
            FakeReportModel {
                calls: Arc::new(Mutex::new(Vec::new())),
                seen: Arc::new(Mutex::new(Vec::new())),
                response: "# Canned report".to_string(),
                intro: "INTRO".to_string(),
                stream_chunks: Vec::new(),
                subtopics: Ok(Vec::new()),
                fail_if_user_contains: None,
            }
        }

        pub(crate) fn call_log(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }

        fn record(
            &self,
            messages: &[ChatMessage],
            streamed: bool,
        ) -> std::result::Result<String, ServiceError> {
            let kind = classify(messages);
            let suffix = if streamed { ":stream" } else { "" };
            self.calls.lock().unwrap().push(format!("{kind}{suffix}"));
            self.seen.lock().unwrap().push(messages.to_vec());
            let user = messages.get(1).map(|m| m.content.as_str()).unwrap_or("");
            if let Some(marker) = &self.fail_if_user_contains {
                if user.contains(marker.as_str()) {
                    return Err(ServiceError::upstream(
                        Some("model".to_string()),
                        Some(400),
                        "fake report failure",
                    ));
                }
            }
            Ok(kind)
        }

        fn canned_response(&self, kind: &str) -> String {
            if kind == "intro" {
                self.intro.clone()
            } else if let Some(topic) = kind.strip_prefix("subtopic:") {
                format!("SECTION[{topic}]")
            } else {
                self.response.clone()
            }
        }
    }

    #[async_trait]
    impl ReportModel for FakeReportModel {
        async fn generate_response(&self, messages: &[ChatMessage]) -> Result<String> {
            let kind = self.record(messages, false)?;
            Ok(self.canned_response(&kind))
        }

        async fn generate_stream(
            &self,
            messages: &[ChatMessage],
            callback: Option<TokenCallback<'_>>,
            stream_event: Option<StreamEvent<'_>>,
        ) -> Result<String> {
            let kind = self.record(messages, true)?;
            if self.stream_chunks.is_empty() {
                let text = self.canned_response(&kind);
                if let Some(on_token) = callback {
                    on_token(&text);
                }
                if let Some(emit) = stream_event {
                    emit(
                        EVENT_WRITING_REPORT,
                        json!({ "final_report": text.clone() }),
                    );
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
                    emit(
                        EVENT_WRITING_REPORT,
                        json!({ "final_report": full.clone() }),
                    );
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
}

#[cfg(test)]
mod tests {
    use super::test_support::FakeReportModel;
    use super::*;
    use crate::model::transport::test_support::{http_response, serve_once};
    use crate::model::transport::TransportConfig;
    use serde_json::json;
    use std::time::Duration;

    fn report_llm() -> LlmConfig {
        LlmConfig {
            report_model: "report-x".to_string(),
            temperature: 0.7,
            top_p: 0.5,
            ..Default::default()
        }
    }

    fn messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage::new("system", "sys"),
            ChatMessage::new("user", "usr"),
        ]
    }

    fn fast_transport(addr: std::net::SocketAddr) -> ModelTransport {
        ModelTransport::new(
            TransportConfig::new(format!("http://{addr}/v1"), "test-key")
                .with_timeout(Duration::from_secs(10))
                .with_max_retries(0),
        )
        .unwrap()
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

    #[test]
    fn request_bodies_pin_report_model_and_knobs() {
        let llm = report_llm();
        let msgs = messages();
        let normal = completion_request_body(&llm, &msgs);
        assert_eq!(normal["model"], json!("report-x"));
        assert_eq!(normal["temperature"], json!(0.7));
        assert_eq!(normal["top_p"], json!(0.5));
        assert!(normal.get("stream").is_none(), "{normal}");
        assert!(normal.get("stop").is_none(), "{normal}");
        assert!(normal.get("presence_penalty").is_none(), "{normal}");

        let streaming = streaming_request_body(&llm, &msgs);
        assert_eq!(streaming["model"], json!("report-x"));
        assert_eq!(streaming["stream"], json!(true));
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
        for bad in [
            json!({}),
            json!({ "choices": [] }),
            json!({ "choices": [{ "message": { "content": null } }] }),
        ] {
            let error = decode_completion(&bad).unwrap_err();
            assert_eq!(error.kind(), "malformed_response", "{bad}");
            assert_eq!(error.to_public_json()["context"], "report completion");
        }
    }

    #[test]
    fn structured_failures_map_to_service_errors() {
        let refused = structured_error_to_service(StructuredError::Refused {
            refusal: "cannot outline".to_string(),
        });
        assert_eq!(refused.kind(), "malformed_response");
        assert!(
            refused.public_message().contains("cannot outline"),
            "{refused}"
        );

        let bare = structured_error_to_service(StructuredError::Refused {
            refusal: String::new(),
        });
        assert!(bare.public_message().contains("refused"), "{bare}");

        let length = structured_error_to_service(StructuredError::LengthFinishReason);
        assert!(length.public_message().contains("length"), "{length}");

        let filtered = structured_error_to_service(StructuredError::ContentFilterFinishReason);
        assert!(
            filtered.public_message().contains("content_filter"),
            "{filtered}"
        );

        let inner = ServiceError::upstream(Some("model".to_string()), Some(429), "busy");
        let mapped = structured_error_to_service(StructuredError::Service(inner.clone()));
        assert_eq!(mapped, inner);
    }

    #[tokio::test]
    async fn normal_completion_returns_first_choice_over_transport() {
        let body = json!({
            "choices": [
                { "message": { "content": "report body" }, "finish_reason": "stop" },
                { "message": { "content": "ignored" }, "finish_reason": "stop" }
            ]
        })
        .to_string();
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let transport = fast_transport(addr);
        let result = generate_response(&transport, &report_llm(), &messages())
            .await
            .unwrap();
        assert_eq!(result, "report body");
        let captured = captured.await.unwrap();
        assert_eq!(captured.path, "/v1/chat/completions");
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("report-x"));
        assert_eq!(sent["temperature"], json!(0.7));
        assert_eq!(sent["top_p"], json!(0.5));
        assert!(sent.get("stream").is_none());
    }

    #[tokio::test]
    async fn streaming_forwards_each_chunk_once_with_cumulative_events() {
        let body = sse_body(&["Hel", "lo"]);
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let transport = fast_transport(addr);
        let model = HttpReportModel::new(transport, report_llm());

        let tokens: std::sync::Arc<std::sync::Mutex<Vec<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let events: std::sync::Arc<std::sync::Mutex<Vec<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let tokens_cb = tokens.clone();
        let events_cb = events.clone();
        let result = model
            .generate_stream(
                &messages(),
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
        assert_eq!(result, "Hello");
        assert_eq!(*tokens.lock().unwrap(), vec!["Hel", "lo"]);
        assert_eq!(*events.lock().unwrap(), vec!["Hel", "Hello"]);

        let captured = captured.await.unwrap();
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("report-x"));
        assert_eq!(sent["stream"], json!(true));
    }

    #[tokio::test]
    async fn subtopics_over_transport_use_schema_and_report_knobs() {
        let content = json!({ "subtopics": ["Alpha", "Beta"] }).to_string();
        let body = json!({
            "choices": [{ "message": { "content": content }, "finish_reason": "stop" }]
        })
        .to_string();
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let config = ReportConfig { llm: report_llm() };
        let model = HttpReportModel::new(fast_transport(addr), config.llm.clone());
        let subtopics = model.generate_subtopics(&messages()).await.unwrap();
        assert_eq!(subtopics, vec!["Alpha", "Beta"]);
        let captured = captured.await.unwrap();
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("report-x"));
        assert_eq!(sent["temperature"], json!(0.7));
        assert_eq!(
            sent["response_format"]["json_schema"]["name"],
            json!("Subtopics")
        );
    }

    #[tokio::test]
    async fn arc_fake_delegates_through_report_model() {
        let fake = Arc::new(FakeReportModel::new());
        let via_arc: Arc<dyn ReportModel> = fake.clone();
        let result = via_arc.generate_response(&messages()).await.unwrap();
        assert_eq!(result, "# Canned report");
        assert_eq!(fake.call_log(), vec!["other".to_string()]);
    }
}
