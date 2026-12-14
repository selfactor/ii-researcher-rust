//! Basic report generation (R66).
//!
//! Ports `generate_report` and `generate_report_stream` from
//! `ii_researcher/reasoning/builders/report.py`: build the basic
//! prompt (R60) from the rendered trace and the original question,
//! then make exactly one report completion call (R64). The
//! non-streaming variant returns that completion verbatim; the
//! streaming variant forwards each delta to the token callback
//! once and emits one cumulative `writing_report` event per
//! delta, returning the accumulated text. Failures propagate to
//! the caller without any retry at this layer, as in Python.

use super::client::{ReportModel, StreamEvent, TokenCallback};
use super::prompts::basic::generate_report_messages;
use crate::error::Result;
use crate::reasoning::trace::Trace;

/// Generate the complete basic report for `trace` with one normal
/// completion (Python `generate_report`).
pub async fn generate_report(model: &dyn ReportModel, trace: &mut Trace) -> Result<String> {
    let trace_text = trace.to_string(None);
    let messages = generate_report_messages(&trace_text, &trace.query.clone());
    model.generate_response(&messages).await
}

/// Generate the basic report for `trace` as one streaming
/// completion (Python `generate_report_stream`): each chunk is
/// forwarded to `callback` once and emitted once as a cumulative
/// `writing_report` event by the client call (R64).
pub async fn generate_report_stream(
    model: &dyn ReportModel,
    trace: &mut Trace,
    callback: Option<TokenCallback<'_>>,
    stream_event: Option<StreamEvent<'_>>,
) -> Result<String> {
    let trace_text = trace.to_string(None);
    let messages = generate_report_messages(&trace_text, &trace.query.clone());
    model
        .generate_stream(&messages, callback, stream_event)
        .await
}

#[cfg(test)]
mod tests {
    use super::super::client::test_support::FakeReportModel;
    use super::super::client::HttpReportModel;
    use super::*;
    use crate::config::settings::LlmConfig;
    use crate::model::transport::test_support::{http_response, serve_once};
    use crate::model::transport::{ModelTransport, TransportConfig};
    use serde_json::{json, Value};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    fn trace() -> Trace {
        Trace::new("Test query", vec![])
    }

    fn fast_model(addr: std::net::SocketAddr) -> HttpReportModel {
        let transport = ModelTransport::new(
            TransportConfig::new(format!("http://{addr}/v1"), "test-key")
                .with_timeout(Duration::from_secs(10))
                .with_max_retries(0),
        )
        .unwrap();
        let llm = LlmConfig {
            report_model: "report-x".to_string(),
            ..Default::default()
        };
        HttpReportModel::new(transport, llm)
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

    #[tokio::test]
    async fn one_canned_completion_produces_the_basic_report() {
        let fake = FakeReportModel::new();
        let mut trace = trace();
        let report = generate_report(&fake, &mut trace).await.unwrap();
        assert_eq!(report, "# Canned report");
        assert_eq!(fake.call_log(), vec!["basic".to_string()]);
        // The prompt carries the rendered trace and the question.
        let seen = fake.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(seen[0][1]
            .content
            .contains("So, the user's question is: 'Test query'"));
        assert!(seen[0][1].content.contains("### Original Question"));
    }

    #[tokio::test]
    async fn streaming_emits_each_chunk_exactly_once() {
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
        let mut trace = trace();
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

    #[tokio::test]
    async fn canned_transport_produces_complete_basic_report() {
        let body = json!({
            "choices": [{ "message": { "content": "# Basic report" }, "finish_reason": "stop" }]
        })
        .to_string();
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let model = fast_model(addr);
        let mut trace = trace();
        let report = generate_report(&model, &mut trace).await.unwrap();
        assert_eq!(report, "# Basic report");
        let captured = captured.await.unwrap();
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("report-x"));
        assert!(sent.get("stream").is_none());
        let user = sent["messages"][1]["content"].as_str().unwrap();
        assert!(user.contains("### Research Process"), "{user}");
        assert!(user.contains("Test query"), "{user}");
    }

    #[tokio::test]
    async fn canned_transport_stream_emits_each_chunk_once() {
        let body = sse_body(&["# ", "Basic"]);
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let model = fast_model(addr);
        let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let tokens_cb = tokens.clone();
        let events_cb = events.clone();
        let mut trace = trace();
        let report = generate_report_stream(
            &model,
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
        assert_eq!(report, "# Basic");
        assert_eq!(*tokens.lock().unwrap(), vec!["# ", "Basic"]);
        assert_eq!(*events.lock().unwrap(), vec!["# ", "# Basic"]);
        let captured = captured.await.unwrap();
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["stream"], json!(true));
    }

    #[tokio::test]
    async fn upstream_failure_propagates_without_a_report() {
        let fake = FakeReportModel {
            fail_if_user_contains: Some("Test query".to_string()),
            ..FakeReportModel::new()
        };
        let mut trace = trace();
        let error = generate_report(&fake, &mut trace).await.unwrap_err();
        assert_eq!(error.kind(), "upstream");
        assert_eq!(fake.call_log(), vec!["basic".to_string()]);
    }
}
