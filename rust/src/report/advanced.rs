//! Advanced report generation (R67).
//!
//! Ports `generate_advance_report` and
//! `generate_advance_report_stream` from
//! `ii_researcher/reasoning/builders/report.py`:
//!
//! 1. Outline: one structured subtopics parse (R24) over the
//!    outline prompt (R61) — always the non-streaming parse call,
//!    in both variants, exactly as in Python.
//! 2. Introduction: one completion over the introduction prompt
//!    (R62).
//! 3. Subtopics in outline order: one completion each over the
//!    subtopic prompt (R63), with the content accumulated so far
//!    (introduction plus every earlier section, joined by
//!    `"\n\n"`) passed through as prior content.
//! 4. References (R65): the non-streaming variant keeps the two
//!    history groups separate; the streaming variant unions them
//!    and streams each line.
//!
//! The streaming variant runs stages 2–3 through the streaming
//! completion call (R64), so token callbacks fire per delta and
//! each stage emits its own cumulative `writing_report` events,
//! restarting per stage as in Python. Any failed stage returns
//! its error immediately: later stages never run and no stage is
//! attempted twice.
//!
//! The formatted current date (`'%B %d, %Y'`) is an explicit
//! argument so tests pin a fixed clock, matching the prompt
//! builders (R62/R63).

use super::client::{ReportModel, StreamEvent, TokenCallback};
use super::prompts::intro::generate_introduction_messages;
use super::prompts::outline::generate_subtopics_messages;
use super::prompts::subtopic::generate_subtopic_report_messages;
use super::references;
use crate::error::Result;
use crate::reasoning::trace::Trace;
use crate::tools::history::ToolHistory;

/// Generate the complete advanced report for `trace`:
/// outline, introduction, ordered subtopics with accumulated
/// context, then references (Python `generate_advance_report`).
pub async fn generate_advance_report(
    model: &dyn ReportModel,
    tool_history: &ToolHistory,
    trace: &mut Trace,
    current_date: &str,
) -> Result<String> {
    let trace_text = trace.to_string(None);
    let query = trace.query.clone();

    let outline_messages = generate_subtopics_messages(&trace_text, &query);
    let subtopics = model.generate_subtopics(&outline_messages).await?;

    let intro_messages = generate_introduction_messages(&trace_text, &query, current_date);
    let introduction = model.generate_response(&intro_messages).await?;

    let mut content = introduction;
    for subtopic in &subtopics {
        let messages = generate_subtopic_report_messages(
            &trace_text,
            &content,
            &subtopics,
            subtopic,
            &query,
            current_date,
        );
        let section = model.generate_response(&messages).await?;
        content.push_str("\n\n");
        content.push_str(&section);
    }

    let refs = references::generate_references(tool_history);
    content.push_str(&refs);
    Ok(content)
}

/// Generate the advanced report for `trace` with streaming
/// completions for the introduction and subtopic stages and
/// streamed references (Python `generate_advance_report_stream`).
/// The outline parse stays a single non-streaming call.
pub async fn generate_advance_report_stream(
    model: &dyn ReportModel,
    tool_history: &ToolHistory,
    trace: &mut Trace,
    current_date: &str,
    callback: Option<TokenCallback<'_>>,
    stream_event: Option<StreamEvent<'_>>,
) -> Result<String> {
    let trace_text = trace.to_string(None);
    let query = trace.query.clone();

    let outline_messages = generate_subtopics_messages(&trace_text, &query);
    let subtopics = model.generate_subtopics(&outline_messages).await?;

    let intro_messages = generate_introduction_messages(&trace_text, &query, current_date);
    let introduction = model
        .generate_stream(&intro_messages, callback, stream_event)
        .await?;

    let mut content = introduction;
    for subtopic in &subtopics {
        let messages = generate_subtopic_report_messages(
            &trace_text,
            &content,
            &subtopics,
            subtopic,
            &query,
            current_date,
        );
        let section = model
            .generate_stream(&messages, callback, stream_event)
            .await?;
        content.push_str("\n\n");
        content.push_str(&section);
    }

    let refs = references::generate_references_stream(tool_history, callback, stream_event);
    content.push_str(&refs);
    Ok(content)
}

#[cfg(test)]
mod tests {
    use super::super::client::test_support::FakeReportModel;
    use super::super::client::HttpReportModel;
    use super::*;
    use crate::config::settings::LlmConfig;
    use crate::error::ServiceError;
    use crate::model::transport::test_support::{http_response, serve_sequence};
    use crate::model::transport::{ModelTransport, TransportConfig};
    use serde_json::{json, Value};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    const DATE: &str = "December 13, 2026";

    fn trace() -> Trace {
        Trace::new("Test query", vec![])
    }

    fn history() -> ToolHistory {
        let mut history = ToolHistory::new();
        history.add_visited_urls(["https://b.example"]);
        history.add_searched_queries(["https://a.example"]);
        history
    }

    fn fake_with_subtopics(subtopics: &[&str]) -> FakeReportModel {
        FakeReportModel {
            subtopics: Ok(subtopics.iter().map(|s| s.to_string()).collect()),
            ..FakeReportModel::new()
        }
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

    fn completion_body(content: &str) -> String {
        json!({
            "choices": [{ "message": { "content": content }, "finish_reason": "stop" }]
        })
        .to_string()
    }

    fn subtopics_body(subtopics: &[&str]) -> String {
        let content = json!({ "subtopics": subtopics }).to_string();
        completion_body(&content)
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
    async fn outline_intro_subtopics_then_references_in_order() {
        let fake = fake_with_subtopics(&["Alpha", "Beta"]);
        let mut trace = trace();
        let report = generate_advance_report(&fake, &history(), &mut trace, DATE)
            .await
            .unwrap();
        assert_eq!(
            report,
            "INTRO\n\nSECTION[Alpha]\n\nSECTION[Beta]\
             \n\n\n## References\n\n\
             - [https://b.example](https://b.example)\n\
             - [https://a.example](https://a.example)\n"
        );
        assert_eq!(
            fake.call_log(),
            vec!["subtopics", "intro", "subtopic:Alpha", "subtopic:Beta"]
        );
    }

    #[tokio::test]
    async fn subtopics_receive_accumulated_prior_content() {
        let fake = fake_with_subtopics(&["Alpha", "Beta"]);
        let mut trace = trace();
        generate_advance_report(&fake, &ToolHistory::new(), &mut trace, DATE)
            .await
            .unwrap();
        let seen = fake.seen.lock().unwrap();
        // Outline, intro, Alpha, Beta.
        assert_eq!(seen.len(), 4);
        let alpha_user = &seen[2][1].content;
        assert!(
            alpha_user.contains("Content from previous subtopics:\nINTRO\n"),
            "{alpha_user}"
        );
        assert!(!alpha_user.contains("SECTION[Alpha]"), "{alpha_user}");
        let beta_user = &seen[3][1].content;
        assert!(
            beta_user.contains("Content from previous subtopics:\nINTRO\n\nSECTION[Alpha]\n"),
            "{beta_user}"
        );
        // Ordered outline in Python repr style, fixed date embedded.
        assert!(beta_user.contains("['Alpha', 'Beta']"), "{beta_user}");
        assert!(beta_user.contains(DATE), "{beta_user}");
    }

    #[tokio::test]
    async fn failed_subtopic_stage_errors_without_completing_later_stages() {
        let mut fake = fake_with_subtopics(&["Alpha", "Beta", "Gamma"]);
        fake.fail_if_user_contains =
            Some("currently writing the report on the subtopic: Beta".to_string());
        let mut trace = trace();
        let error = generate_advance_report(&fake, &history(), &mut trace, DATE)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "upstream");
        // Beta attempted exactly once; Gamma and references never run.
        assert_eq!(
            fake.call_log(),
            vec!["subtopics", "intro", "subtopic:Alpha", "subtopic:Beta"]
        );
    }

    #[tokio::test]
    async fn failed_outline_stage_runs_no_completion() {
        let mut fake = FakeReportModel::new();
        fake.subtopics = Err(ServiceError::upstream(
            Some("model".to_string()),
            Some(500),
            "outline failed",
        ));
        let mut trace = trace();
        let error = generate_advance_report(&fake, &history(), &mut trace, DATE)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "upstream");
        assert_eq!(fake.call_log(), vec!["subtopics"]);
    }

    #[tokio::test]
    async fn failed_introduction_stage_skips_subtopics_and_references() {
        let mut fake = fake_with_subtopics(&["Alpha"]);
        fake.fail_if_user_contains = Some("report introduction on the topic".to_string());
        let mut trace = trace();
        let error = generate_advance_report(&fake, &history(), &mut trace, DATE)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "upstream");
        assert_eq!(fake.call_log(), vec!["subtopics", "intro"]);
    }

    #[tokio::test]
    async fn streaming_runs_stages_in_order_and_streams_union_references() {
        let mut fake = fake_with_subtopics(&["Alpha", "Beta"]);
        fake.stream_chunks = vec!["chunk-".to_string(), "x".to_string()];
        let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let tokens_cb = tokens.clone();
        let events_cb = events.clone();
        let mut trace = trace();
        let report = generate_advance_report_stream(
            &fake,
            &history(),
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
        // Each completion stage returns the replayed chunks; the
        // streaming references union sorts a.example before b.example.
        assert_eq!(
            report,
            "chunk-x\n\nchunk-x\n\nchunk-x\
             \n\n\n## References\n\n\
             - [https://a.example](https://a.example)\n\
             - [https://b.example](https://b.example)\n"
        );
        assert_eq!(
            fake.call_log(),
            vec![
                "subtopics",
                "intro:stream",
                "subtopic:Alpha:stream",
                "subtopic:Beta:stream"
            ]
        );
        let tokens = tokens.lock().unwrap().clone();
        assert_eq!(
            tokens,
            vec![
                "chunk-",
                "x",
                "chunk-",
                "x",
                "chunk-",
                "x",
                "- [https://a.example](https://a.example)\n",
                "- [https://b.example](https://b.example)\n",
            ]
        );
        // Cumulative events restart per stage (Python _generate_stream
        // accumulates within each call), then references accumulate
        // from their header.
        let events = events.lock().unwrap().clone();
        assert_eq!(
            events,
            vec![
                "chunk-",
                "chunk-x",
                "chunk-",
                "chunk-x",
                "chunk-",
                "chunk-x",
                "\n\n\n## References\n\n",
                "\n\n\n## References\n\n- [https://a.example](https://a.example)\n",
                "\n\n\n## References\n\n- [https://a.example](https://a.example)\n- [https://b.example](https://b.example)\n",
            ]
        );
    }

    #[tokio::test]
    async fn canned_transport_assembles_advanced_report_in_order() {
        let responses = vec![
            http_response(200, &subtopics_body(&["Alpha", "Beta"])),
            http_response(200, &completion_body("INTRO-TEXT")),
            http_response(200, &completion_body("ALPHA-TEXT")),
            http_response(200, &completion_body("BETA-TEXT")),
        ];
        let (addr, captured) = serve_sequence(responses).await;
        let model = fast_model(addr);
        let mut trace = trace();
        let report = generate_advance_report(&model, &history(), &mut trace, DATE)
            .await
            .unwrap();
        assert_eq!(
            report,
            "INTRO-TEXT\n\nALPHA-TEXT\n\nBETA-TEXT\
             \n\n\n## References\n\n\
             - [https://b.example](https://b.example)\n\
             - [https://a.example](https://a.example)\n"
        );
        let captured = captured.await.unwrap();
        assert_eq!(captured.len(), 4);
        let sent0: Value = serde_json::from_str(&captured[0].body).unwrap();
        assert_eq!(
            sent0["response_format"]["json_schema"]["name"],
            json!("Subtopics")
        );
        let sent1: Value = serde_json::from_str(&captured[1].body).unwrap();
        assert!(sent1["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("report introduction on the topic"));
        let sent2: Value = serde_json::from_str(&captured[2].body).unwrap();
        let alpha_user = sent2["messages"][1]["content"].as_str().unwrap();
        assert!(alpha_user.contains("currently writing the report on the subtopic: Alpha."));
        assert!(alpha_user.contains("INTRO-TEXT"));
        let sent3: Value = serde_json::from_str(&captured[3].body).unwrap();
        let beta_user = sent3["messages"][1]["content"].as_str().unwrap();
        assert!(beta_user.contains("currently writing the report on the subtopic: Beta."));
        assert!(
            beta_user.contains("INTRO-TEXT\n\nALPHA-TEXT"),
            "{beta_user}"
        );
    }

    #[tokio::test]
    async fn canned_transport_stream_assembles_advanced_report() {
        let responses = vec![
            http_response(200, &subtopics_body(&["Alpha", "Beta"])),
            http_response(200, &sse_body(&["INTRO"])),
            http_response(200, &sse_body(&["ALPHA"])),
            http_response(200, &sse_body(&["BETA"])),
        ];
        let (addr, captured) = serve_sequence(responses).await;
        let model = fast_model(addr);
        let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let tokens_cb = tokens.clone();
        let mut trace = trace();
        let report = generate_advance_report_stream(
            &model,
            &history(),
            &mut trace,
            DATE,
            Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            report,
            "INTRO\n\nALPHA\n\nBETA\
             \n\n\n## References\n\n\
             - [https://a.example](https://a.example)\n\
             - [https://b.example](https://b.example)\n"
        );
        assert_eq!(
            *tokens.lock().unwrap(),
            vec![
                "INTRO",
                "ALPHA",
                "BETA",
                "- [https://a.example](https://a.example)\n",
                "- [https://b.example](https://b.example)\n",
            ]
        );
        let captured = captured.await.unwrap();
        assert_eq!(captured.len(), 4);
        for request in &captured[1..] {
            let sent: Value = serde_json::from_str(&request.body).unwrap();
            assert_eq!(sent["stream"], json!(true));
        }
    }

    #[tokio::test]
    async fn canned_transport_failure_stops_after_the_failed_stage() {
        let responses = vec![
            http_response(200, &subtopics_body(&["Alpha", "Beta"])),
            http_response(400, "{\"error\":\"intro refused\"}"),
        ];
        let (addr, captured) = serve_sequence(responses).await;
        let model = fast_model(addr);
        let mut trace = trace();
        let error = generate_advance_report(&model, &history(), &mut trace, DATE)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "upstream");
        let captured = captured.await.unwrap();
        assert_eq!(captured.len(), 2);
    }
}
