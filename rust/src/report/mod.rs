//! Report generation: prompts, client calls, references and assembly.
//!
//! Mode selection (R68) ports `ReportType`, `generate`, and
//! `generate_stream` from
//! `ii_researcher/reasoning/builders/report.py`: [`ReportBuilder`]
//! dispatches `basic` to the single-completion flow (R66) and
//! `advanced` to the outline/introduction/subtopics/references
//! flow (R67), in both the normal and streaming variants. The
//! builder implements the agent's [`ReportGenerator`] seam; in
//! the non-streaming variant the token and stream-event callbacks
//! are ignored, exactly as Python's synchronous completions never
//! fire them. Cancellation is honoured by the calling run, which
//! races both variants against its cancellation handle.

pub mod advanced;
pub mod basic;
pub mod client;
pub mod prompts;
pub mod references;

use std::sync::Arc;

use async_trait::async_trait;

use crate::config::settings::ReportConfig;
use crate::error::Result;
use crate::reasoning::agent::ReportGenerator;
use crate::reasoning::stream::{RunCancellation, TokenCallback as AgentTokenCallback};
use crate::reasoning::trace::Trace;
use crate::tools::history::ToolHistory;
use crate::tools::registry::ToolStreamEvent;

use client::{HttpReportModel, ReportModel, StreamEvent, TokenCallback};
use prompts::current_utc_date;

/// Selected report mode (`ReportType` in Python): `basic` is one
/// completion from the finished trace, `advanced` is outline,
/// introduction, ordered subtopics, and references. The type is
/// defined with the research run (`crate::reasoning::agent`) and
/// re-exported here so report callers have one shared enum.
pub use crate::reasoning::agent::ReportType;

/// Report builder bound to one [`ReportModel`] (Python
/// `ReportBuilder`, minus its dual sync/async clients: both
/// variants ride the one transport-backed model seam).
pub struct ReportBuilder {
    model: Arc<dyn ReportModel>,
}

impl ReportBuilder {
    /// Bind the builder to a (possibly fake) report model.
    pub fn new(model: Arc<dyn ReportModel>) -> ReportBuilder {
        ReportBuilder { model }
    }

    /// Bind the builder to a transport-backed [`HttpReportModel`].
    pub fn from_model(model: HttpReportModel) -> ReportBuilder {
        ReportBuilder {
            model: Arc::new(model),
        }
    }

    /// Build the transport-backed model from a [`ReportConfig`]
    /// (the Python constructor's client wiring from
    /// `get_report_config()`).
    pub fn from_config(config: &ReportConfig) -> Result<ReportBuilder> {
        Ok(ReportBuilder::from_model(HttpReportModel::from_config(
            config,
        )?))
    }

    /// The report model in use.
    pub fn model(&self) -> &dyn ReportModel {
        &*self.model
    }

    /// Generate the full report without streaming, selecting the
    /// flow by `report_type` (Python `generate`).
    pub async fn generate(
        &self,
        tool_history: &ToolHistory,
        trace: &mut Trace,
        report_type: ReportType,
    ) -> Result<String> {
        match report_type {
            ReportType::Basic => basic::generate_report(&*self.model, trace).await,
            ReportType::Advanced => {
                let current_date = current_utc_date();
                advanced::generate_advance_report(&*self.model, tool_history, trace, &current_date)
                    .await
            }
        }
    }

    /// Generate the report with streaming completions, selecting
    /// the flow by `report_type` (Python `generate_stream`).
    pub async fn generate_stream(
        &self,
        tool_history: &ToolHistory,
        trace: &mut Trace,
        report_type: ReportType,
        callback: Option<TokenCallback<'_>>,
        stream_event: Option<StreamEvent<'_>>,
    ) -> Result<String> {
        match report_type {
            ReportType::Basic => {
                basic::generate_report_stream(&*self.model, trace, callback, stream_event).await
            }
            ReportType::Advanced => {
                let current_date = current_utc_date();
                advanced::generate_advance_report_stream(
                    &*self.model,
                    tool_history,
                    trace,
                    &current_date,
                    callback,
                    stream_event,
                )
                .await
            }
        }
    }
}

#[async_trait]
impl ReportGenerator for ReportBuilder {
    async fn generate(
        &self,
        tool_history: &mut ToolHistory,
        trace: &mut Trace,
        report_type: ReportType,
        _stream_event: Option<ToolStreamEvent<'_>>,
        _on_token: Option<AgentTokenCallback<'_>>,
        _cancellation: &RunCancellation,
    ) -> Result<String> {
        // Non-streaming completions never fire the callbacks.
        ReportBuilder::generate(self, tool_history, trace, report_type).await
    }

    async fn generate_stream(
        &self,
        tool_history: &mut ToolHistory,
        trace: &mut Trace,
        report_type: ReportType,
        stream_event: Option<ToolStreamEvent<'_>>,
        on_token: Option<AgentTokenCallback<'_>>,
        _cancellation: &RunCancellation,
    ) -> Result<String> {
        ReportBuilder::generate_stream(
            self,
            tool_history,
            trace,
            report_type,
            on_token,
            stream_event,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::client::test_support::FakeReportModel;
    use super::*;
    use crate::config::settings::LlmConfig;
    use crate::model::transport::test_support::{http_response, serve_once};
    use crate::model::transport::{ModelTransport, TransportConfig};
    use serde_json::json;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    fn make_trace() -> Trace {
        Trace::new("Test query", vec![])
    }

    fn history() -> ToolHistory {
        let mut history = ToolHistory::new();
        history.add_visited_urls(["https://a.example"]);
        history
    }

    fn builder_with(fake: &FakeReportModel) -> ReportBuilder {
        ReportBuilder::new(Arc::new(fake.clone()))
    }

    fn advanced_fake() -> FakeReportModel {
        FakeReportModel {
            subtopics: Ok(vec!["Alpha".to_string(), "Beta".to_string()]),
            ..FakeReportModel::new()
        }
    }

    #[test]
    fn report_type_accepts_basic_and_advanced_only() {
        assert_eq!(ReportType::Basic.as_str(), "basic");
        assert_eq!(ReportType::Advanced.as_str(), "advanced");
        assert_eq!(ReportType::from_string("basic").unwrap(), ReportType::Basic);
        assert_eq!(
            ReportType::from_string("advanced").unwrap(),
            ReportType::Advanced
        );
        let error = ReportType::from_string("fancy").unwrap_err();
        assert_eq!(error.kind(), "input");
        assert!(error
            .public_message()
            .contains("Invalid report type: fancy"));
    }

    #[tokio::test]
    async fn generate_dispatches_basic_and_advanced_to_fake_client() {
        let fake = advanced_fake();
        let builder = builder_with(&fake);

        let mut trace = make_trace();
        let basic = builder
            .generate(&history(), &mut trace, ReportType::Basic)
            .await
            .unwrap();
        assert_eq!(basic, "# Canned report");

        let mut trace = make_trace();
        let advanced = builder
            .generate(&history(), &mut trace, ReportType::Advanced)
            .await
            .unwrap();
        assert_eq!(
            advanced,
            "INTRO\n\nSECTION[Alpha]\n\nSECTION[Beta]\
             \n\n\n## References\n\n- [https://a.example](https://a.example)\n"
        );
        assert_eq!(
            fake.call_log(),
            vec![
                "basic",
                "subtopics",
                "intro",
                "subtopic:Alpha",
                "subtopic:Beta"
            ]
        );
    }

    #[tokio::test]
    async fn generate_stream_dispatches_both_modes_with_fake_client() {
        let mut fake = advanced_fake();
        fake.stream_chunks = vec!["x".to_string()];
        let builder = builder_with(&fake);
        let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let tokens_cb = tokens.clone();

        let mut trace = make_trace();
        let basic = builder
            .generate_stream(
                &history(),
                &mut trace,
                ReportType::Basic,
                Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
                None,
            )
            .await
            .unwrap();
        assert_eq!(basic, "x");

        let tokens_cb = tokens.clone();
        let mut trace = make_trace();
        let advanced = builder
            .generate_stream(
                &history(),
                &mut trace,
                ReportType::Advanced,
                Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            advanced,
            "x\n\nx\n\nx\
             \n\n\n## References\n\n- [https://a.example](https://a.example)\n"
        );
        assert_eq!(
            fake.call_log(),
            vec![
                "basic:stream",
                "subtopics",
                "intro:stream",
                "subtopic:Alpha:stream",
                "subtopic:Beta:stream"
            ]
        );
        // Basic stage token (1) + advanced intro/subtopic tokens
        // (3 stages) + the single unioned reference line, each
        // exactly once.
        assert_eq!(tokens.lock().unwrap().len(), 5);
    }

    #[tokio::test]
    async fn agent_seam_generates_without_firing_callbacks() {
        let fake = advanced_fake();
        let generator: Arc<dyn ReportGenerator> = Arc::new(builder_with(&fake));
        let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let tokens_cb = tokens.clone();
        let mut trace = make_trace();
        let report = generator
            .generate(
                &mut history(),
                &mut trace,
                ReportType::Basic,
                None,
                Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
                &RunCancellation::new(),
            )
            .await
            .unwrap();
        assert_eq!(report, "# Canned report");
        assert!(tokens.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn agent_seam_streams_advanced_report_tokens_once() {
        let mut fake = advanced_fake();
        fake.stream_chunks = vec!["tok".to_string()];
        let generator: Arc<dyn ReportGenerator> = Arc::new(builder_with(&fake));
        let tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let tokens_cb = tokens.clone();
        let mut trace = make_trace();
        let report = generator
            .generate_stream(
                &mut history(),
                &mut trace,
                ReportType::Advanced,
                None,
                Some(&move |t: &str| tokens_cb.lock().unwrap().push(t.to_string())),
                &RunCancellation::new(),
            )
            .await
            .unwrap();
        assert!(report.starts_with("tok\n\ntok\n\ntok"), "{report}");
        assert_eq!(
            *tokens.lock().unwrap(),
            vec![
                "tok",
                "tok",
                "tok",
                "- [https://a.example](https://a.example)\n",
            ]
        );
    }

    #[tokio::test]
    async fn canned_transport_end_to_end_through_mode_selection() {
        let body = json!({
            "choices": [{ "message": { "content": "# Selected basic" }, "finish_reason": "stop" }]
        })
        .to_string();
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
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
        let builder = ReportBuilder::from_model(HttpReportModel::new(transport, llm));
        let mut trace = make_trace();
        let report = builder
            .generate(&history(), &mut trace, ReportType::Basic)
            .await
            .unwrap();
        assert_eq!(report, "# Selected basic");
        let captured = captured.await.unwrap();
        let sent: serde_json::Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("report-x"));
    }

    #[test]
    fn builder_from_config_constructs_transport_model() {
        let config = ReportConfig::default();
        // Construction only: no request is made to the default
        // loopback endpoint.
        let _builder = ReportBuilder::from_config(&config).unwrap();
    }
}
