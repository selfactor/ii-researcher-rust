//! MCP `search` tool handler (R82).
//!
//! Port of the `search` tool in `mcp/server.py`:
//!
//! ```python
//! agent = ReasoningAgent(question=question)
//! result = await agent.run()
//! return result
//! ```
//!
//! Python's `ReasoningAgent` defaults are an `Advanced` report and
//! a non-streaming run (`is_stream=False`, no token callback, no
//! stream-event callback, no config overrides), so each MCP call
//! runs exactly one non-streaming advanced research request
//! through the actual research run API
//! ([`RunService::execute`] → one isolated [`ReasoningAgent`] per
//! call, R69–R73) and returns the Markdown report. FastMCP wraps
//! the returned string as one text content block; a tool that
//! raises becomes a text block with `isError: true`. Both shapes
//! are produced here ([`text_result`] / [`error_result`]); the
//! `ii-researcher-mcp` binary (R81) owns the JSON-RPC framing and
//! argument validation around them.
//!
//! Independence: the service is a set of immutable templates
//! (clients, base config, registry, clock). Every call clones
//! them into its own run — fresh trace, tool history, config, and
//! cancellation — so two calls, sequential or concurrent, share
//! no mutable state.
//!
//! Provider failures surface through the typed [`ServiceError`]
//! (the R73 contract deliberately replaces Python's fabricated
//! `Error: ...` strings) and reach the MCP caller as the redacted
//! public message in an error text block.
//!
//! Stdout purity: this path never prints. Python's streaming
//! report builder prints a stage line to stdout, which would
//! corrupt MCP stdio framing. MCP never streams, so that branch
//! is unreachable here in any case, and the shared builder's
//! non-streaming variant prints nothing.
//!
//! The production reporter is the shared
//! [`crate::report::ReportBuilder`] (R64–R68) over an HTTP
//! transport built from the run config, the same construction
//! the CLI binary uses.
//!
//! Cancellation (R73 at the MCP surface): a caller that owns a
//! per-request [`RunCancellation`] passes it to
//! [`search_with_cancellation`] / [`execute_search_call`]; the
//! run's deadline/cancellation race then reaches the model,
//! tools, subprocesses, and report phases, and a cancelled
//! request yields no successful result ([`execute_search_call`]
//! returns `None`).

use std::sync::Arc;

use serde_json::{json, Value};

use crate::config::settings::{AgentConfig, ReportConfig};
use crate::error::{Result, ServiceError};
use crate::model::transport::ModelTransport;
use crate::reasoning::agent::{
    HttpModelClient, ReportGenerator, ReportType, RunRequest, RunService,
};
use crate::reasoning::stream::RunCancellation;
use crate::report::ReportBuilder;

/// The per-call request, mirroring Python's default-constructed
/// `ReasoningAgent`: advanced report, no overrides, no stream
/// events. Deadline and inter-turn delay fall back to the
/// service defaults when the run is created.
pub fn search_request() -> RunRequest {
    RunRequest {
        report_type: ReportType::Advanced,
        ..Default::default()
    }
}

/// Run one non-streaming advanced research request for `question`
/// and return the Markdown report (Python `await agent.run()`).
pub async fn search(service: &RunService, question: &str) -> Result<String> {
    service
        .execute(question, search_request(), None, false)
        .await
}

/// Run one non-streaming advanced research request whose
/// cancellation belongs to the caller: the stdio layer creates
/// one token per `tools/call`, registers it where a
/// `notifications/cancelled` (or stdin EOF) can fire it, and
/// passes it here so cancelling drops the in-flight model/tool/
/// report work and the run returns the typed cancellation error
/// instead of a report (R73).
pub async fn search_with_cancellation(
    service: &RunService,
    question: &str,
    cancellation: RunCancellation,
) -> Result<String> {
    let mut request = search_request();
    request.cancellation = cancellation;
    service.execute(question, request, None, false).await
}

/// Successful MCP `CallToolResult` carrying `text` as its single
/// text content block, as FastMCP returns a `str` tool result.
pub fn text_result(text: &str) -> Value {
    json!({
        "content": [{"type": "text", "text": text}]
    })
}

/// Error MCP `CallToolResult` for a failed research run: the
/// redacted public message as text content with `isError: true`,
/// as FastMCP returns a raised tool error.
pub fn error_result(error: &ServiceError) -> Value {
    json!({
        "content": [{"type": "text", "text": error.public_message()}],
        "isError": true
    })
}

/// Error MCP `CallToolResult` for a service that never started
/// (production construction failed at startup): the startup
/// failure as error text, mirroring a raised tool error.
pub fn unavailable_result(message: &str) -> Value {
    json!({
        "content": [{"type": "text", "text": message}],
        "isError": true
    })
}

/// Run the `search` tool for `question` and map the outcome to a
/// `CallToolResult` value (without the JSON-RPC `id` wrapper,
/// which the binary adds).
pub async fn call_search_tool(service: &RunService, question: &str) -> Value {
    match search(service, question).await {
        Ok(report) => text_result(&report),
        Err(error) => error_result(&error),
    }
}

/// [`call_search_tool`] under a caller-owned cancellation token.
pub async fn call_search_tool_with_cancellation(
    service: &RunService,
    question: &str,
    cancellation: &RunCancellation,
) -> Value {
    match search_with_cancellation(service, question, cancellation.clone()).await {
        Ok(report) => text_result(&report),
        Err(error) => error_result(&error),
    }
}

/// Execute one `search` call for the stdio layer and return its
/// `CallToolResult` value, or `None` when the request was
/// cancelled (via `notifications/cancelled`, EOF, or any other
/// firing of `cancellation`): a cancelled request never yields a
/// successful result, and the binary sends no response for it at
/// all. The check runs before the run starts and again after it
/// finishes, so a cancellation landing while the reporter
/// nevertheless produced a report still suppresses it.
pub async fn execute_search_call(
    service: Option<&RunService>,
    startup_error: Option<&str>,
    question: &str,
    cancellation: &RunCancellation,
) -> Option<Value> {
    if cancellation.is_cancelled() {
        return None;
    }
    let result = match service {
        Some(service) => call_search_tool_with_cancellation(service, question, cancellation).await,
        None => unavailable_result(startup_error.unwrap_or("search service unavailable")),
    };
    if cancellation.is_cancelled() {
        None
    } else {
        Some(result)
    }
}

/// Build the production [`RunService`] from the environment,
/// mirroring the Python server's import-time `load_dotenv()` +
/// per-call `ReasoningAgent(question=...)` construction: the
/// caller loads `.env` first (existing environment wins), then
/// this reads the same `OPENAI_BASE_URL` / `OPENAI_API_KEY` /
/// model keys the Python config reads. The binary builds this
/// once at startup; each `tools/call` still stamps out its own
/// isolated run through the service.
pub fn production_service() -> Result<RunService> {
    let config = AgentConfig::from_env()?;
    let model_transport =
        ModelTransport::from_parts(config.llm.base_url.clone(), config.llm.api_key.clone())?;
    let report_config = ReportConfig {
        llm: config.llm.clone(),
    };
    let reporter: Arc<dyn ReportGenerator> = Arc::new(ReportBuilder::from_config(&report_config)?);
    Ok(
        RunService::new(Arc::new(HttpModelClient::new(model_transport)), reporter)?
            .with_base_config(config),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning::agent::{FixedClock, ModelClient};
    use crate::reasoning::stream::TokenCallback;
    use crate::reasoning::stream::{token_channel, TokenReceiver};
    use crate::reasoning::trace::Trace;
    use crate::tools::history::ToolHistory;
    use crate::tools::registry::ToolStreamEvent;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    const FIXED_DATE: &str = "Mon, 01 Jan 2024 00:00:00 GMT";

    /// Scripted reasoning model: echoes the trace query as a
    /// terminal (non-action) answer, or fails upstream when
    /// `fail` is set. Streaming calls are counted so tests can
    /// prove the MCP path never streams.
    #[derive(Default)]
    struct FakeModel {
        complete_calls: AtomicUsize,
        stream_calls: AtomicUsize,
        fail: Option<ServiceError>,
    }

    #[async_trait]
    impl ModelClient for FakeModel {
        async fn complete(
            &self,
            _config: &AgentConfig,
            trace: &mut Trace,
            _instructions: &str,
            _available_tools: &str,
            _current_date: &str,
            _cancellation: &RunCancellation,
        ) -> Result<String> {
            self.complete_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(error) = &self.fail {
                return Err(error.clone());
            }
            Ok(format!("terminal answer about {}", trace.query))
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
            self.stream_calls.fetch_add(1, Ordering::SeqCst);
            let (_sender, receiver) = token_channel(1);
            Ok(receiver)
        }
    }

    /// Recording reporter: notes the mode, report type, query,
    /// and history sizes at entry, then records one visited URL
    /// so a later run's entry sizes prove its history is fresh.
    #[derive(Default)]
    struct FakeReporter {
        calls: Mutex<Vec<String>>,
        seen: Mutex<Vec<(String, String, usize, usize)>>,
    }

    #[async_trait]
    impl ReportGenerator for FakeReporter {
        async fn generate(
            &self,
            tool_history: &mut ToolHistory,
            trace: &mut Trace,
            report_type: ReportType,
            _stream_event: Option<ToolStreamEvent<'_>>,
            _on_token: Option<TokenCallback<'_>>,
            _cancellation: &RunCancellation,
        ) -> Result<String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("generate:{}", report_type.as_str()));
            self.seen.lock().unwrap().push((
                trace.query.clone(),
                report_type.as_str().to_string(),
                tool_history.get_visited_urls().len(),
                tool_history.get_searched_queries().len(),
            ));
            tool_history
                .add_visited_urls([format!("https://example.com/visited?q={}", trace.query)]);
            Ok(format!("# Report for {}", trace.query))
        }

        async fn generate_stream(
            &self,
            _tool_history: &mut ToolHistory,
            _trace: &mut Trace,
            report_type: ReportType,
            _stream_event: Option<ToolStreamEvent<'_>>,
            _on_token: Option<TokenCallback<'_>>,
            _cancellation: &RunCancellation,
        ) -> Result<String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("generate_stream:{}", report_type.as_str()));
            Ok("# Streamed report (must not be used by MCP)".to_string())
        }
    }

    fn fixture(model: Arc<FakeModel>, reporter: Arc<FakeReporter>) -> RunService {
        RunService::new(model, reporter)
            .unwrap()
            .with_base_config(AgentConfig::default())
            .with_clock(Arc::new(FixedClock::new(FIXED_DATE)))
            .with_inter_turn_delay(Duration::ZERO)
    }

    #[test]
    fn search_request_is_python_defaults() {
        let request = search_request();
        assert_eq!(request.report_type, ReportType::Advanced);
        assert!(request.overrides.is_none());
        assert!(request.stream_event.is_none());
    }

    #[tokio::test]
    async fn runs_one_nonstreaming_advanced_report_as_mcp_text() {
        let model = Arc::new(FakeModel::default());
        let reporter = Arc::new(FakeReporter::default());
        let service = fixture(model.clone(), reporter.clone());

        let report = search(&service, "What is MCP?").await.unwrap();
        assert_eq!(report, "# Report for What is MCP?");
        assert_eq!(model.complete_calls.load(Ordering::SeqCst), 1);
        assert_eq!(model.stream_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            reporter.calls.lock().unwrap().clone(),
            vec!["generate:advanced".to_string()]
        );

        let result = call_search_tool(&service, "What is MCP again?").await;
        assert_eq!(result["content"][0]["type"], "text");
        assert_eq!(
            result["content"][0]["text"],
            "# Report for What is MCP again?"
        );
        assert!(result.get("isError").is_none(), "{result}");
        assert_eq!(model.complete_calls.load(Ordering::SeqCst), 2);
        assert_eq!(model.stream_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn provider_error_surfaces_as_redacted_mcp_error_text() {
        // Built by concatenation so the fixture never holds a
        // literal credential-shaped string.
        let secret = ["sk-", "secret", "value"].concat();
        let model = Arc::new(FakeModel {
            fail: Some(ServiceError::upstream(
                Some("model".to_string()),
                Some(500),
                format!("provider exploded (api_key={secret})"),
            )),
            ..Default::default()
        });
        let reporter = Arc::new(FakeReporter::default());
        let service = fixture(model.clone(), reporter.clone());

        let error = search(&service, "What is MCP?").await.unwrap_err();
        assert_eq!(error.kind(), "upstream");
        assert_eq!(error.to_public_json()["status"], 500);
        assert!(reporter.calls.lock().unwrap().is_empty());

        let result = call_search_tool(&service, "What is MCP?").await;
        assert_eq!(result["content"][0]["type"], "text");
        assert_eq!(result["isError"], true);
        let text = result["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("provider exploded"), "{text}");
        assert!(!text.contains(&secret), "credential leaked: {text}");
        assert!(
            text.contains("[REDACTED]"),
            "redaction marker missing: {text}"
        );
    }

    #[tokio::test]
    async fn two_independent_requests_share_no_run_state() {
        let model = Arc::new(FakeModel::default());
        let reporter = Arc::new(FakeReporter::default());
        let service = fixture(model.clone(), reporter.clone());

        let first = search(&service, "Alpha question").await.unwrap();
        let second = search(&service, "Beta question").await.unwrap();
        assert_eq!(first, "# Report for Alpha question");
        assert_eq!(second, "# Report for Beta question");
        assert!(!first.contains("Beta"), "{first}");
        assert!(!second.contains("Alpha"), "{second}");

        // Concurrent calls on the same service stay independent.
        let (third, fourth) = tokio::join!(
            search(&service, "Gamma question"),
            search(&service, "Delta question")
        );
        assert_eq!(third.unwrap(), "# Report for Gamma question");
        assert_eq!(fourth.unwrap(), "# Report for Delta question");

        let seen = reporter.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 4);
        for (query, report_type, visited_at_entry, searched_at_entry) in &seen {
            assert_eq!(report_type, "advanced", "{query}");
            assert_eq!(visited_at_entry, &0, "fresh history for {query}");
            assert_eq!(searched_at_entry, &0, "fresh history for {query}");
        }
        let mut queries: Vec<&str> = seen.iter().map(|(q, ..)| q.as_str()).collect();
        queries.sort_unstable();
        assert_eq!(
            queries,
            vec![
                "Alpha question",
                "Beta question",
                "Delta question",
                "Gamma question"
            ]
        );
        assert_eq!(model.complete_calls.load(Ordering::SeqCst), 4);
        assert_eq!(model.stream_calls.load(Ordering::SeqCst), 0);
        assert!(reporter
            .calls
            .lock()
            .unwrap()
            .iter()
            .all(|call| call == "generate:advanced"));
    }

    /// Read one HTTP/1.1 request (headers plus Content-Length
    /// body) from a loopback socket; returns the JSON body.
    async fn read_request_body(stream: &mut tokio::net::TcpStream) -> Value {
        use tokio::io::{AsyncReadExt, AsyncWriteExt as _};
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut chunk).await.unwrap();
            assert!(n > 0, "stub client closed early");
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]).to_lowercase();
        let content_length: usize = headers
            .lines()
            .find_map(|line| {
                line.strip_prefix("content-length:")
                    .map(|value| value.trim().parse().unwrap())
            })
            .unwrap_or(0);
        while buf.len() < header_end + content_length {
            let n = stream.read(&mut chunk).await.unwrap();
            assert!(n > 0, "stub client closed mid-body");
            buf.extend_from_slice(&chunk[..n]);
        }
        let _ = stream.flush().await;
        serde_json::from_slice(&buf[header_end..header_end + content_length]).unwrap()
    }

    fn stub_content_for(body: &Value) -> String {
        let system = body["messages"][0]["content"].as_str().unwrap_or("");
        if body.get("response_format").is_some() {
            json!({"subtopics": ["Alpha topic", "Beta topic"]}).to_string()
        } else if body["model"] == "r1" {
            "terminal answer from stub reasoning model".to_string()
        } else if system.contains("report introduction") {
            "# Stub introduction".to_string()
        } else if system.contains("detailed report on the subtopic") {
            "STUB-SECTION-TEXT".to_string()
        } else {
            "# Stub report".to_string()
        }
    }

    /// End-to-end: the production HTTP reporter + reasoning
    /// client run one non-streaming advanced report (outline →
    /// introduction → ordered subtopics → references) against a
    /// loopback stub, and the handler returns it as MCP text.
    #[tokio::test]
    async fn production_reporter_runs_advanced_report_over_loopback() {
        use tokio::io::AsyncWriteExt as _;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let stub_bodies = bodies.clone();
        let stub = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let body = read_request_body(&mut stream).await;
                stub_bodies.lock().unwrap().push(body.clone());
                let payload = json!({
                    "choices": [{
                        "message": {"content": stub_content_for(&body)},
                        "finish_reason": "stop"
                    }]
                });
                let payload = payload.to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                if stream.write_all(response.as_bytes()).await.is_err() {
                    break;
                }
            }
        });

        let mut config = AgentConfig::default();
        let base = format!("http://{addr}/v1");
        config.llm.base_url = base.clone();
        let model_transport = ModelTransport::from_parts(base, "test-key").unwrap();
        let reporter: Arc<dyn ReportGenerator> = Arc::new(
            ReportBuilder::from_config(&ReportConfig {
                llm: config.llm.clone(),
            })
            .unwrap(),
        );
        let service = RunService::new(Arc::new(HttpModelClient::new(model_transport)), reporter)
            .unwrap()
            .with_base_config(config)
            .with_clock(Arc::new(FixedClock::new(FIXED_DATE)))
            .with_inter_turn_delay(Duration::ZERO);

        let result = call_search_tool(&service, "Stub question").await;
        stub.abort();
        assert_eq!(result["content"][0]["type"], "text");
        assert!(result.get("isError").is_none(), "{result}");
        let text = result["content"][0]["text"].as_str().unwrap();
        assert!(text.starts_with("# Stub introduction"), "{text}");
        assert_eq!(text.matches("STUB-SECTION-TEXT").count(), 2, "{text}");
        assert!(text.contains("## References"), "{text}");

        let bodies = bodies.lock().unwrap();
        assert_eq!(bodies.len(), 5, "{bodies:#?}");
        assert!(bodies.iter().all(|body| body.get("stream").is_none()));
        assert_eq!(bodies[0]["model"], "r1", "reasoning call first");
        assert!(bodies[1].get("response_format").is_some(), "outline second");
        assert!(
            bodies[2..].iter().all(|body| body["model"] == "gpt-4o"),
            "report-model stages: {bodies:#?}"
        );
    }

    /// Reasoning model that never answers on its own: it waits
    /// for cancellation, then returns a late terminal answer the
    /// run must discard once cancelled.
    struct BlockingModel;

    #[async_trait]
    impl ModelClient for BlockingModel {
        async fn complete(
            &self,
            _config: &AgentConfig,
            _trace: &mut Trace,
            _instructions: &str,
            _available_tools: &str,
            _current_date: &str,
            cancellation: &RunCancellation,
        ) -> Result<String> {
            cancellation.cancelled().await;
            Ok("late terminal answer".to_string())
        }

        async fn stream(
            &self,
            _config: &AgentConfig,
            _trace: &mut Trace,
            _instructions: &str,
            _available_tools: &str,
            _current_date: &str,
            cancellation: &RunCancellation,
        ) -> Result<TokenReceiver> {
            let cancellation = cancellation.clone();
            let (sender, receiver) = token_channel(1);
            tokio::spawn(async move {
                cancellation.cancelled().await;
                let _ = sender;
            });
            Ok(receiver)
        }
    }

    #[tokio::test]
    async fn pre_cancelled_token_never_starts_a_run() {
        let model = Arc::new(FakeModel::default());
        let reporter = Arc::new(FakeReporter::default());
        let service = fixture(model.clone(), reporter.clone());
        let token = RunCancellation::new();
        token.cancel();

        let error = search_with_cancellation(&service, "What is MCP?", token.clone())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "cancelled");
        assert_eq!(model.complete_calls.load(Ordering::SeqCst), 0);
        assert!(reporter.calls.lock().unwrap().is_empty());

        let suppressed = execute_search_call(Some(&service), None, "What is MCP?", &token).await;
        assert!(suppressed.is_none(), "cancelled call must be suppressed");
    }

    #[tokio::test]
    async fn mid_flight_cancellation_suppresses_the_report() {
        let reporter = Arc::new(FakeReporter::default());
        let service = RunService::new(
            Arc::new(BlockingModel),
            reporter.clone() as Arc<dyn ReportGenerator>,
        )
        .unwrap()
        .with_base_config(AgentConfig::default())
        .with_clock(Arc::new(FixedClock::new(FIXED_DATE)))
        .with_inter_turn_delay(Duration::ZERO);
        let token = RunCancellation::new();

        let run = tokio::spawn({
            let service = service.clone();
            let token = token.clone();
            async move { search_with_cancellation(&service, "Blocking question", token).await }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        token.cancel();
        let error = run.await.unwrap().unwrap_err();
        assert_eq!(error.kind(), "cancelled");
        assert!(reporter.calls.lock().unwrap().is_empty());

        // Through the stdio-facing entry point the same
        // cancellation yields no result value at all.
        let token = RunCancellation::new();
        let call = tokio::spawn({
            let service = service.clone();
            let token = token.clone();
            async move { execute_search_call(Some(&service), None, "Blocking question", &token).await }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        token.cancel();
        assert!(call.await.unwrap().is_none());
    }

    #[tokio::test]
    async fn execute_search_call_success_and_startup_failure_shapes() {
        let model = Arc::new(FakeModel::default());
        let reporter = Arc::new(FakeReporter::default());
        let service = fixture(model, reporter);

        let token = RunCancellation::new();
        let ok = execute_search_call(Some(&service), None, "What is MCP?", &token)
            .await
            .expect("not cancelled");
        assert_eq!(ok["content"][0]["type"], "text");
        assert_eq!(ok["content"][0]["text"], "# Report for What is MCP?");
        assert!(ok.get("isError").is_none(), "{ok}");

        let token = RunCancellation::new();
        let unavailable = execute_search_call(None, Some("startup boom"), "What is MCP?", &token)
            .await
            .expect("not cancelled");
        assert_eq!(unavailable["content"][0]["text"], "startup boom");
        assert_eq!(unavailable["isError"], true);
    }
}
