//! The research run: construction, action/terminal loop, deadline
//! and cancellation (R69, R71, R72, R73).
//!
//! Port of `ii_researcher/reasoning/agent.py` (`ReasoningAgent`):
//!
//! * Construction (R69) builds one run's question, clock-rendered
//!   instructions, per-run config (overrides applied through
//!   [`AgentConfig::with_overrides`], R05), trace, tool history,
//!   registry (reset, as Python resets every tool), and injected
//!   model/report clients. Nothing is shared between two runs
//!   except the service-level templates in [`RunService`], which
//!   are cloned into each run.
//! * The loop (R71/R72) mirrors Python `run`: generate (streamed
//!   or not), parse with [`ModelOutput::from_string`], dispatch
//!   an action through [`crate::tools::dispatch::execute_action`]
//!   and append the turn with result and suffix, sleep the
//!   inter-turn delay (injectable via [`TurnSleeper`]; Python
//!   sleeps one second), or finish: mark the output last, append
//!   it, generate exactly one report through the selected
//!   [`ReportGenerator`], append the final report turn, and
//!   return the Markdown.
//! * Deadline/cancellation (R73): every phase (model call, stream
//!   wait, tool execution, report generation, inter-turn sleep)
//!   races the run's [`RunCancellation`] and deadline, so
//!   cancelling drops the in-flight future — reaching the model
//!   request, tool work, and any subprocess a tool owns (tokio
//!   children die with their future when spawned with
//!   `kill_on_drop`). After each phase the run re-checks, so a
//!   run cancelled while a callee nevertheless returned success
//!   still fails: it appends no final turn and returns no
//!   `Ok(report)`, so a dropped run cannot emit a successful
//!   completion later. Python caught `TimeoutError`/
//!   `CancelledError` and fabricated `Error: ...` content that
//!   flowed into report generation; the Rust port propagates the
//!   typed error instead, which is the R73 contract.
//!
//! [`RunService`] is the injectable run service shared by the CLI,
//! HTTP, and MCP surfaces: it owns the model client, report
//! generator, base config, tool registry template, clock, sleeper,
//! and default deadline (from `SEARCH_PROCESS_TIMEOUT`, R03), and
//! stamps out one isolated [`ReasoningAgent`] per request.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use crate::config::runtime::RuntimeConfig;
use crate::config::settings::{AgentConfig, LlmConfig};
use crate::error::{Result, ServiceError};
use crate::tools::dispatch;
use crate::tools::history::ToolHistory;
use crate::tools::registry::{ToolRegistry, ToolStreamEvent};

use super::action::Action;
use super::depth::{DepthProgress, ResearchDepth};
use super::output::ModelOutput;
use super::stream::{
    process_stream as process_token_stream, RunCancellation, StreamProcessing, StreamTermination,
    TokenCallback, TokenReceiver, TokenSource, RUN_OPERATION,
};
use super::trace::{Trace, Turn};

/// Stream-event callback handed to tools and the report builder:
/// `(event_type, data)`, as Python's `stream_event`.
pub type StreamEventFn = Arc<dyn Fn(&str, Value) + Send + Sync>;

/// Selected report mode (`ReportType` in
/// `ii_researcher/reasoning/builders/report.py`). The agent
/// default is `Advanced`, matching Python's constructor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReportType {
    /// One completion from the finished trace.
    Basic,
    /// Outline, introduction, subtopics, and references.
    #[default]
    Advanced,
}

impl ReportType {
    /// The Python string value (`"basic"` / `"advanced"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            ReportType::Basic => "basic",
            ReportType::Advanced => "advanced",
        }
    }

    /// Parse `"basic"` / `"advanced"` (case-insensitive).
    /// Anything else is the Python `ValueError` text, typed.
    pub fn from_string(value: &str) -> Result<ReportType> {
        match value.to_ascii_lowercase().as_str() {
            "basic" => Ok(ReportType::Basic),
            "advanced" => Ok(ReportType::Advanced),
            _ => Err(ServiceError::input(format!("Invalid report type: {value}"))),
        }
    }
}

/// Clock for the per-run date rendered into the instructions.
/// Python formats `datetime.now()` as `"%a, %d %b %Y %H:%M:%S GMT"`.
pub trait RunClock: Send + Sync {
    /// Current time in the Python agent format.
    fn now_formatted(&self) -> String;
}

/// Wall-clock [`RunClock`] over the system clock (UTC).
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemClock;

impl RunClock for SystemClock {
    fn now_formatted(&self) -> String {
        format_agent_datetime(crate::events::epoch_seconds() as i64)
    }
}

/// A clock pinned to one formatted string, for tests and fixtures.
#[derive(Clone, Debug)]
pub struct FixedClock {
    formatted: String,
}

impl FixedClock {
    /// A clock always reporting `formatted`.
    pub fn new(formatted: impl Into<String>) -> FixedClock {
        FixedClock {
            formatted: formatted.into(),
        }
    }
}

impl RunClock for FixedClock {
    fn now_formatted(&self) -> String {
        self.formatted.clone()
    }
}

/// Format `epoch_seconds` (UTC) like Python's
/// `strftime("%a, %d %b %Y %H:%M:%S GMT")`, for example
/// `"Thu, 01 Jan 1970 00:00:00 GMT"`. Delegates to the model
/// module's formatter so the agent clock and the model client's
/// system-prompt date can never diverge.
pub fn format_agent_datetime(epoch_seconds: i64) -> String {
    crate::model::reasoning::format_gmt_datetime(epoch_seconds)
}

/// The inter-turn delay between an action turn and the next model
/// call (Python `asyncio.sleep(1)`). Injectable so tests can
/// record requests without waiting.
#[async_trait]
pub trait TurnSleeper: Send + Sync {
    /// Wait out one inter-turn delay.
    async fn sleep(&self, duration: Duration);
}

/// [`TurnSleeper`] over `tokio::time::sleep`.
#[derive(Clone, Copy, Debug, Default)]
pub struct TokioTurnSleeper;

#[async_trait]
impl TurnSleeper for TokioTurnSleeper {
    async fn sleep(&self, duration: Duration) {
        tokio::time::sleep(duration).await;
    }
}

/// Python's fixed inter-turn delay (`await asyncio.sleep(1)`).
pub const DEFAULT_INTER_TURN_DELAY: Duration = Duration::from_secs(1);

/// The reasoning model seam: Python's `OpenAIClient`
/// `generate_completion` / `generate_completion_stream`, with the
/// per-run config, trace, instructions, tool descriptions, and
/// formatted date passed explicitly (the signature the landed
/// [`crate::model::reasoning`] free functions take). Tests inject
/// scripted fakes through the same trait; the HTTP-backed adapter
/// is [`HttpModelClient`]. Both methods receive the run
/// cancellation handle; the agent additionally races every call
/// against it, so cancelling drops the in-flight future even for
/// adapters that never poll the handle.
#[async_trait]
pub trait ModelClient: Send + Sync {
    /// One non-streaming completion; first-choice text.
    async fn complete(
        &self,
        config: &AgentConfig,
        trace: &mut Trace,
        instructions: &str,
        available_tools: &str,
        current_date: &str,
        cancellation: &RunCancellation,
    ) -> Result<String>;

    /// One streaming completion as a token channel: `Ok(token)`
    /// per delta, terminal `Err` on upstream failure, then close.
    async fn stream(
        &self,
        config: &AgentConfig,
        trace: &mut Trace,
        instructions: &str,
        available_tools: &str,
        current_date: &str,
        cancellation: &RunCancellation,
    ) -> Result<TokenReceiver>;
}

/// HTTP-backed [`ModelClient`] over the shared model transport
/// and the landed reasoning request/decode functions (R21–R23).
/// Streaming pumps [`crate::model::stream::DeltaStream`] deltas
/// into a token channel in a spawned task; cancelling the run
/// drops the pump, which drops the delta stream and closes the
/// upstream connection.
pub struct HttpModelClient {
    transport: crate::model::transport::ModelTransport,
}

impl HttpModelClient {
    /// Bind the adapter to a transport built from the run
    /// config's base URL and API key (done per service, not per
    /// turn; per-turn knobs ride in the request config).
    pub fn new(transport: crate::model::transport::ModelTransport) -> HttpModelClient {
        HttpModelClient { transport }
    }

    /// Build from one config's `llm` endpoint settings.
    pub fn from_llm(llm: &LlmConfig) -> Result<HttpModelClient> {
        Ok(HttpModelClient {
            transport: crate::model::transport::ModelTransport::from_parts(
                llm.base_url.clone(),
                llm.api_key.clone(),
            )?,
        })
    }
}

#[async_trait]
impl ModelClient for HttpModelClient {
    async fn complete(
        &self,
        config: &AgentConfig,
        trace: &mut Trace,
        instructions: &str,
        available_tools: &str,
        current_date: &str,
        _cancellation: &RunCancellation,
    ) -> Result<String> {
        crate::model::reasoning::generate_completion(
            &self.transport,
            config,
            trace,
            Some(instructions),
            available_tools,
            current_date,
        )
        .await
    }

    async fn stream(
        &self,
        config: &AgentConfig,
        trace: &mut Trace,
        instructions: &str,
        available_tools: &str,
        current_date: &str,
        cancellation: &RunCancellation,
    ) -> Result<TokenReceiver> {
        let mut deltas = crate::model::reasoning::generate_completion_stream(
            &self.transport,
            config,
            trace,
            Some(instructions),
            available_tools,
            current_date,
        )
        .await?;
        let (sender, receiver) = crate::reasoning::stream::token_channel(16);
        let cancellation = cancellation.clone();
        tokio::spawn(async move {
            loop {
                // `sender.closed()` resolves when the run stops
                // consuming (stop marker, deadline, or drop), so
                // the pump exits and drops the delta stream —
                // closing the upstream connection — instead of
                // waiting for the next delta.
                let next = tokio::select! {
                    biased;
                    _ = cancellation.cancelled() => None,
                    _ = sender.closed() => None,
                    delta = deltas.next_delta() => delta,
                };
                match next {
                    Some(item) => {
                        if sender.send(item).await.is_err() {
                            break;
                        }
                    }
                    None => break,
                }
            }
        });
        Ok(receiver)
    }
}

/// The report seam: Python's `ReportBuilder.generate` /
/// `generate_stream`, selected by [`ReportType`] (R68). The
/// selected mode runs exactly once per finished run.
#[async_trait]
pub trait ReportGenerator: Send + Sync {
    /// Generate the full report without streaming.
    async fn generate(
        &self,
        tool_history: &mut ToolHistory,
        trace: &mut Trace,
        report_type: ReportType,
        stream_event: Option<ToolStreamEvent<'_>>,
        on_token: Option<TokenCallback<'_>>,
        cancellation: &RunCancellation,
    ) -> Result<String>;

    /// Generate the report, forwarding streamed tokens to
    /// `on_token` (and report events to `stream_event`).
    async fn generate_stream(
        &self,
        tool_history: &mut ToolHistory,
        trace: &mut Trace,
        report_type: ReportType,
        stream_event: Option<ToolStreamEvent<'_>>,
        on_token: Option<TokenCallback<'_>>,
        cancellation: &RunCancellation,
    ) -> Result<String>;
}

/// Per-request run options (Python constructor arguments plus the
/// R73 deadline/cancellation handles).
#[derive(Clone, Default)]
pub struct RunRequest {
    /// Report mode; `Advanced` by default, as in Python.
    pub report_type: ReportType,
    /// Per-run config overrides (`override_config` in Python),
    /// applied through [`AgentConfig::with_overrides`].
    pub overrides: Option<Value>,
    /// Stream-event callback for tool/report events.
    pub stream_event: Option<StreamEventFn>,
    /// Whole-run deadline; `None` falls back to the service
    /// default (`SEARCH_PROCESS_TIMEOUT`).
    pub run_timeout: Option<Duration>,
    /// Inter-turn delay override; `None` is Python's one second.
    pub inter_turn_delay: Option<Duration>,
    /// Cancellation handle for this run. Clone it before handing
    /// the request over so a disconnect can cancel the run.
    pub cancellation: RunCancellation,
}

/// Per-run tool-registry factory: stamps out a fresh
/// [`ToolRegistry`] (with fresh tool instances) for every run.
/// This is the default path, so stateful built-in tools such as
/// `web_search` never share dedupe state across independent runs.
pub type RegistryFactory = Arc<dyn Fn() -> ToolRegistry + Send + Sync>;

/// Service-level templates a [`RunService`] stamps into each run.
#[derive(Clone, Default)]
pub struct RunOptions {
    /// Environment-backed base config the per-run overrides apply
    /// to. `None` reads the process environment (Python's
    /// `get_config()` at construction).
    pub base_config: Option<AgentConfig>,
    /// Per-run registry factory; preferred for stateful tools.
    /// When set it wins over `registry`. `None` (with no
    /// `registry`) registers fresh built-in tools per run.
    pub registry_factory: Option<RegistryFactory>,
    /// A fixed tool registry shared (cloned) into the run. This
    /// preserves stateless custom injection (fakes, read-only
    /// tools) but shares stateful tool instances across runs, so
    /// use `registry_factory` whenever a tool keeps per-run state.
    pub registry: Option<ToolRegistry>,
    /// Run clock; `None` is the system clock.
    pub clock: Option<Arc<dyn RunClock>>,
    /// Inter-turn sleeper; `None` is [`TokioTurnSleeper`].
    pub sleeper: Option<Arc<dyn TurnSleeper>>,
}

/// Build a run from its parts; the one constructor path shared by
/// [`ReasoningAgent::new`] and [`RunService::create_run`].
struct RunParts {
    config: AgentConfig,
    registry: ToolRegistry,
    clock: Arc<dyn RunClock>,
    sleeper: Arc<dyn TurnSleeper>,
}

fn resolve_parts(options: &RunOptions) -> Result<RunParts> {
    let base = match &options.base_config {
        Some(config) => config.clone(),
        None => AgentConfig::from_env()?,
    };
    let registry = match (&options.registry_factory, &options.registry) {
        (Some(factory), _) => factory(),
        (None, Some(registry)) => registry.clone(),
        (None, None) => ToolRegistry::with_default_tools(),
    };
    // Python resets every registered tool at construction.
    registry.reset_all();
    Ok(RunParts {
        config: base,
        registry,
        clock: options
            .clock
            .clone()
            .unwrap_or_else(|| Arc::new(SystemClock)),
        sleeper: options
            .sleeper
            .clone()
            .unwrap_or_else(|| Arc::new(TokioTurnSleeper)),
    })
}

/// One research run (`ReasoningAgent` in Python). All state that
/// Python keeps on the instance — question, trace, tool history,
/// config, instructions — is owned by the run; clients and the
/// registry factory are injected.
pub struct ReasoningAgent {
    /// The research question.
    pub question: String,
    /// Per-run configuration (overrides already applied).
    pub config: AgentConfig,
    /// Instructions rendered with tools and the run clock.
    pub instructions: String,
    /// Conversation trace for this run.
    pub trace: Trace,
    /// Run-local tool history (visited/searched dedupe).
    pub tool_history: ToolHistory,
    /// Selected report mode.
    pub report_type: ReportType,

    model: Arc<dyn ModelClient>,
    reporter: Arc<dyn ReportGenerator>,
    registry: ToolRegistry,
    stream_event: Option<StreamEventFn>,
    clock: Arc<dyn RunClock>,
    sleeper: Arc<dyn TurnSleeper>,
    inter_turn_delay: Duration,
    cancellation: RunCancellation,
    run_timeout: Option<Duration>,
    deadline: Option<tokio::time::Instant>,
}

impl ReasoningAgent {
    /// Construct one run, mirroring the Python constructor:
    /// build the trace/history, resolve the per-run config with
    /// `request.overrides` applied on top of `options`, reset the
    /// registry's tools, and render the instructions with the
    /// tool descriptions and current clock date.
    pub fn new(
        question: impl Into<String>,
        model: Arc<dyn ModelClient>,
        reporter: Arc<dyn ReportGenerator>,
        options: RunOptions,
        request: RunRequest,
    ) -> Result<ReasoningAgent> {
        let parts = resolve_parts(&options)?;
        let config = match &request.overrides {
            Some(overrides) => parts.config.with_overrides(overrides)?,
            None => parts.config,
        };
        let question = question.into();
        let instructions = config.render_instructions(
            &parts.registry.format_tool_descriptions(),
            &parts.clock.now_formatted(),
        );
        Ok(ReasoningAgent {
            question: question.clone(),
            config,
            instructions,
            trace: Trace::new(question, Vec::new()),
            tool_history: ToolHistory::new(),
            report_type: request.report_type,
            model,
            reporter,
            registry: parts.registry,
            stream_event: request.stream_event,
            clock: parts.clock,
            sleeper: parts.sleeper,
            inter_turn_delay: request.inter_turn_delay.unwrap_or(DEFAULT_INTER_TURN_DELAY),
            cancellation: request.cancellation,
            run_timeout: request.run_timeout,
            deadline: None,
        })
    }

    /// This run's cancellation handle (clone it for a disconnect
    /// handler, a deadline watcher, or a spawned task).
    pub fn cancellation(&self) -> RunCancellation {
        self.cancellation.clone()
    }

    /// The tool registry in use for this run.
    pub fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    fn check_active(&self) -> Result<()> {
        check_active(&self.cancellation, self.deadline, self.run_timeout)
    }

    /// Accumulate a token stream with this run's stop sequences,
    /// cancellation, and deadline (Python `process_stream`).
    pub async fn process_stream<S: TokenSource + ?Sized>(
        &self,
        source: &mut S,
        callback: Option<TokenCallback<'_>>,
    ) -> StreamProcessing {
        process_token_stream(
            source,
            &self.config.llm.stop_sequence,
            callback,
            &self.cancellation,
            self.deadline,
        )
        .await
    }

    /// Execute one action through the run registry, injecting the
    /// run question (Python `execute_action`). Returns the result
    /// text and suffix, or the Python error strings with no suffix.
    pub async fn execute_action(&mut self, action: &mut Action) -> (String, Option<String>) {
        let question = self.question.clone();
        let stream_event = self.stream_event.clone();
        dispatch::execute_action(
            &self.registry,
            action,
            &question,
            Some(&mut self.tool_history),
            &self.config,
            stream_event.as_deref(),
        )
        .await
    }

    /// Run the research loop until a terminal answer produces the
    /// report (Python `run`). `on_token` receives every streamed
    /// reasoning/report token once; `is_stream` selects streaming
    /// generation for both the model and the report.
    ///
    /// Returns the final Markdown report. Timeout and cancellation
    /// are typed errors: a deadline or disconnect ends the run,
    /// drops in-flight work, and never yields a report.
    pub async fn run(
        &mut self,
        on_token: Option<TokenCallback<'_>>,
        is_stream: bool,
    ) -> Result<String> {
        self.run_with_depth(ResearchDepth::One, on_token, is_stream)
            .await
    }

    /// Gather evidence according to the selected depth, then render one report.
    pub async fn run_with_depth(
        &mut self,
        depth: ResearchDepth,
        on_token: Option<TokenCallback<'_>>,
        is_stream: bool,
    ) -> Result<String> {
        let mut depth = DepthProgress::new(depth, &mut self.tool_history);
        self.deadline = self
            .run_timeout
            .map(|timeout| tokio::time::Instant::now() + timeout);
        self.check_active()?;

        loop {
            self.check_active()?;
            let available_tools = self.registry.format_tool_descriptions();
            let current_date = self.clock.now_formatted();
            let pass_instructions = depth
                .as_ref()
                .map(|depth| depth.instructions(&self.instructions));
            let instructions = pass_instructions.as_deref().unwrap_or(&self.instructions);

            let content = if is_stream {
                let model = self.model.clone();
                let cancellation = self.cancellation.clone();
                let deadline = self.deadline;
                let timeout = self.run_timeout;
                let mut receiver = race_with_cancel(
                    model.stream(
                        &self.config,
                        &mut self.trace,
                        instructions,
                        &available_tools,
                        &current_date,
                        &cancellation,
                    ),
                    &cancellation,
                    deadline,
                    timeout,
                )
                .await??;
                let StreamProcessing {
                    content,
                    termination,
                } = self.process_stream(&mut receiver, on_token).await;
                match termination {
                    StreamTermination::EndOfStream | StreamTermination::StopMarker(_) => content,
                    failed => return Err(failed.into_error().expect("failed termination")),
                }
            } else {
                let model = self.model.clone();
                let cancellation = self.cancellation.clone();
                let deadline = self.deadline;
                let timeout = self.run_timeout;
                let completed = race_with_cancel(
                    model.complete(
                        &self.config,
                        &mut self.trace,
                        instructions,
                        &available_tools,
                        &current_date,
                        &cancellation,
                    ),
                    &cancellation,
                    deadline,
                    timeout,
                )
                .await?;
                completed?
            };
            self.check_active()?;

            let tool_names_owned = self.registry.list_tools();
            let tool_names: Vec<&str> = tool_names_owned.iter().map(String::as_str).collect();
            // Rust `from_string` never fails (invalid text stays
            // raw), covering Python's ValueError/KeyError fallback.
            let mut model_output = ModelOutput::from_string(&content, Some(&tool_names));

            if let Some(mut action) = model_output.action.take() {
                let cancellation = self.cancellation.clone();
                let deadline = self.deadline;
                let timeout = self.run_timeout;
                let (action_result, suffix) = race_with_cancel(
                    self.execute_action(&mut action),
                    &cancellation,
                    deadline,
                    timeout,
                )
                .await?;
                self.check_active()?;
                model_output.action = Some(action);
                self.trace
                    .turns
                    .push(Turn::new(model_output, action_result, suffix));
            } else {
                if let Some(depth) = &mut depth {
                    if !depth.finish_pass(&mut self.tool_history)? {
                        self.trace.turns.push(Turn::new(model_output, "", None));
                        continue;
                    }
                }
                model_output.is_last = true;
                self.trace.turns.push(Turn::new(model_output, "", None));
                self.check_active()?;

                let reporter = self.reporter.clone();
                let cancellation = self.cancellation.clone();
                let deadline = self.deadline;
                let timeout = self.run_timeout;
                let stream_event = self.stream_event.clone();
                let stream_event = stream_event.as_deref();
                let generated = race_with_cancel(
                    async {
                        if is_stream {
                            reporter
                                .generate_stream(
                                    &mut self.tool_history,
                                    &mut self.trace,
                                    self.report_type,
                                    stream_event,
                                    on_token,
                                    &cancellation,
                                )
                                .await
                        } else {
                            reporter
                                .generate(
                                    &mut self.tool_history,
                                    &mut self.trace,
                                    self.report_type,
                                    stream_event,
                                    on_token,
                                    &cancellation,
                                )
                                .await
                        }
                    },
                    &cancellation,
                    deadline,
                    timeout,
                )
                .await?;
                let final_report = generated?;
                // Cancelled (or past deadline) while the reporter
                // ran: discard the report, append nothing, fail.
                self.check_active()?;

                let report_output = ModelOutput {
                    action: None,
                    raw: final_report.clone(),
                    is_last: true,
                };
                self.trace.turns.push(Turn::new(report_output, "", None));
                return Ok(final_report);
            }

            let sleeper = self.sleeper.clone();
            let delay = self.inter_turn_delay;
            let cancellation = self.cancellation.clone();
            race_with_cancel(
                sleeper.sleep(delay),
                &cancellation,
                self.deadline,
                self.run_timeout,
            )
            .await?;
        }
    }
}

/// Fail when the run was cancelled or its deadline has passed.
fn check_active(
    cancellation: &RunCancellation,
    deadline: Option<tokio::time::Instant>,
    run_timeout: Option<Duration>,
) -> Result<()> {
    if cancellation.is_cancelled() {
        return Err(ServiceError::cancelled());
    }
    if let Some(deadline) = deadline {
        if tokio::time::Instant::now() >= deadline {
            return Err(timeout_error(run_timeout));
        }
    }
    Ok(())
}

fn timeout_error(run_timeout: Option<Duration>) -> ServiceError {
    ServiceError::timeout_with_message(
        RUN_OPERATION,
        format!(
            "{RUN_OPERATION} timed out after {}s",
            run_timeout.map(|d| d.as_secs()).unwrap_or(0)
        ),
    )
}

/// Race `future` against cancellation and the run deadline. The
/// losing future is dropped, which cancels the underlying model
/// request, tool execution, report generation, or subprocess.
async fn race_with_cancel<T>(
    future: impl Future<Output = T>,
    cancellation: &RunCancellation,
    deadline: Option<tokio::time::Instant>,
    run_timeout: Option<Duration>,
) -> Result<T> {
    check_active(cancellation, deadline, run_timeout)?;
    match deadline {
        Some(deadline) => {
            tokio::select! {
                biased;
                _ = cancellation.cancelled() => Err(ServiceError::cancelled()),
                _ = tokio::time::sleep_until(deadline) => Err(timeout_error(run_timeout)),
                value = future => Ok(value),
            }
        }
        None => {
            tokio::select! {
                biased;
                _ = cancellation.cancelled() => Err(ServiceError::cancelled()),
                value = future => Ok(value),
            }
        }
    }
}

/// Injectable run service shared by the CLI, HTTP, and MCP
/// surfaces: owns the model client, report generator, base
/// config, runtime settings (deadline source), tool registry
/// factory, clock, and sleeper, and stamps out one isolated
/// [`ReasoningAgent`] per request via [`RunService::create_run`].
#[derive(Clone)]
pub struct RunService {
    model: Arc<dyn ModelClient>,
    reporter: Arc<dyn ReportGenerator>,
    base_config: AgentConfig,
    runtime: RuntimeConfig,
    registry_factory: RegistryFactory,
    clock: Arc<dyn RunClock>,
    sleeper: Arc<dyn TurnSleeper>,
    inter_turn_delay: Duration,
}

impl RunService {
    /// A service over environment-backed config and runtime
    /// settings, the built-in tools, the system clock, and
    /// Python's one-second inter-turn delay. The default run
    /// deadline is `SEARCH_PROCESS_TIMEOUT` (300s in Python).
    pub fn new(
        model: Arc<dyn ModelClient>,
        reporter: Arc<dyn ReportGenerator>,
    ) -> Result<RunService> {
        Ok(RunService {
            model,
            reporter,
            base_config: AgentConfig::from_env()?,
            runtime: RuntimeConfig::from_env()?,
            registry_factory: Arc::new(ToolRegistry::with_default_tools),
            clock: Arc::new(SystemClock),
            sleeper: Arc::new(TokioTurnSleeper),
            inter_turn_delay: DEFAULT_INTER_TURN_DELAY,
        })
    }

    /// A service whose model client talks HTTP through
    /// `transport` (per-turn knobs still come from each run's
    /// config). Convenience for the CLI/HTTP/MCP binaries.
    pub fn with_http_transport(
        transport: crate::model::transport::ModelTransport,
        reporter: Arc<dyn ReportGenerator>,
    ) -> Result<RunService> {
        RunService::new(Arc::new(HttpModelClient::new(transport)), reporter)
    }

    /// Replace the base config per-run overrides apply to.
    pub fn with_base_config(mut self, config: AgentConfig) -> RunService {
        self.base_config = config;
        self
    }

    /// Replace the runtime settings (deadline source).
    pub fn with_runtime_config(mut self, runtime: RuntimeConfig) -> RunService {
        self.runtime = runtime;
        self
    }

    /// Inject one fixed tool registry shared by every run.
    /// Preserves stateless custom injection (fakes, read-only
    /// tools); stateful tools would be shared across runs (and
    /// reset at each run's construction), so prefer
    /// [`RunService::with_registry_factory`] for those.
    pub fn with_registry(mut self, registry: ToolRegistry) -> RunService {
        self.registry_factory = Arc::new(move || registry.clone());
        self
    }

    /// Inject a per-run registry factory: each run gets a fresh
    /// registry with fresh tool instances, so interleaved runs
    /// cannot observe or reset each other's tool state. The
    /// default factory registers fresh built-in tools per run.
    pub fn with_registry_factory(mut self, factory: RegistryFactory) -> RunService {
        self.registry_factory = factory;
        self
    }

    /// Replace the run clock.
    pub fn with_clock(mut self, clock: Arc<dyn RunClock>) -> RunService {
        self.clock = clock;
        self
    }

    /// Replace the inter-turn sleeper.
    pub fn with_sleeper(mut self, sleeper: Arc<dyn TurnSleeper>) -> RunService {
        self.sleeper = sleeper;
        self
    }

    /// Replace the default inter-turn delay.
    pub fn with_inter_turn_delay(mut self, delay: Duration) -> RunService {
        self.inter_turn_delay = delay;
        self
    }

    /// The runtime settings in use (deadline source).
    pub fn runtime(&self) -> &RuntimeConfig {
        &self.runtime
    }

    fn service_timeout(&self, request: &RunRequest) -> Option<Duration> {
        request.run_timeout.or_else(|| {
            if self.runtime.search_process_timeout > 0 {
                Some(Duration::from_secs(
                    self.runtime.search_process_timeout as u64,
                ))
            } else {
                None
            }
        })
    }

    /// Construct one isolated run for `question`. The service's
    /// templates are cloned in; the run's config, trace, history,
    /// and instructions are its own, and its tools are reset.
    pub fn create_run(
        &self,
        question: impl Into<String>,
        request: RunRequest,
    ) -> Result<ReasoningAgent> {
        let mut request = request;
        request.run_timeout = self.service_timeout(&request);
        if request.inter_turn_delay.is_none() {
            request.inter_turn_delay = Some(self.inter_turn_delay);
        }
        ReasoningAgent::new(
            question,
            self.model.clone(),
            self.reporter.clone(),
            RunOptions {
                base_config: Some(self.base_config.clone()),
                registry_factory: Some(self.registry_factory.clone()),
                registry: None,
                clock: Some(self.clock.clone()),
                sleeper: Some(self.sleeper.clone()),
            },
            request,
        )
    }

    /// Construct and run one research request to its Markdown
    /// report. Convenience for surfaces that do not need the
    /// [`ReasoningAgent`] handle first.
    pub async fn execute(
        &self,
        question: impl Into<String>,
        request: RunRequest,
        on_token: Option<TokenCallback<'_>>,
        is_stream: bool,
    ) -> Result<String> {
        self.create_run(question, request)?
            .run(on_token, is_stream)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning::literals::LiteralValue;
    use crate::reasoning::prompts;
    use crate::tools::registry::{Tool, ToolArguments, ToolMetadata};
    use async_trait::async_trait;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;

    const FIXED_DATE: &str = "Mon, 01 Jan 2024 00:00:00 GMT";

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[derive(Default)]
    struct ScriptedModel {
        complete_responses: Mutex<VecDeque<String>>,
        stream_tokens: Mutex<VecDeque<Vec<String>>>,
        complete_calls: AtomicUsize,
        stream_calls: AtomicUsize,
        requests: Mutex<Vec<(bool, String)>>,
    }

    impl ScriptedModel {
        fn new(complete: &[&str], streams: &[&[&str]]) -> Arc<ScriptedModel> {
            Arc::new(ScriptedModel {
                complete_responses: Mutex::new(complete.iter().map(|s| s.to_string()).collect()),
                stream_tokens: Mutex::new(
                    streams
                        .iter()
                        .map(|tokens| tokens.iter().map(|s| s.to_string()).collect())
                        .collect(),
                ),
                ..Default::default()
            })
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
            let has_turns = !trace.turns.is_empty();
            let rendered = trace.to_string(Some(instructions));
            self.requests.lock().unwrap().push((has_turns, rendered));
            Ok(self
                .complete_responses
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| "terminal answer".to_string()))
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
            let has_turns = !trace.turns.is_empty();
            let rendered = trace.to_string(Some(instructions));
            self.requests.lock().unwrap().push((has_turns, rendered));
            let tokens = self
                .stream_tokens
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_default();
            let (sender, receiver) = crate::reasoning::stream::token_channel(64);
            for token in tokens {
                let _ = sender.try_send(Ok(token));
            }
            Ok(receiver)
        }
    }

    struct StuckModel {
        started: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
    }

    #[async_trait]
    impl ModelClient for StuckModel {
        async fn complete(
            &self,
            _config: &AgentConfig,
            _trace: &mut Trace,
            _instructions: &str,
            _available_tools: &str,
            _current_date: &str,
            _cancellation: &RunCancellation,
        ) -> Result<String> {
            self.started.store(true, Ordering::SeqCst);
            let _guard = DropFlag(self.dropped.clone());
            std::future::pending::<()>().await;
            unreachable!()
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
            self.started.store(true, Ordering::SeqCst);
            let _guard = DropFlag(self.dropped.clone());
            std::future::pending::<()>().await;
            unreachable!()
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum ToolMode {
        Return,
        Block,
        #[cfg(unix)]
        SpawnChild,
    }

    struct RecordingTool {
        metadata: ToolMetadata,
        log: Arc<Mutex<Vec<String>>>,
        result: std::result::Result<String, String>,
        mode: ToolMode,
        started: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
        resets: Arc<AtomicUsize>,
        #[cfg(unix)]
        child_pid: Arc<Mutex<Option<u32>>>,
    }

    #[async_trait]
    impl Tool for RecordingTool {
        fn metadata(&self) -> &ToolMetadata {
            &self.metadata
        }

        fn reset(&self) {
            self.resets.fetch_add(1, Ordering::SeqCst);
        }

        async fn execute(
            &self,
            tool_history: Option<&mut ToolHistory>,
            arguments: &ToolArguments,
            _config: &AgentConfig,
        ) -> std::result::Result<String, ServiceError> {
            self.started.store(true, Ordering::SeqCst);
            self.log
                .lock()
                .unwrap()
                .push(format!("execute {}", arguments.to_json_value()));
            if let Some(history) = tool_history.filter(|history| history.search_pass.is_some()) {
                if let Some(LiteralValue::List(queries)) = arguments.get("queries") {
                    for query in queries {
                        if let LiteralValue::String(query) = query {
                            let pass = history.search_pass.as_mut().unwrap();
                            if query == "failed" {
                                pass.failed += 1;
                            } else {
                                pass.succeeded += 1;
                                history.add_searched_queries([query.clone()]);
                            }
                        }
                    }
                }
            }
            match self.mode {
                ToolMode::Return => match &self.result {
                    Ok(text) => Ok(text.clone()),
                    Err(message) => Err(ServiceError::input(message.clone())),
                },
                ToolMode::Block => {
                    let _guard = DropFlag(self.dropped.clone());
                    std::future::pending::<()>().await;
                    unreachable!()
                }
                #[cfg(unix)]
                ToolMode::SpawnChild => {
                    let _guard = DropFlag(self.dropped.clone());
                    let mut child = tokio::process::Command::new("sleep")
                        .arg("60")
                        .kill_on_drop(true)
                        .spawn()
                        .expect("spawn sleep child");
                    *self.child_pid.lock().unwrap() = child.id();
                    let _ = child.wait().await;
                    Ok("child finished".to_string())
                }
            }
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum ReporterMode {
        Normal,
        LateAfterCancel,
    }

    struct FakeReporter {
        calls: Arc<Mutex<Vec<String>>>,
        mode: ReporterMode,
        report: String,
        trace_turns_at_call: Arc<Mutex<Vec<usize>>>,
    }

    #[async_trait]
    impl ReportGenerator for FakeReporter {
        async fn generate(
            &self,
            _tool_history: &mut ToolHistory,
            trace: &mut Trace,
            report_type: ReportType,
            _stream_event: Option<ToolStreamEvent<'_>>,
            _on_token: Option<TokenCallback<'_>>,
            cancellation: &RunCancellation,
        ) -> Result<String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("generate:{}", report_type.as_str()));
            self.trace_turns_at_call
                .lock()
                .unwrap()
                .push(trace.turns.len());
            if self.mode == ReporterMode::LateAfterCancel {
                cancellation.cancelled().await;
                return Ok("# late report".to_string());
            }
            Ok(self.report.clone())
        }

        async fn generate_stream(
            &self,
            _tool_history: &mut ToolHistory,
            trace: &mut Trace,
            report_type: ReportType,
            _stream_event: Option<ToolStreamEvent<'_>>,
            on_token: Option<TokenCallback<'_>>,
            cancellation: &RunCancellation,
        ) -> Result<String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("generate_stream:{}", report_type.as_str()));
            self.trace_turns_at_call
                .lock()
                .unwrap()
                .push(trace.turns.len());
            if self.mode == ReporterMode::LateAfterCancel {
                cancellation.cancelled().await;
                return Ok("# late report".to_string());
            }
            if let Some(forward) = on_token {
                forward("# Fin");
                forward("al");
            }
            Ok(self.report.clone())
        }
    }

    struct RecordingSleeper {
        delays: Arc<Mutex<Vec<Duration>>>,
    }

    #[async_trait]
    impl TurnSleeper for RecordingSleeper {
        async fn sleep(&self, duration: Duration) {
            self.delays.lock().unwrap().push(duration);
        }
    }

    struct Fixture {
        service: RunService,
        tool_log: Arc<Mutex<Vec<String>>>,
        resets: Arc<AtomicUsize>,
        tool_started: Arc<AtomicBool>,
        tool_dropped: Arc<AtomicBool>,
        reporter_calls: Arc<Mutex<Vec<String>>>,
        reporter_trace_turns: Arc<Mutex<Vec<usize>>>,
        sleeper_delays: Arc<Mutex<Vec<Duration>>>,
        #[cfg(unix)]
        child_pid: Arc<Mutex<Option<u32>>>,
    }

    fn make_fixture(
        model: Arc<dyn ModelClient>,
        tool_mode: ToolMode,
        reporter_mode: ReporterMode,
        inter_turn_delay: Duration,
    ) -> Fixture {
        let tool_log = Arc::new(Mutex::new(Vec::new()));
        let resets = Arc::new(AtomicUsize::new(0));
        let tool_started = Arc::new(AtomicBool::new(false));
        let tool_dropped = Arc::new(AtomicBool::new(false));
        #[cfg(unix)]
        let child_pid = Arc::new(Mutex::new(None));
        let metadata = ToolMetadata::new("web_search")
            .with_description("stub search")
            .with_return_type("string")
            .with_suffix("SFX");
        let mut registry = ToolRegistry::new();
        registry
            .register(Arc::new(RecordingTool {
                metadata,
                log: tool_log.clone(),
                result: Ok("tool result text".to_string()),
                mode: tool_mode,
                started: tool_started.clone(),
                dropped: tool_dropped.clone(),
                resets: resets.clone(),
                #[cfg(unix)]
                child_pid: child_pid.clone(),
            }))
            .unwrap();
        let reporter_calls = Arc::new(Mutex::new(Vec::new()));
        let reporter_trace_turns = Arc::new(Mutex::new(Vec::new()));
        let reporter = Arc::new(FakeReporter {
            calls: reporter_calls.clone(),
            mode: reporter_mode,
            report: "# Final report".to_string(),
            trace_turns_at_call: reporter_trace_turns.clone(),
        });
        let sleeper_delays = Arc::new(Mutex::new(Vec::new()));
        let sleeper = Arc::new(RecordingSleeper {
            delays: sleeper_delays.clone(),
        });
        let service = RunService::new(model, reporter)
            .unwrap()
            .with_base_config(AgentConfig::default())
            .with_registry(registry)
            .with_clock(Arc::new(FixedClock::new(FIXED_DATE)))
            .with_sleeper(sleeper)
            .with_inter_turn_delay(inter_turn_delay);
        Fixture {
            service,
            tool_log,
            resets,
            tool_started,
            tool_dropped,
            reporter_calls,
            reporter_trace_turns,
            sleeper_delays,
            #[cfg(unix)]
            child_pid,
        }
    }

    fn fast_request() -> RunRequest {
        RunRequest {
            run_timeout: Some(Duration::from_secs(30)),
            ..RunRequest::default()
        }
    }

    #[test]
    fn agent_datetime_format_matches_python_strftime() {
        assert_eq!(format_agent_datetime(0), "Thu, 01 Jan 1970 00:00:00 GMT");
        assert_eq!(
            format_agent_datetime(1_704_067_200),
            "Mon, 01 Jan 2024 00:00:00 GMT"
        );
        assert_eq!(
            format_agent_datetime(1_704_067_200 + 3661),
            "Mon, 01 Jan 2024 01:01:01 GMT"
        );
    }

    #[test]
    fn report_type_parsing_matches_python_values() {
        assert_eq!(ReportType::from_string("basic").unwrap(), ReportType::Basic);
        assert_eq!(
            ReportType::from_string("ADVANCED").unwrap(),
            ReportType::Advanced
        );
        assert_eq!(ReportType::default(), ReportType::Advanced);
        let error = ReportType::from_string("fancy").unwrap_err();
        assert_eq!(error.kind(), "input");
        assert!(error
            .public_message()
            .contains("Invalid report type: fancy"));
    }

    #[test]
    fn two_runs_have_no_cross_run_state() {
        let model = ScriptedModel::new(&[], &[]);
        let fixture = make_fixture(
            model,
            ToolMode::Return,
            ReporterMode::Normal,
            Duration::ZERO,
        );
        let mut first_request = fast_request();
        first_request.overrides = Some(json!({
            "llm": {"model": "custom-model"},
            "unknown_key": 123,
        }));
        let mut first = fixture
            .service
            .create_run("first question", first_request)
            .unwrap();
        first
            .tool_history
            .add_visited_urls(["https://first.example"]);
        first
            .trace
            .turns
            .push(Turn::new(ModelOutput::new("t"), "", None));

        let second = fixture
            .service
            .create_run("second question", fast_request())
            .unwrap();

        assert_eq!(first.config.llm.model, "custom-model");
        assert_eq!(second.config.llm.model, "r1");
        assert_eq!(first.question, "first question");
        assert_eq!(second.question, "second question");
        assert_eq!(first.tool_history.get_visited_urls().len(), 1);
        assert!(second.tool_history.get_visited_urls().is_empty());
        assert!(second.tool_history.get_searched_queries().is_empty());
        assert_eq!(first.trace.turns.len(), 1);
        assert!(second.trace.turns.is_empty());
        assert_eq!(second.trace.query, "second question");
        // Construction reset the registered tool for each run.
        assert_eq!(fixture.resets.load(Ordering::SeqCst), 2);
    }

    /// A stateful tool whose seen-set lives in the instance, so
    /// sharing one instance across runs leaks dedupe state.
    struct StatefulSeenTool {
        metadata: ToolMetadata,
        seen: Mutex<std::collections::HashSet<String>>,
    }

    #[async_trait]
    impl Tool for StatefulSeenTool {
        fn metadata(&self) -> &ToolMetadata {
            &self.metadata
        }

        fn reset(&self) {
            self.seen.lock().unwrap().clear();
        }

        async fn execute(
            &self,
            _tool_history: Option<&mut ToolHistory>,
            arguments: &ToolArguments,
            _config: &AgentConfig,
        ) -> std::result::Result<String, ServiceError> {
            let queries = arguments.get_string_list("queries");
            let query = queries.into_iter().next().unwrap_or_default();
            let mut seen = self.seen.lock().unwrap();
            if seen.contains(&query) {
                Ok("duplicate".to_string())
            } else {
                seen.insert(query.clone());
                Ok(format!("fresh:{query}"))
            }
        }
    }

    fn search_action(query: &str) -> Action {
        Action::new(
            "web_search",
            vec![(
                "queries".to_string(),
                LiteralValue::List(vec![LiteralValue::String(query.to_string())]),
            )],
        )
    }

    #[tokio::test]
    async fn interleaved_runs_have_independent_stateful_tools() {
        let model = ScriptedModel::new(&[], &[]);
        let reporter_calls = Arc::new(Mutex::new(Vec::new()));
        let reporter = Arc::new(FakeReporter {
            calls: reporter_calls,
            mode: ReporterMode::Normal,
            report: "# Final report".to_string(),
            trace_turns_at_call: Arc::new(Mutex::new(Vec::new())),
        });
        let instances = Arc::new(AtomicUsize::new(0));
        let counter = instances.clone();
        let factory: RegistryFactory = Arc::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
            let mut registry = ToolRegistry::new();
            registry
                .register(Arc::new(StatefulSeenTool {
                    metadata: ToolMetadata::new("web_search")
                        .with_description("stateful stub")
                        .with_return_type("string")
                        .with_suffix("SFX"),
                    seen: Mutex::new(std::collections::HashSet::new()),
                }))
                .unwrap();
            registry
        });
        let service = RunService::new(model, reporter)
            .unwrap()
            .with_base_config(AgentConfig::default())
            .with_registry_factory(factory)
            .with_inter_turn_delay(Duration::ZERO);

        // Both runs are constructed before either executes, so a
        // shared instance (reset at run2 construction) would lose
        // run1's seen state.
        let mut run1 = service.create_run("first", fast_request()).unwrap();
        let mut run2 = service.create_run("second", fast_request()).unwrap();
        assert_eq!(instances.load(Ordering::SeqCst), 2);
        let tool1 = run1.registry().get_tool("web_search").unwrap();
        let tool2 = run2.registry().get_tool("web_search").unwrap();
        assert!(!Arc::ptr_eq(&tool1, &tool2));

        let mut a1 = search_action("alpha");
        assert_eq!(run1.execute_action(&mut a1).await.0, "fresh:alpha");
        let mut a2 = search_action("alpha");
        assert_eq!(run2.execute_action(&mut a2).await.0, "fresh:alpha");
        let mut a3 = search_action("alpha");
        assert_eq!(run1.execute_action(&mut a3).await.0, "duplicate");
        let mut a4 = search_action("beta");
        assert_eq!(run2.execute_action(&mut a4).await.0, "fresh:beta");
    }

    #[test]
    fn instructions_rendered_with_clock_and_tools_at_construction() {
        let model = ScriptedModel::new(&[], &[]);
        let fixture = make_fixture(
            model,
            ToolMode::Return,
            ReporterMode::Normal,
            Duration::ZERO,
        );
        let agent = fixture.service.create_run("q", fast_request()).unwrap();
        let expected_tools = agent.registry().format_tool_descriptions();
        assert_eq!(
            agent.instructions,
            prompts::render_instructions(&expected_tools, FIXED_DATE)
        );
        assert!(agent.instructions.contains(FIXED_DATE));
        assert!(agent.instructions.contains("web_search"));
    }

    fn depth_fixture(sources: &[&str]) -> (Arc<ScriptedModel>, Fixture) {
        let turns: Vec<_> =
            sources
                .iter()
                .flat_map(|source| {
                    [
            format!("\x60\x60\x60py\nweb_search(queries=[{source:?}])\n\x60\x60\x60<end_code>"),
            "pass summary".into(),
        ]
                })
                .collect();
        let responses: Vec<_> = turns.iter().map(String::as_str).collect();
        let model = ScriptedModel::new(&responses, &[]);
        let fixture = make_fixture(
            model.clone(),
            ToolMode::Return,
            ReporterMode::Normal,
            Duration::ZERO,
        );
        (model, fixture)
    }

    #[tokio::test]
    async fn depth_one_matches_legacy() {
        for report_type in [ReportType::Basic, ReportType::Advanced] {
            let (legacy_model, legacy_fixture) = depth_fixture(&["https://a.example"]);
            let (explicit_model, explicit_fixture) = depth_fixture(&["https://a.example"]);
            let request = RunRequest {
                report_type,
                ..fast_request()
            };
            let mut legacy = legacy_fixture
                .service
                .create_run("q", request.clone())
                .unwrap();
            let mut explicit = explicit_fixture.service.create_run("q", request).unwrap();
            assert_eq!(
                legacy.run(None, false).await.unwrap(),
                explicit
                    .run_with_depth("1".parse().unwrap(), None, false)
                    .await
                    .unwrap()
            );
            assert_eq!(legacy.trace, explicit.trace);
            assert_eq!(
                *legacy_model.requests.lock().unwrap(),
                *explicit_model.requests.lock().unwrap()
            );
        }
    }

    #[tokio::test]
    async fn depth_numbered_bounds_passes() {
        for limit in [2, 3, 4, 5] {
            let sources = [
                "https://a.example",
                "https://b.example",
                "https://c.example",
                "https://d.example",
                "https://e.example",
            ];
            let (model, fixture) = depth_fixture(&sources);
            let mut agent = fixture.service.create_run("q", fast_request()).unwrap();
            let depth = limit.to_string().parse().unwrap();
            assert_eq!(
                agent.run_with_depth(depth, None, false).await.unwrap(),
                "# Final report"
            );
            assert_eq!(model.complete_calls.load(Ordering::SeqCst), limit * 2);
            assert_eq!(fixture.reporter_calls.lock().unwrap().len(), 1);
            assert_eq!(agent.tool_history.get_searched_queries().len(), limit);
        }
    }

    #[tokio::test]
    async fn depth_exhaustive_requires_successful_no_growth() {
        let (model, fixture) = depth_fixture(&[
            "https://a.example/post",
            "https://b.example/post",
            "https://A.example:443/post/#duplicate",
            "https://must-not-run.example",
        ]);
        let mut agent = fixture.service.create_run("q", fast_request()).unwrap();
        assert_eq!(
            agent
                .run_with_depth(ResearchDepth::Exhaustive, None, false)
                .await
                .unwrap(),
            "# Final report"
        );
        assert_eq!(model.complete_calls.load(Ordering::SeqCst), 6);
        assert_eq!(fixture.reporter_calls.lock().unwrap().len(), 1);
        assert!(!agent
            .tool_history
            .was_searched("https://must-not-run.example"));
    }

    #[tokio::test]
    async fn depth_does_not_treat_failure_as_convergence() {
        for (sources, expected) in [
            (
                &["https://a.example", "failed"][..],
                "search provider failure",
            ),
            (&["https://a.example"][..], "ended without a fresh search"),
        ] {
            let (_, fixture) = depth_fixture(sources);
            let mut agent = fixture.service.create_run("q", fast_request()).unwrap();
            let error = agent
                .run_with_depth(ResearchDepth::Exhaustive, None, false)
                .await
                .unwrap_err();
            assert!(error.public_message().contains(expected));
            assert!(fixture.reporter_calls.lock().unwrap().is_empty());
        }

        let (_, fixture) = depth_fixture(&["https://a.example"]);
        let request = fast_request();
        request.cancellation.cancel();
        let mut agent = fixture.service.create_run("q", request).unwrap();
        let error = agent
            .run_with_depth(ResearchDepth::Exhaustive, None, false)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "cancelled");
        assert!(fixture.reporter_calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn canned_action_updates_trace_and_triggers_second_call() {
        let action_text =
            "Let me search.\n```py\nweb_search(queries=[\"example query\"])\n```<end_code>";
        let model = ScriptedModel::new(&[action_text, "final answer text"], &[]);
        let fixture = make_fixture(
            model.clone(),
            ToolMode::Return,
            ReporterMode::Normal,
            Duration::from_secs(1),
        );
        let mut agent = fixture
            .service
            .create_run("What is an example?", fast_request())
            .unwrap();
        let result = agent.run(None, false).await.unwrap();

        assert_eq!(result, "# Final report");
        assert_eq!(model.complete_calls.load(Ordering::SeqCst), 2);
        let log = fixture.tool_log.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(
            log[0].contains("\"question\":\"What is an example?\""),
            "tool log: {}",
            log[0]
        );
        assert!(
            log[0].contains("\"queries\":[\"example query\"]"),
            "{}",
            log[0]
        );
        drop(log);

        assert_eq!(agent.trace.turns.len(), 3);
        let action_turn = &agent.trace.turns[0];
        let action = action_turn.output.action.as_ref().expect("action turn");
        assert_eq!(action.name, "web_search");
        assert_eq!(
            action.get("question"),
            Some(&LiteralValue::String("What is an example?".to_string()))
        );
        assert_eq!(action_turn.action_result, "tool result text");
        assert_eq!(action_turn.suffix.as_deref(), Some("SFX"));
        assert!(!action_turn.output.is_last);

        let terminal = &agent.trace.turns[1];
        assert!(terminal.output.is_last);
        assert_eq!(terminal.output.raw, "final answer text");
        assert_eq!(terminal.action_result, "");

        let final_turn = &agent.trace.turns[2];
        assert!(final_turn.output.is_last);
        assert_eq!(final_turn.output.raw, "# Final report");

        // Inter-turn delay was requested through the mock sleeper
        // (recorded, never actually waited out).
        assert_eq!(
            *fixture.sleeper_delays.lock().unwrap(),
            vec![Duration::from_secs(1)]
        );
        let requests = model.requests.lock().unwrap();
        assert!(!requests[0].0);
        assert!(requests[1].0);
        assert!(requests[1]
            .1
            .contains("<tool_response>tool result text</tool_response>"));
    }

    #[tokio::test]
    async fn streaming_split_marker_action_then_terminal_report() {
        let model = ScriptedModel::new(
            &[],
            &[
                &[
                    "think ```py\nweb_search(queries=[\"q\"])\n```<end_",
                    "code>tail",
                    "never forwarded",
                ],
                &["Ans", "wer."],
            ],
        );
        let fixture = make_fixture(
            model.clone(),
            ToolMode::Return,
            ReporterMode::Normal,
            Duration::ZERO,
        );
        let mut agent = fixture
            .service
            .create_run("streamed question", fast_request())
            .unwrap();
        let forwarded = Arc::new(Mutex::new(Vec::new()));
        let sink = forwarded.clone();
        let forward = move |token: &str| sink.lock().unwrap().push(token.to_string());
        let callback: TokenCallback<'_> = &forward;
        let result = agent.run(Some(callback), true).await.unwrap();

        assert_eq!(result, "# Final report");
        assert_eq!(model.stream_calls.load(Ordering::SeqCst), 2);
        // Split marker completed on the second token: it was
        // forwarded once, the third token never was. Then the
        // terminal reasoning tokens, then the report tokens.
        assert_eq!(
            *forwarded.lock().unwrap(),
            vec![
                "think ```py\nweb_search(queries=[\"q\"])\n```<end_".to_string(),
                "code>tail".to_string(),
                "Ans".to_string(),
                "wer.".to_string(),
                "# Fin".to_string(),
                "al".to_string(),
            ]
        );
        assert_eq!(
            *fixture.reporter_calls.lock().unwrap(),
            vec!["generate_stream:advanced".to_string()]
        );
        assert_eq!(agent.trace.turns.len(), 3);
        assert!(agent.trace.turns[0].output.action.is_some());
        assert_eq!(agent.trace.turns[0].action_result, "tool result text");
        assert!(agent.trace.turns[1].output.is_last);
        assert_eq!(agent.trace.turns[2].output.raw, "# Final report");
    }

    #[tokio::test]
    async fn terminal_answer_triggers_exactly_one_selected_report() {
        let model = ScriptedModel::new(&["plain terminal answer"], &[]);
        let fixture = make_fixture(
            model,
            ToolMode::Return,
            ReporterMode::Normal,
            Duration::ZERO,
        );
        let mut request = fast_request();
        request.report_type = ReportType::Basic;
        let mut agent = fixture
            .service
            .create_run("report question", request)
            .unwrap();
        let result = agent.run(None, false).await.unwrap();

        assert_eq!(result, "# Final report");
        assert_eq!(
            *fixture.reporter_calls.lock().unwrap(),
            vec!["generate:basic".to_string()]
        );
        // The reporter saw the trace with the terminal turn
        // already appended, then the agent appended the final turn.
        assert_eq!(*fixture.reporter_trace_turns.lock().unwrap(), vec![1]);
        assert_eq!(agent.trace.turns.len(), 2);
        assert!(agent.trace.turns[0].output.is_last);
        assert_eq!(agent.trace.turns[0].output.raw, "plain terminal answer");
        assert!(agent.trace.turns[1].output.is_last);
        assert_eq!(agent.trace.turns[1].output.raw, "# Final report");
    }

    #[tokio::test]
    async fn already_cancelled_run_never_calls_the_model() {
        let model = ScriptedModel::new(&["never used"], &[]);
        let fixture = make_fixture(
            model.clone(),
            ToolMode::Return,
            ReporterMode::Normal,
            Duration::ZERO,
        );
        let cancellation = RunCancellation::new();
        cancellation.cancel();
        let mut request = fast_request();
        request.cancellation = cancellation;
        let mut agent = fixture
            .service
            .create_run("cancelled question", request)
            .unwrap();
        let error = agent.run(None, false).await.unwrap_err();
        assert_eq!(error.kind(), "cancelled");
        assert_eq!(model.complete_calls.load(Ordering::SeqCst), 0);
        assert!(agent.trace.turns.is_empty());
    }

    #[tokio::test]
    async fn deadline_ends_stuck_model_work() {
        let started = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicBool::new(false));
        let model = Arc::new(StuckModel {
            started: started.clone(),
            dropped: dropped.clone(),
        });
        let fixture = make_fixture(
            model,
            ToolMode::Return,
            ReporterMode::Normal,
            Duration::ZERO,
        );
        let mut request = fast_request();
        request.run_timeout = Some(Duration::from_millis(50));
        let mut agent = fixture
            .service
            .create_run("stuck question", request)
            .unwrap();
        let began = std::time::Instant::now();
        let error = tokio::time::timeout(Duration::from_secs(5), agent.run(None, false))
            .await
            .expect("deadline must end the stuck run")
            .unwrap_err();
        assert_eq!(error.kind(), "timeout");
        assert!(began.elapsed() < Duration::from_secs(2));
        assert!(started.load(Ordering::SeqCst));
        assert!(
            dropped.load(Ordering::SeqCst),
            "stuck model future must be dropped at the deadline"
        );
    }

    async fn wait_until(flag: &AtomicBool) {
        for _ in 0..200 {
            if flag.load(Ordering::SeqCst) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("condition not met within 1s");
    }

    #[tokio::test]
    async fn cancellation_reaches_blocked_tool() {
        let model = ScriptedModel::new(&["```py\nweb_search(queries=[\"q\"])\n```<end_code>"], &[]);
        let fixture = make_fixture(model, ToolMode::Block, ReporterMode::Normal, Duration::ZERO);
        let cancellation = RunCancellation::new();
        let mut request = fast_request();
        request.cancellation = cancellation.clone();
        let mut agent = fixture
            .service
            .create_run("blocked tool question", request)
            .unwrap();
        let handle = tokio::spawn(async move { agent.run(None, false).await });
        wait_until(&fixture.tool_started).await;
        cancellation.cancel();
        let outcome = tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("cancellation must end the blocked-tool run")
            .expect("run task panicked");
        // The spawned task owned the agent; re-check via flags.
        let error = outcome.unwrap_err();
        assert_eq!(error.kind(), "cancelled");
        assert!(
            fixture.tool_dropped.load(Ordering::SeqCst),
            "blocked tool future must be dropped on cancellation"
        );
        assert!(fixture.reporter_calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn cancelled_during_report_discards_late_success() {
        let model = ScriptedModel::new(&["terminal answer"], &[]);
        let fixture = make_fixture(
            model,
            ToolMode::Return,
            ReporterMode::LateAfterCancel,
            Duration::ZERO,
        );
        let cancellation = RunCancellation::new();
        let canceller = cancellation.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            canceller.cancel();
        });
        let mut request = fast_request();
        request.cancellation = cancellation;
        let mut agent = fixture
            .service
            .create_run("late report question", request)
            .unwrap();
        let error = agent.run(None, false).await.unwrap_err();
        assert_eq!(error.kind(), "cancelled");
        assert_eq!(
            *fixture.reporter_calls.lock().unwrap(),
            vec!["generate:advanced".to_string()]
        );
        // Only the terminal turn: the late "# late report" was
        // discarded, so no final turn and no successful completion.
        assert_eq!(agent.trace.turns.len(), 1);
        assert!(agent.trace.turns[0].output.is_last);
        assert_eq!(agent.trace.turns[0].output.raw, "terminal answer");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancellation_kills_tool_owned_subprocess() {
        let model = ScriptedModel::new(&["```py\nweb_search(queries=[\"q\"])\n```<end_code>"], &[]);
        let fixture = make_fixture(
            model,
            ToolMode::SpawnChild,
            ReporterMode::Normal,
            Duration::ZERO,
        );
        let cancellation = RunCancellation::new();
        let mut request = fast_request();
        request.cancellation = cancellation.clone();
        let mut agent = fixture
            .service
            .create_run("subprocess question", request)
            .unwrap();
        let handle = tokio::spawn(async move { agent.run(None, false).await });
        wait_until(&fixture.tool_started).await;
        // Wait until the child pid is recorded, then prove it lives.
        let mut pid = None;
        for _ in 0..200 {
            pid = *fixture.child_pid.lock().unwrap();
            if pid.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let pid = pid.expect("tool must record its child pid");
        assert!(process_alive(pid), "child must be alive before cancel");
        cancellation.cancel();
        let outcome = tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("cancellation must end the run")
            .expect("run task panicked");
        assert_eq!(outcome.unwrap_err().kind(), "cancelled");
        // The dropped tool future owns the child (kill_on_drop):
        // poll until the pid is gone.
        let mut dead = false;
        for _ in 0..400 {
            if !process_alive(pid) {
                dead = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(dead, "child {pid} must be killed after cancellation");
    }

    #[cfg(unix)]
    fn process_alive(pid: u32) -> bool {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }
}
