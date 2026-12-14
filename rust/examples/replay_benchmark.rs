//! Offline replay benchmark (R97).
//!
//! Reads the checked-in benchmark dataset
//! (`benchs/ds_to_test_final_56.json`, JSON Lines: one object per
//! row with `task_id`, `Question`, `Final answer`, and `Level`)
//! and replays a fixed subset of its rows through the real Rust
//! research loop ([`ReasoningAgent`], R72) with every provider
//! stubbed:
//!
//! * the reasoning model is a scripted [`ModelClient`] that first
//!   emits one `web_search` action and then a terminal answer
//!   carrying the row's `Final answer` verbatim as canned text;
//! * `web_search` / `page_visit` are recording stub tools (no
//!   network, no search provider, no scraper);
//! * the report generator is a stub [`ReportGenerator`] that
//!   builds its Markdown from the finished trace, so the terminal
//!   wiring (exactly one selected report, final trace turn) is
//!   exercised for real;
//! * the clock is fixed and the inter-turn sleeper is a no-op, so
//!   a replay is deterministic and needs no credentials.
//!
//! > **Replay success is not model accuracy.** A passing row only
//! > proves the harness wiring worked end to end with scripted
//! > responses: the action was parsed and dispatched to the stub
//! > tool once, the terminal answer triggered exactly one report,
//! > and the returned Markdown contains the question, the stub
//! > tool evidence, and the scripted terminal text. The scripted
//! > terminal embeds the dataset's `Final answer` by construction,
//! > so its presence in the report is an echo check on the wiring,
//! > never evidence that any model answered correctly.
//! >
//! > The published figure in `README.md` — **84.12%** on Google's
//! > Frames benchmark with DeepSeek-R1-0528 — is **not** reproduced,
//! > measured, or validated by this runner. It no longer applies
//! > once providers are stubbed.
//!
//! Usage (from the repository root):
//!
//! ```text
//! CARGO_TARGET_DIR=/tmp/ii-port-53616-target \
//!   cargo run --manifest-path rust/Cargo.toml --example replay_benchmark
//! ```
//!
//! Flags: `--dataset <path>` (default
//! `benchs/ds_to_test_final_56.json`, resolved relative to the
//! current directory or the repository root), `--all` (every row
//! in file order instead of the fixed subset), `--task-id <id>`
//! (repeatable, overrides the fixed subset), `--offset <n>` and
//! `--limit <n>` (window applied after selection), and
//! `--format text|json`. The process exits non-zero when the
//! dataset cannot be read or parsed, the selection is empty or
//! names an unknown `task_id`, or any replayed row fails.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use clap::Parser;
use ii_researcher::config::settings::AgentConfig;
use ii_researcher::error::{Result, ServiceError};
use ii_researcher::reasoning::agent::{
    FixedClock, ModelClient, ReportGenerator, ReportType, RunRequest, RunService, TurnSleeper,
};
use ii_researcher::reasoning::stream::{
    token_channel, RunCancellation, TokenCallback, TokenReceiver,
};
use ii_researcher::reasoning::trace::Trace;
use ii_researcher::tools::history::ToolHistory;
use ii_researcher::tools::registry::{
    page_visit_metadata, web_search_metadata, Tool, ToolArguments, ToolMetadata, ToolRegistry,
    ToolStreamEvent,
};
use serde_json::{json, Value};

/// Default dataset path, relative to the repository root.
const DEFAULT_DATASET: &str = "benchs/ds_to_test_final_56.json";

/// Fixed replay subset: the first row of each `Level` in file
/// order (Levels 2, 1, and 3), so the default run is small,
/// deterministic, and covers every level present in the dataset.
const FIXED_TASK_IDS: [&str; 3] = [
    "17b5a6a3-bc87-42e8-b0fb-6ab0781ef2cc",
    "8e867cd7-cff9-4e6c-867a-ff5ddc2550be",
    "384d0dd8-e8a4-4cfe-963c-d37f256e7662",
];

/// Fixed date rendered into each run's instructions.
const FIXED_DATE: &str = "Mon, 01 Jan 2024 00:00:00 GMT";

/// Published README accuracy, quoted only to be disclaimed: it was
/// measured with a real model on Google's Frames benchmark and is
/// not reproduced by this offline replay.
const PUBLISHED_ACCURACY_NOTE: &str =
    "84.12% on Google Frames with DeepSeek-R1-0528 (README.md); NOT reproduced by this offline replay";

#[derive(Clone, Debug, Parser)]
#[command(
    about = "Offline replay of benchs/ds_to_test_final_56.json through scripted responses (R97). Replay success is a harness wiring check, not model accuracy.",
    version
)]
struct Args {
    /// Dataset path (JSON Lines, or a JSON array of row objects).
    #[arg(long, default_value = DEFAULT_DATASET)]
    dataset: PathBuf,

    /// Replay every row in file order instead of the fixed subset.
    #[arg(long)]
    all: bool,

    /// Replay only this `task_id` (repeatable; overrides the fixed subset).
    #[arg(long = "task-id")]
    task_ids: Vec<String>,

    /// Skip the first N rows of the selection.
    #[arg(long, default_value_t = 0)]
    offset: usize,

    /// Replay at most N rows of the selection.
    #[arg(long)]
    limit: Option<usize>,

    /// Output format: `text` or `json`.
    #[arg(long, value_parser = ["text", "json"], default_value = "text")]
    format: String,
}

/// One validated dataset row. Only the fields the replay needs are
/// kept; other columns (`Annotator Metadata`, `tools`, ...) are
/// ignored, matching how the Python baseline dataset is consumed.
#[derive(Clone, Debug, PartialEq)]
struct BenchmarkRow {
    task_id: String,
    question: String,
    final_answer: String,
    level: String,
}

impl BenchmarkRow {
    /// Short deterministic label derived from `task_id` (its first
    /// 8 characters), used in stub queries, URLs, and output.
    fn short_id(&self) -> &str {
        self.task_id.get(..8).unwrap_or(&self.task_id)
    }
}

/// Parse dataset text into validated rows.
///
/// The checked-in file is JSON Lines (one object per line, blank
/// lines skipped); a single JSON array of row objects is also
/// accepted so a reformatted export still replays. Malformed JSON
/// and rows missing `task_id`, `Question`, or `Final answer` are
/// errors naming the line (1-based; for the array form, the row).
fn parse_rows(text: &str) -> std::result::Result<Vec<BenchmarkRow>, String> {
    let trimmed = text.trim();
    if trimmed.starts_with('[') {
        let values: Vec<Value> = serde_json::from_str(trimmed)
            .map_err(|error| format!("dataset is not valid JSON: {error}"))?;
        values
            .iter()
            .enumerate()
            .map(|(index, value)| row_from_value(value, index + 1))
            .collect()
    } else {
        let mut rows = Vec::new();
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let value: Value = serde_json::from_str(line)
                .map_err(|error| format!("line {}: invalid JSON: {error}", index + 1))?;
            rows.push(row_from_value(&value, index + 1)?);
        }
        Ok(rows)
    }
}

fn row_from_value(value: &Value, line: usize) -> std::result::Result<BenchmarkRow, String> {
    let field = |name: &str| -> std::result::Result<String, String> {
        value
            .get(name)
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(ToString::to_string)
            .ok_or_else(|| format!("line {line}: missing or empty '{name}' field"))
    };
    Ok(BenchmarkRow {
        task_id: field("task_id")?,
        question: field("Question")?,
        final_answer: field("Final answer")?,
        level: value
            .get("Level")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
    })
}

/// Select the rows to replay: explicit `--task-id`s in the order
/// given, else every row (`--all`), else [`FIXED_TASK_IDS`]; then
/// apply `--offset` / `--limit`. Unknown ids and an empty result
/// are errors.
fn select_rows<'a>(
    rows: &'a [BenchmarkRow],
    task_ids: &[String],
    all: bool,
    offset: usize,
    limit: Option<usize>,
) -> std::result::Result<Vec<&'a BenchmarkRow>, String> {
    let mut selected: Vec<&BenchmarkRow> = if !task_ids.is_empty() {
        let mut picked = Vec::with_capacity(task_ids.len());
        for id in task_ids {
            match rows.iter().find(|row| &row.task_id == id) {
                Some(row) => picked.push(row),
                None => return Err(format!("unknown --task-id '{id}' (not in dataset)")),
            }
        }
        picked
    } else if all {
        rows.iter().collect()
    } else {
        let mut picked = Vec::with_capacity(FIXED_TASK_IDS.len());
        for id in FIXED_TASK_IDS {
            match rows.iter().find(|row| row.task_id == id) {
                Some(row) => picked.push(row),
                None => {
                    return Err(format!(
                        "fixed-subset task_id '{id}' is missing from the dataset"
                    ))
                }
            }
        }
        picked
    };
    selected = selected.into_iter().skip(offset).collect();
    if let Some(limit) = limit {
        selected.truncate(limit);
    }
    if selected.is_empty() {
        return Err("selection is empty (check --offset/--limit)".to_string());
    }
    Ok(selected)
}

/// Resolve the dataset path: as given relative to the current
/// directory, else relative to the repository root (the parent of
/// `rust/`, from `CARGO_MANIFEST_DIR`) so the example also works
/// when run from inside `rust/`.
fn resolve_dataset_path(dataset: &Path) -> PathBuf {
    if dataset.exists() {
        return dataset.to_path_buf();
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(repo_root) = manifest_dir.parent() {
        let candidate = repo_root.join(dataset);
        if candidate.exists() {
            return candidate;
        }
    }
    dataset.to_path_buf()
}

/// Scripted reasoning model: returns its canned responses in
/// order (one `web_search` action, then the terminal answer) and
/// errors when the loop asks for more, so an unexpected extra
/// model call fails the row instead of being masked.
struct ScriptedModel {
    responses: Mutex<VecDeque<String>>,
    calls: AtomicUsize,
}

impl ScriptedModel {
    fn next_response(&self) -> Result<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.responses.lock().unwrap().pop_front().ok_or_else(|| {
            ServiceError::upstream(
                None,
                None,
                "scripted model exhausted: replay loop made an unexpected extra call",
            )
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
        self.next_response()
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
        let response = self.next_response()?;
        let (sender, receiver) = token_channel(16);
        let _ = sender.try_send(Ok(response));
        Ok(receiver)
    }
}

/// One recorded stub-tool invocation.
#[derive(Clone, Debug)]
struct ToolCallRecord {
    /// Tool name (`web_search` or `page_visit`).
    tool: &'static str,
    /// `queries` (search) or `urls` (visit) argument, in order.
    items: Vec<String>,
    /// Question injected by dispatch (the run's dataset question).
    question: Option<String>,
}

/// Separator line after each stub search result (35 hyphens, as in
/// the real `web_search` tool output).
const SEPARATOR: &str = "-----------------------------------";

/// Recording stub for `web_search`: no provider, no network. Each
/// query yields one numbered result whose URL is a deterministic
/// `example.invalid` address recorded into the run's tool history
/// searched set, like the real tool.
struct StubSearchTool {
    metadata: ToolMetadata,
    label: String,
    log: Arc<Mutex<Vec<ToolCallRecord>>>,
}

#[async_trait]
impl Tool for StubSearchTool {
    fn metadata(&self) -> &ToolMetadata {
        &self.metadata
    }

    async fn execute(
        &self,
        tool_history: Option<&mut ToolHistory>,
        arguments: &ToolArguments,
        _config: &AgentConfig,
    ) -> std::result::Result<String, ServiceError> {
        let queries = arguments.get_string_list("queries");
        self.log.lock().unwrap().push(ToolCallRecord {
            tool: "web_search",
            items: queries.clone(),
            question: arguments.get_str("question").map(ToString::to_string),
        });
        let mut output = String::new();
        let mut urls = Vec::new();
        for query in &queries {
            let url = format!("https://example.invalid/replay/{}", self.label);
            output.push_str(&format!("Query: {query}\n"));
            output.push_str(&format!(
                "Output 1:\nTitle: Offline replay stub result for {label}\nURL: {url}\nSnippet: Scripted stub snippet (not a real page).\n{SEPARATOR}\n",
                label = self.label,
            ));
            urls.push(url);
        }
        if let Some(history) = tool_history {
            history.add_searched_queries(urls);
        }
        Ok(output)
    }
}

/// Recording stub for `page_visit`: never called by the scripted
/// responses, but registered so the run's tool descriptions match
/// the real registry shape. Records visits into the run history.
struct StubVisitTool {
    metadata: ToolMetadata,
    log: Arc<Mutex<Vec<ToolCallRecord>>>,
}

#[async_trait]
impl Tool for StubVisitTool {
    fn metadata(&self) -> &ToolMetadata {
        &self.metadata
    }

    async fn execute(
        &self,
        tool_history: Option<&mut ToolHistory>,
        arguments: &ToolArguments,
        _config: &AgentConfig,
    ) -> std::result::Result<String, ServiceError> {
        let urls = arguments.get_string_list("urls");
        self.log.lock().unwrap().push(ToolCallRecord {
            tool: "page_visit",
            items: urls.clone(),
            question: arguments.get_str("question").map(ToString::to_string),
        });
        if let Some(history) = tool_history {
            history.add_visited_urls(urls.iter().cloned());
        }
        Ok(urls
            .iter()
            .map(|url| format!("Stub page_visit content for {url}"))
            .collect::<Vec<_>>()
            .join("\n"))
    }
}

/// Stub report generator: counts invocations and builds Markdown
/// from the finished trace (question, action-turn tool evidence,
/// terminal turn text) plus the searched URLs in the run history.
/// Building from the trace — not from the dataset row — is what
/// makes the report-presence checks a wiring test.
struct StubReporter {
    calls: AtomicUsize,
}

impl StubReporter {
    fn build_report(tool_history: &ToolHistory, trace: &Trace) -> String {
        let terminal = trace
            .turns
            .last()
            .map(|turn| turn.output.raw.clone())
            .unwrap_or_default();
        let evidence = trace
            .turns
            .iter()
            .find(|turn| turn.output.action.is_some())
            .map(|turn| turn.action_result.clone())
            .unwrap_or_default();
        let mut references: Vec<&String> = tool_history.get_searched_queries().iter().collect();
        references.sort();
        let mut report = format!(
            "# Offline replay report (stubbed)\n\nQuestion: {}\n\n{terminal}\n",
            trace.query
        );
        if !evidence.is_empty() {
            report.push_str(&format!("\nTool evidence:\n{evidence}"));
        }
        if !references.is_empty() {
            report.push_str("\nReferences:\n");
            for url in references {
                report.push_str(&format!("- {url}\n"));
            }
        }
        report
    }
}

#[async_trait]
impl ReportGenerator for StubReporter {
    async fn generate(
        &self,
        tool_history: &mut ToolHistory,
        trace: &mut Trace,
        _report_type: ReportType,
        _stream_event: Option<ToolStreamEvent<'_>>,
        _on_token: Option<TokenCallback<'_>>,
        _cancellation: &RunCancellation,
    ) -> Result<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(Self::build_report(tool_history, trace))
    }

    async fn generate_stream(
        &self,
        tool_history: &mut ToolHistory,
        trace: &mut Trace,
        report_type: ReportType,
        stream_event: Option<ToolStreamEvent<'_>>,
        on_token: Option<TokenCallback<'_>>,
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

/// Inter-turn sleeper that never waits: the replay is offline and
/// deterministic, and Python's one-second delay would only slow it.
struct NoopSleeper;

#[async_trait]
impl TurnSleeper for NoopSleeper {
    async fn sleep(&self, _duration: Duration) {}
}

/// The two canned model responses for one row: a `web_search`
/// action fence (the shape the real loop parses, R12–R16), then a
/// terminal answer carrying the row's `Final answer` verbatim.
fn scripted_responses(row: &BenchmarkRow) -> Vec<String> {
    let short = row.short_id();
    vec![
        format!(
            "Let me search for replay evidence.\n```py\nweb_search(queries=[\"replay {short}\"])\n```<end_code>"
        ),
        format!(
            "Scripted terminal answer for replay {short}.\nFinal answer: {}",
            row.final_answer
        ),
    ]
}

/// Validated result of replaying one row. `passed` covers only
/// harness wiring (see the module docs); `scripted_answer_echoed`
/// records that the scripted terminal text — which embeds the
/// dataset answer by construction — survived into the report.
#[derive(Clone, Debug)]
struct ReplayOutcome {
    task_id: String,
    level: String,
    passed: bool,
    failures: Vec<String>,
    model_calls: usize,
    search_calls: usize,
    visit_calls: usize,
    reporter_calls: usize,
    trace_turns: usize,
    scripted_answer_echoed: bool,
    elapsed_ms: u128,
}

/// Replay one row through a fresh, fully stubbed run service and
/// validate the wiring: exactly one dispatched `web_search` call
/// carrying the injected dataset question, exactly one report
/// generation, a three-turn final trace (action, terminal,
/// report), and a Markdown report containing the question, the
/// stub evidence, and the scripted terminal text.
async fn replay_one(row: &BenchmarkRow) -> ReplayOutcome {
    let started = Instant::now();
    let short = row.short_id().to_string();
    let expected_query = format!("replay {short}");
    let stub_url = format!("https://example.invalid/replay/{short}");

    let model = Arc::new(ScriptedModel {
        responses: Mutex::new(scripted_responses(row).into()),
        calls: AtomicUsize::new(0),
    });
    let reporter = Arc::new(StubReporter {
        calls: AtomicUsize::new(0),
    });
    let tool_log = Arc::new(Mutex::new(Vec::new()));
    let mut registry = ToolRegistry::new();
    registry
        .register(Arc::new(StubSearchTool {
            metadata: web_search_metadata(),
            label: short.clone(),
            log: tool_log.clone(),
        }))
        .expect("web_search metadata has a name");
    registry
        .register(Arc::new(StubVisitTool {
            metadata: page_visit_metadata(),
            log: tool_log.clone(),
        }))
        .expect("page_visit metadata has a name");

    let service = match RunService::new(model.clone(), reporter.clone()) {
        Ok(service) => service
            .with_base_config(AgentConfig::default())
            .with_registry(registry)
            .with_clock(Arc::new(FixedClock::new(FIXED_DATE)))
            .with_sleeper(Arc::new(NoopSleeper))
            .with_inter_turn_delay(Duration::ZERO),
        Err(error) => {
            return ReplayOutcome {
                task_id: row.task_id.clone(),
                level: row.level.clone(),
                passed: false,
                failures: vec![format!("run service construction failed: {error}")],
                model_calls: 0,
                search_calls: 0,
                visit_calls: 0,
                reporter_calls: 0,
                trace_turns: 0,
                scripted_answer_echoed: false,
                elapsed_ms: started.elapsed().as_millis(),
            };
        }
    };

    let request = RunRequest {
        report_type: ReportType::Basic,
        run_timeout: Some(Duration::from_secs(30)),
        inter_turn_delay: Some(Duration::ZERO),
        ..RunRequest::default()
    };

    let mut failures: Vec<String> = Vec::new();
    let (report, turns, searched) = match service.create_run(row.question.clone(), request) {
        Ok(mut agent) => match agent.run(None, false).await {
            Ok(report) => {
                let turns = agent.trace.turns.len();
                let searched = agent.tool_history.get_searched_queries().clone();
                (Some(report), turns, searched)
            }
            Err(error) => {
                failures.push(format!("research run failed: {error}"));
                (None, agent.trace.turns.len(), Default::default())
            }
        },
        Err(error) => {
            failures.push(format!("run construction failed: {error}"));
            (None, 0, Default::default())
        }
    };

    let log = tool_log.lock().unwrap().clone();
    let search_calls: Vec<&ToolCallRecord> = log
        .iter()
        .filter(|record| record.tool == "web_search")
        .collect();
    let visit_calls = log
        .iter()
        .filter(|record| record.tool == "page_visit")
        .count();

    let model_calls = model.calls.load(Ordering::SeqCst);
    if model_calls != 2 {
        failures.push(format!(
            "expected 2 scripted model calls (action + terminal), got {model_calls}"
        ));
    }
    if search_calls.len() != 1 {
        failures.push(format!(
            "expected exactly 1 web_search dispatch, got {}",
            search_calls.len()
        ));
    } else {
        let call = search_calls[0];
        if call.items != [expected_query.clone()] {
            failures.push(format!(
                "web_search queries {:?}, expected [\"{expected_query}\"]",
                call.items
            ));
        }
        if call.question.as_deref() != Some(row.question.as_str()) {
            failures.push("dispatch did not inject the dataset question".to_string());
        }
    }
    if visit_calls != 0 {
        failures.push(format!(
            "expected 0 page_visit dispatches, got {visit_calls}"
        ));
    }
    let reporter_calls = reporter.calls.load(Ordering::SeqCst);
    if reporter_calls != 1 {
        failures.push(format!(
            "expected exactly 1 report generation, got {reporter_calls}"
        ));
    }
    if turns != 3 {
        failures.push(format!(
            "expected 3 trace turns (action, terminal, report), got {turns}"
        ));
    }
    if !searched.contains(&stub_url) {
        failures.push(format!(
            "stub result URL {stub_url} not recorded in tool history"
        ));
    }

    let mut scripted_answer_echoed = false;
    if let Some(report) = &report {
        if !report.starts_with("# ") || report.trim().is_empty() {
            failures.push("report is not non-empty Markdown".to_string());
        }
        if !report.contains(&row.question) {
            failures.push("report does not contain the dataset question".to_string());
        }
        if !report.contains(&stub_url) {
            failures.push("report does not contain the stub tool evidence".to_string());
        }
        // Echo check only: the scripted terminal embeds the dataset
        // answer by construction, so presence proves the terminal
        // text flowed trace -> reporter -> Markdown, nothing more.
        scripted_answer_echoed = report.contains(&row.final_answer);
        if !scripted_answer_echoed {
            failures.push("report does not contain the scripted terminal text".to_string());
        }
    }

    ReplayOutcome {
        task_id: row.task_id.clone(),
        level: row.level.clone(),
        passed: failures.is_empty(),
        failures,
        model_calls,
        search_calls: search_calls.len(),
        visit_calls,
        reporter_calls,
        trace_turns: turns,
        scripted_answer_echoed,
        elapsed_ms: started.elapsed().as_millis(),
    }
}

fn outcome_json(outcome: &ReplayOutcome) -> Value {
    json!({
        "task_id": outcome.task_id,
        "level": outcome.level,
        "replay_status": if outcome.passed { "pass" } else { "fail" },
        "failures": outcome.failures,
        "model_calls": outcome.model_calls,
        "web_search_calls": outcome.search_calls,
        "page_visit_calls": outcome.visit_calls,
        "reporter_calls": outcome.reporter_calls,
        "trace_turns": outcome.trace_turns,
        "scripted_answer_echoed": outcome.scripted_answer_echoed,
        "elapsed_ms": outcome.elapsed_ms,
    })
}

fn disclaimer_lines() -> Vec<String> {
    vec![
        "REPLAY ONLY: scripted/stubbed responses — replay_pass_rate_harness_only is a wiring \
         check, NOT model accuracy."
            .to_string(),
        format!(
            "Published accuracy ({PUBLISHED_ACCURACY_NOTE}) is not reproduced or validated here."
        ),
        "scripted_answer_echoed means the canned terminal text survived \
         trace -> reporter -> Markdown; it is not a correctness score."
            .to_string(),
    ]
}

async fn run(args: Args) -> Result<()> {
    let dataset_path = resolve_dataset_path(&args.dataset);
    let text = std::fs::read_to_string(&dataset_path).map_err(|error| {
        ServiceError::input(format!(
            "cannot read dataset {}: {error}",
            dataset_path.display()
        ))
    })?;
    let rows = parse_rows(&text)
        .map_err(|message| ServiceError::input(format!("{}: {message}", dataset_path.display())))?;
    let selected = select_rows(&rows, &args.task_ids, args.all, args.offset, args.limit)
        .map_err(ServiceError::input)?;

    let mut outcomes = Vec::with_capacity(selected.len());
    for row in &selected {
        outcomes.push(replay_one(row).await);
    }
    let passed = outcomes.iter().filter(|outcome| outcome.passed).count();
    let failed = outcomes.len() - passed;

    if args.format == "json" {
        let summary = json!({
            "dataset": dataset_path.display().to_string(),
            "dataset_rows": rows.len(),
            "selected_rows": selected.len(),
            "replay_passed": passed,
            "replay_failed": failed,
            "replay_pass_rate_harness_only": if outcomes.is_empty() {
                0.0
            } else {
                passed as f64 / outcomes.len() as f64
            },
            "model_accuracy": "not_measured_offline_replay",
            "published_accuracy_not_reproduced": PUBLISHED_ACCURACY_NOTE,
            "results": outcomes.iter().map(outcome_json).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    } else {
        println!("Offline replay benchmark (R97) — scripted responses, stubbed providers");
        for line in disclaimer_lines() {
            println!("NOTE: {line}");
        }
        println!(
            "dataset={} rows={} selected={}",
            dataset_path.display(),
            rows.len(),
            selected.len()
        );
        for outcome in &outcomes {
            let status = if outcome.passed { "PASS" } else { "FAIL" };
            println!(
                "[{status}] task_id={} level={} model_calls={} web_search_calls={} \
                 page_visit_calls={} reporter_calls={} trace_turns={} \
                 scripted_answer_echoed={} elapsed_ms={}",
                outcome.task_id,
                outcome.level,
                outcome.model_calls,
                outcome.search_calls,
                outcome.visit_calls,
                outcome.reporter_calls,
                outcome.trace_turns,
                outcome.scripted_answer_echoed,
                outcome.elapsed_ms,
            );
            for failure in &outcome.failures {
                println!("  failure: {failure}");
            }
        }
        let rate = if outcomes.is_empty() {
            0.0
        } else {
            passed as f64 / outcomes.len() as f64
        };
        println!(
            "summary: replay_passed={passed} replay_failed={failed} \
             replay_pass_rate_harness_only={rate:.3} model_accuracy=not_measured_offline_replay"
        );
    }

    if failed > 0 {
        return Err(ServiceError::input(format!(
            "{failed} of {} replayed rows failed (harness wiring check; see failures above)",
            outcomes.len()
        )));
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> std::process::ExitCode {
    let args = Args::parse();
    match run(args).await {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("replay_benchmark: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_row(task_id: &str, level: &str, answer: &str) -> BenchmarkRow {
        BenchmarkRow {
            task_id: task_id.to_string(),
            question: format!("Question for {task_id}?"),
            final_answer: answer.to_string(),
            level: level.to_string(),
        }
    }

    #[test]
    fn parse_rows_reads_jsonl_and_skips_blank_lines() {
        let text = concat!(
            "{\"task_id\":\"aaaaaaaa-0000\",\"Question\":\"Q1?\",\"Final answer\":\"42\",\"Level\":\"1\"}\n",
            "\n",
            "{\"task_id\":\"bbbbbbbb-0000\",\"Question\":\"Q2?\",\"Final answer\":\"yes\",\"Level\":\"2\"}\n",
        );
        let rows = parse_rows(text).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].task_id, "aaaaaaaa-0000");
        assert_eq!(rows[0].short_id(), "aaaaaaaa");
        assert_eq!(rows[0].final_answer, "42");
        assert_eq!(rows[1].level, "2");
    }

    #[test]
    fn parse_rows_accepts_json_array_form() {
        let text = r#"[{"task_id":"aaaaaaaa-0000","Question":"Q?","Final answer":"42"}]"#;
        let rows = parse_rows(text).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].level, "");
    }

    #[test]
    fn parse_rows_rejects_malformed_json_and_missing_fields() {
        let bad_json =
            "{\"task_id\":\"aaaaaaaa-0000\",\"Question\":\"Q?\",\"Final answer\":\"42\"}\nnot json\n";
        let error = parse_rows(bad_json).unwrap_err();
        assert!(error.contains("line 2"), "{error}");
        let missing = "{\"task_id\":\"x\",\"Question\":\"Q?\"}\n";
        let error = parse_rows(missing).unwrap_err();
        assert!(
            error.contains("line 1") && error.contains("Final answer"),
            "{error}"
        );
    }

    #[test]
    fn fixed_subset_resolves_against_checked_in_dataset() {
        // Same shape assertion as the Python baseline count: 56
        // JSONL rows, levels 1/2/3 present, fixed ids resolvable.
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../benchs/ds_to_test_final_56.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let rows = parse_rows(&text).unwrap();
        assert_eq!(rows.len(), 56);
        let selected = select_rows(&rows, &[], false, 0, None).unwrap();
        assert_eq!(selected.len(), 3);
        let levels: Vec<&str> = selected.iter().map(|row| row.level.as_str()).collect();
        assert_eq!(levels, ["2", "1", "3"]);
        assert!(selected.iter().all(|row| !row.final_answer.is_empty()));
        assert_eq!(select_rows(&rows, &[], true, 0, None).unwrap().len(), 56);
    }

    #[test]
    fn select_rows_windows_and_unknown_ids() {
        let rows = vec![
            sample_row("aaaaaaaa-0000", "1", "a"),
            sample_row("bbbbbbbb-0000", "2", "b"),
            sample_row("cccccccc-0000", "3", "c"),
        ];
        let window = select_rows(&rows, &[], true, 1, Some(1)).unwrap();
        assert_eq!(window.len(), 1);
        assert_eq!(window[0].task_id, "bbbbbbbb-0000");
        let picked = select_rows(&rows, &["cccccccc-0000".to_string()], false, 0, None).unwrap();
        assert_eq!(picked[0].task_id, "cccccccc-0000");
        let error = select_rows(&rows, &["missing-id".to_string()], false, 0, None).unwrap_err();
        assert!(error.contains("missing-id"), "{error}");
        assert!(select_rows(&rows, &[], true, 99, None).is_err());
    }

    #[test]
    fn scripted_responses_embed_action_then_terminal_answer() {
        let row = sample_row("aaaaaaaa-0000", "1", "42");
        let responses = scripted_responses(&row);
        assert_eq!(responses.len(), 2);
        assert!(responses[0].contains("web_search(queries=[\"replay aaaaaaaa\"])"));
        assert!(responses[0].contains("```py"));
        assert!(responses[1].contains("Final answer: 42"));
    }

    #[tokio::test]
    async fn replay_one_passes_for_a_sample_row() {
        let row = sample_row("aaaaaaaa-0000", "1", "42");
        let outcome = replay_one(&row).await;
        assert!(outcome.passed, "failures: {:?}", outcome.failures);
        assert_eq!(outcome.model_calls, 2);
        assert_eq!(outcome.search_calls, 1);
        assert_eq!(outcome.visit_calls, 0);
        assert_eq!(outcome.reporter_calls, 1);
        assert_eq!(outcome.trace_turns, 3);
        assert!(outcome.scripted_answer_echoed);
    }
}
