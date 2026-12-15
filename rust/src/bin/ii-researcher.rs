//! II-Researcher CLI (R74, R76).
//!
//! Port of `ii_researcher/cli.py`: a required `--question`,
//! `--stream` and `--save-report` flags, and `--report-type`
//! defaulting to `basic`. The Python entry point loads `.env`
//! with `load_dotenv()` (existing environment variables win),
//! runs one research request through `ReasoningAgent`, prints
//! every streamed token to stdout with a flush, and saves the
//! Markdown report only when `--save-report` is given (see
//! [`ii_researcher::cli::report_file`], R75).
//!
//! Stdout contract, matching the Python baseline per mode:
//!
//! * Non-streaming: nothing is written to stdout; the token
//!   callback is never invoked on either the reasoning or the
//!   report path.
//! * Streaming: each reasoning delta and each report delta is
//!   printed as it arrives, preceded (for the report phase) by
//!   the baseline's `Generating ... report stream` line from
//!   `ReportBuilder.generate_stream` (`report.py` lines 58 and
//!   61). The shared Rust report builder does not print those
//!   lines, so the thin [`CliReporter`] wrapper below emits
//!   them at exactly that point to keep stdout identical.
//!
//! Python failures surface as tracebacks on stderr with exit
//! code 1; argument errors exit 2 through the parser. This port
//! prints the typed error to stderr and exits 1, reserving
//! exit 2 for argument parsing.
//!
//! Python's `main` also archives the finished report through
//! `ii_researcher/delivery.py` (Selfactor artifact/Brain
//! delivery, AX-II-RESEARCH-DURABLE-DELIVERY). That module has
//! no port row in this batch; its output is stderr-only, so
//! stdout parity above is unaffected, and runs are effectively
//! local-only (like `II_RESEARCH_LOCAL_ONLY=1`) until delivery
//! is ported. See the source map (R96).

use std::io::Write as _;
use std::process::ExitCode;
use std::sync::Arc;

use async_trait::async_trait;
use clap::Parser;
use ii_researcher::config::settings::{AgentConfig, ReportConfig};
use ii_researcher::error::Result;
use ii_researcher::model::transport::ModelTransport;
use ii_researcher::reasoning::agent::{
    HttpModelClient, ReportGenerator, ReportType, RunRequest, RunService,
};
use ii_researcher::reasoning::depth::ResearchDepth;
use ii_researcher::reasoning::stream::{RunCancellation, TokenCallback};
use ii_researcher::reasoning::trace::Trace;
use ii_researcher::report::ReportBuilder;
use ii_researcher::tools::history::ToolHistory;
use ii_researcher::tools::registry::ToolStreamEvent;

/// Command-line arguments, mirroring the `ArgumentParser` in
/// `ii_researcher/cli.py` (`description="AI Research Agent"`).
#[derive(Clone, Debug, Parser)]
#[command(about = "AI Research Agent", version)]
struct Args {
    /// The question to research
    #[arg(long, required = true)]
    question: String,

    /// Save the result to a markdown file
    #[arg(long = "save-report")]
    save_report: bool,

    /// Stream the result
    #[arg(long)]
    stream: bool,

    /// Research passes (1–5), or exhaustive until a pass finds no new sources
    #[arg(long, default_value = "1")]
    depth: ResearchDepth,

    /// Report type
    #[arg(long = "report-type", default_value = "basic", value_parser = ["basic", "advanced"])]
    report_type: String,
}

impl Args {
    /// Selected report mode. The parser restricts the value to
    /// `basic` / `advanced` (the Python `ReportType` values,
    /// case-sensitive), so anything else is unreachable here.
    fn report_type(&self) -> ReportType {
        match self.report_type.as_str() {
            "basic" => ReportType::Basic,
            "advanced" => ReportType::Advanced,
            other => unreachable!("clap restricts --report-type, got {other:?}"),
        }
    }
}

/// The shared [`ReportBuilder`] behind the CLI stdout contract:
/// delegates every call unchanged, except that streaming
/// generation first prints the baseline's
/// `Generating ... report stream in generate_stream` line to
/// stdout (Python `print` calls in
/// `ReportBuilder.generate_stream`).
struct CliReporter {
    inner: ReportBuilder,
}

#[async_trait]
impl ReportGenerator for CliReporter {
    async fn generate(
        &self,
        tool_history: &mut ToolHistory,
        trace: &mut Trace,
        report_type: ReportType,
        stream_event: Option<ToolStreamEvent<'_>>,
        on_token: Option<TokenCallback<'_>>,
        cancellation: &RunCancellation,
    ) -> Result<String> {
        ReportGenerator::generate(
            &self.inner,
            tool_history,
            trace,
            report_type,
            stream_event,
            on_token,
            cancellation,
        )
        .await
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
        match report_type {
            ReportType::Basic => {
                println!("Generating basic report stream in generate_stream");
            }
            ReportType::Advanced => {
                println!("Generating advanced report stream in generate_stream");
            }
        }
        ReportGenerator::generate_stream(
            &self.inner,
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

/// Load `.env`, run one research request, and save the report
/// only when asked (Python `main`).
async fn run(args: Args) -> Result<()> {
    // Python loads dotenv at import time, before any config is
    // read; existing environment variables take precedence.
    let _ = dotenvy::dotenv();

    let config = AgentConfig::from_env()?;
    let report_type = args.report_type();
    let model_transport =
        ModelTransport::from_parts(config.llm.base_url.clone(), config.llm.api_key.clone())?;
    let report_config = ReportConfig {
        llm: config.llm.clone(),
    };
    let reporter = Arc::new(CliReporter {
        inner: ReportBuilder::from_config(&report_config)?,
    });
    let service = RunService::new(Arc::new(HttpModelClient::new(model_transport)), reporter)?
        .with_base_config(config);

    // Python's `on_token`: print each streamed token to stdout
    // and flush immediately. The agent invokes it only on the
    // streaming paths, so non-streaming runs stay silent.
    let on_token = |token: &str| {
        let mut stdout = std::io::stdout().lock();
        let _ = stdout.write_all(token.as_bytes());
        let _ = stdout.flush();
    };

    let request = RunRequest {
        report_type,
        ..Default::default()
    };
    let result = service
        .create_run(args.question.clone(), request)?
        .run_with_depth(args.depth, Some(&on_token), args.stream)
        .await?;

    if args.save_report {
        ii_researcher::cli::report_file::save_report(&args.question, &result)?;
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    // Load dotenv before parsing as well, mirroring the Python
    // import-time call; `run` loading again is a no-op because
    // already-set variables keep precedence.
    let _ = dotenvy::dotenv();
    let args = Args::parse();
    match run(args).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::error::ErrorKind;

    fn parse(argv: &[&str]) -> std::result::Result<Args, clap::Error> {
        Args::try_parse_from(argv)
    }

    #[test]
    fn minimal_invocation_uses_basic_defaults() {
        let args = parse(&["ii-researcher", "--question", "What is AI?"]).unwrap();
        assert_eq!(args.question, "What is AI?");
        assert!(!args.save_report);
        assert!(!args.stream);
        assert_eq!(args.report_type, "basic");
        assert_eq!(args.report_type(), ReportType::Basic);
    }

    #[test]
    fn all_flags_parse_including_equals_form() {
        let args = parse(&[
            "ii-researcher",
            "--question=What is AI?",
            "--save-report",
            "--stream",
            "--report-type",
            "advanced",
        ])
        .unwrap();
        assert_eq!(args.question, "What is AI?");
        assert!(args.save_report);
        assert!(args.stream);
        assert_eq!(args.report_type(), ReportType::Advanced);
        assert_eq!(args.report_type().as_str(), "advanced");
    }

    #[test]
    fn missing_question_is_rejected() {
        let error = parse(&["ii-researcher"]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument);
        assert_eq!(error.exit_code(), 2);
        let rendered = error.to_string();
        assert!(
            rendered.contains("--question"),
            "error names the missing flag: {rendered}"
        );
        // Flags without the question are still missing the question.
        let error = parse(&["ii-researcher", "--stream", "--save-report"]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn depth_accepts_only_supported_values() {
        for depth in ["1", "2", "3", "4", "5", "exhaustive"] {
            assert!(parse(&["ii-researcher", "--question", "q", "--depth", depth]).is_ok());
        }
        for depth in ["0", "6", "deep", "Exhaustive", "", "01"] {
            let error = parse(&["ii-researcher", "--question", "q", "--depth", depth]).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ValueValidation);
        }
    }

    #[test]
    fn unsupported_report_type_is_rejected() {
        for bogus in ["bogus", "BASIC", "Basic", "advanced ", ""] {
            let error =
                parse(&["ii-researcher", "--question", "q", "--report-type", bogus]).unwrap_err();
            assert_eq!(
                error.kind(),
                ErrorKind::InvalidValue,
                "value {bogus:?} must be rejected"
            );
            assert_eq!(error.exit_code(), 2);
        }
    }

    #[test]
    fn help_exits_through_the_parser() {
        let error = parse(&["ii-researcher", "--help"]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::DisplayHelp);
        assert_eq!(error.exit_code(), 0);
        let rendered = error.to_string();
        assert!(rendered.contains("AI Research Agent"), "{rendered}");
        assert!(rendered.contains("--question"), "{rendered}");
        assert!(rendered.contains("--save-report"), "{rendered}");
        assert!(rendered.contains("--stream"), "{rendered}");
        assert!(rendered.contains("--report-type"), "{rendered}");
    }

    #[test]
    fn unknown_flag_is_rejected() {
        let error = parse(&["ii-researcher", "--question", "q", "--bogus"]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnknownArgument);
    }
}
