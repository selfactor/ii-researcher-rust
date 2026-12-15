//! R90 — CLI public entry point.
//!
//! Source: `ii_researcher/cli.py`. Each test spawns the real
//! `ii-researcher` binary against a loopback model stub
//! (`OPENAI_BASE_URL` pointed at the stub, credentials from the
//! child environment) and asserts the public contract:
//!
//! * argument parsing (`--question` required, `--stream`,
//!   `--save-report`, `--report-type` defaulting to `basic`;
//!   unsupported types and a missing question exit 2);
//! * streaming stdout: reasoning deltas, the baseline's
//!   `Generating basic report stream in generate_stream` line,
//!   then report deltas; non-streaming stdout stays empty;
//! * the saved Markdown filename (`[^a-zA-Z0-9]` → `_`, cut to
//!   100 chars, `.md`) and its exact bytes, written only with
//!   `--save-report`.

use std::net::SocketAddr;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::process::Command;
use tokio::task::JoinHandle;

const REASONING_MODEL: &str = "r1";
const REPORT_MODEL: &str = "gpt-4o";
const BASIC_REPORT: &str = "# CLI Report\n\nStub findings.\n";
const STREAM_REPORT: &str = "# CLI Report";
const INTRO_TEXT: &str = "INTRO_TEXT";
const ALPHA_TEXT: &str = "ALPHA_TEXT";
const BETA_TEXT: &str = "BETA_TEXT";
const ADVANCED_REPORT: &str = "INTRO_TEXT\n\nALPHA_TEXT\n\nBETA_TEXT\n\n\n## References\n\n";

// ---------------------------------------------------------------------------
// Loopback model stub
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CapturedRequest {
    path: String,
    authorization: Option<String>,
    body: Value,
}

fn completion_response(content: &str) -> String {
    json!({
        "choices": [{ "message": { "content": content }, "finish_reason": "stop" }]
    })
    .to_string()
}

fn sse_response(chunks: &[&str]) -> String {
    let mut body = String::new();
    for chunk in chunks {
        let payload = json!({ "choices": [{ "delta": { "content": chunk } }] });
        body.push_str(&format!("data: {payload}\n\n"));
    }
    body.push_str("data: [DONE]\n\n");
    body
}

/// Route one chat-completions request body to a canned
/// response, mirroring what a real model server would return
/// for each stage of the run.
fn route(body: &Value) -> (u16, &'static str, String) {
    let model = body["model"].as_str().unwrap_or("");
    let streaming = body.get("stream") == Some(&json!(true));
    let user = body["messages"][1]["content"].as_str().unwrap_or("");
    if body.get("response_format").is_some() {
        let content = json!({ "subtopics": ["Alpha", "Beta"] }).to_string();
        (200, "application/json", completion_response(&content))
    } else if model == REASONING_MODEL {
        if streaming {
            (
                200,
                "text/event-stream",
                sse_response(&["reasoning ", "answer"]),
            )
        } else {
            (
                200,
                "application/json",
                completion_response("terminal reasoning answer"),
            )
        }
    } else if streaming {
        (
            200,
            "text/event-stream",
            sse_response(&["# CLI ", "Report"]),
        )
    } else if user.contains("report introduction on the topic") {
        (200, "application/json", completion_response(INTRO_TEXT))
    } else if user.contains("currently writing the report on the subtopic: Alpha") {
        (200, "application/json", completion_response(ALPHA_TEXT))
    } else if user.contains("currently writing the report on the subtopic: Beta") {
        (200, "application/json", completion_response(BETA_TEXT))
    } else {
        (200, "application/json", completion_response(BASIC_REPORT))
    }
}

/// Start the stub: serves requests sequentially until aborted,
/// capturing every request for assertions.
async fn start_stub() -> (SocketAddr, Arc<Mutex<Vec<CapturedRequest>>>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let captured: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_sink = captured.clone();
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let mut buffer: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                let read = match socket.read(&mut chunk).await {
                    Ok(read) => read,
                    Err(_) => break 0,
                };
                if read == 0 {
                    break 0;
                };
                buffer.extend_from_slice(&chunk[..read]);
                if let Some(pos) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let header_text = String::from_utf8_lossy(&buffer[..header_end]).to_string();
            let mut lines = header_text.lines();
            let request_line = lines.next().unwrap_or_default();
            let path = request_line
                .split_whitespace()
                .nth(1)
                .unwrap_or_default()
                .to_string();
            let mut content_length = 0usize;
            let mut authorization = None;
            for line in lines {
                if let Some((name, value)) = line.split_once(':') {
                    let name = name.trim();
                    let value = value.trim();
                    if name.eq_ignore_ascii_case("content-length") {
                        content_length = value.parse().unwrap_or(0);
                    } else if name.eq_ignore_ascii_case("authorization") {
                        authorization = Some(value.to_string());
                    }
                }
            }
            while buffer.len() < header_end + content_length {
                let Ok(read) = socket.read(&mut chunk).await else {
                    break;
                };
                if read == 0 {
                    break;
                };
                buffer.extend_from_slice(&chunk[..read]);
            }
            let body_text =
                String::from_utf8_lossy(&buffer[header_end..header_end + content_length])
                    .to_string();
            let body: Value = serde_json::from_str(&body_text).unwrap_or(Value::Null);
            captured_sink.lock().unwrap().push(CapturedRequest {
                path,
                authorization,
                body: body.clone(),
            });
            let (status, content_type, response_body) = route(&body);
            let response = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                response_body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
        }
    });
    (addr, captured, handle)
}

// ---------------------------------------------------------------------------
// Binary runner
// ---------------------------------------------------------------------------

struct CliOutput {
    status: std::process::ExitStatus,
    stdout: String,
    stderr: String,
}

/// Spawn the CLI in `dir` with a clean environment carrying
/// only the stub endpoint and a fixture API key.
async fn run_cli(dir: &Path, args: &[&str], base_url: &str) -> CliOutput {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ii-researcher"));
    command
        .args(args)
        .current_dir(dir)
        .env_clear()
        .env("OPENAI_BASE_URL", base_url)
        .env("OPENAI_API_KEY", "cli-test-key")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(60), command.output())
        .await
        .expect("CLI finishes within the test deadline")
        .expect("CLI spawns");
    CliOutput {
        status: output.status,
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn dir_entries(dir: &Path) -> Vec<String> {
    let mut entries: Vec<String> = std::fs::read_dir(dir)
        .expect("read temp dir")
        .map(|entry| {
            entry
                .expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    entries.sort();
    entries
}

fn assert_stub_requests(captured: &[CapturedRequest], expected_models: &[&str]) {
    assert_eq!(
        captured.len(),
        expected_models.len(),
        "request count: {captured:?}"
    );
    for (request, model) in captured.iter().zip(expected_models) {
        assert_eq!(request.path, "/v1/chat/completions");
        assert_eq!(
            request.authorization.as_deref(),
            Some("Bearer cli-test-key")
        );
        assert_eq!(request.body["model"], json!(model));
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn explicit_depth_one_preserves_saved_basic_and_advanced_reports() {
    for report_type in ["basic", "advanced"] {
        let mut reports = Vec::new();
        for depth_args in [&[][..], &["--depth", "1"][..]] {
            let (addr, captured, stub) = start_stub().await;
            let dir = tempfile::tempdir().expect("temp dir");
            let mut args = vec![
                "--question",
                "What is AI?",
                "--report-type",
                report_type,
                "--save-report",
            ];
            args.extend_from_slice(depth_args);
            let output = run_cli(dir.path(), &args, &format!("http://{addr}/v1")).await;
            assert!(output.status.success(), "{}", output.stderr);
            reports.push((
                std::fs::read(dir.path().join("What_is_AI_.md")).unwrap(),
                captured.lock().unwrap().len(),
            ));
            stub.abort();
        }
        assert_eq!(reports[0], reports[1]);
    }
}

#[tokio::test]
async fn non_streaming_run_saves_report_and_prints_nothing() {
    let (addr, captured, stub) = start_stub().await;
    let dir = tempfile::tempdir().expect("temp dir");
    let output = run_cli(
        dir.path(),
        &["--question", "What is AI?", "--save-report"],
        &format!("http://{addr}/v1"),
    )
    .await;

    assert!(
        output.status.success(),
        "exit {} stderr: {}",
        output.status,
        output.stderr
    );
    assert_eq!(output.stdout, "", "non-streaming stdout stays empty");
    assert_eq!(dir_entries(dir.path()), vec!["What_is_AI_.md".to_string()]);
    let saved = std::fs::read(dir.path().join("What_is_AI_.md")).expect("saved report");
    assert_eq!(saved, BASIC_REPORT.as_bytes());

    let captured = captured.lock().unwrap().clone();
    assert_stub_requests(&captured, &[REASONING_MODEL, REPORT_MODEL]);
    // Reasoning first (no stream key, system/user/assistant
    // roles), then the basic report completion.
    assert!(
        captured[0].body.get("stream").is_none(),
        "{}",
        captured[0].body
    );
    let roles: Vec<&str> = captured[0].body["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["system", "user", "assistant"]);
    assert!(
        captured[1].body.get("stream").is_none(),
        "{}",
        captured[1].body
    );
    assert!(captured[1].body.get("response_format").is_none());
    stub.abort();
}

#[tokio::test]
async fn streaming_run_prints_tokens_and_saves_report() {
    let (addr, captured, stub) = start_stub().await;
    let dir = tempfile::tempdir().expect("temp dir");
    let output = run_cli(
        dir.path(),
        &["--question", "What is AI?", "--stream", "--save-report"],
        &format!("http://{addr}/v1"),
    )
    .await;

    assert!(
        output.status.success(),
        "exit {} stderr: {}",
        output.status,
        output.stderr
    );
    // Reasoning deltas, the baseline report-stream line, then
    // report deltas — flushed as they arrive.
    assert_eq!(
        output.stdout,
        "reasoning answerGenerating basic report stream in generate_stream\n# CLI Report"
    );
    let saved = std::fs::read(dir.path().join("What_is_AI_.md")).expect("saved report");
    assert_eq!(saved, STREAM_REPORT.as_bytes());

    let captured = captured.lock().unwrap().clone();
    assert_stub_requests(&captured, &[REASONING_MODEL, REPORT_MODEL]);
    assert_eq!(captured[0].body["stream"], json!(true));
    assert_eq!(captured[0].body["stop"], json!(["<end_code>"]));
    assert_eq!(captured[1].body["stream"], json!(true));
    stub.abort();
}

#[tokio::test]
async fn advanced_run_saves_assembled_report() {
    let (addr, captured, stub) = start_stub().await;
    let dir = tempfile::tempdir().expect("temp dir");
    let output = run_cli(
        dir.path(),
        &[
            "--question",
            "What is AI?",
            "--report-type",
            "advanced",
            "--save-report",
        ],
        &format!("http://{addr}/v1"),
    )
    .await;

    assert!(
        output.status.success(),
        "exit {} stderr: {}",
        output.status,
        output.stderr
    );
    assert_eq!(output.stdout, "");
    let saved = std::fs::read_to_string(dir.path().join("What_is_AI_.md")).expect("saved report");
    assert_eq!(saved, ADVANCED_REPORT);

    let captured = captured.lock().unwrap().clone();
    assert_stub_requests(
        &captured,
        &[
            REASONING_MODEL,
            REPORT_MODEL,
            REPORT_MODEL,
            REPORT_MODEL,
            REPORT_MODEL,
        ],
    );
    assert_eq!(
        captured[1].body["response_format"]["json_schema"]["name"],
        json!("Subtopics")
    );
    let intro_user = captured[2].body["messages"][1]["content"].as_str().unwrap();
    assert!(
        intro_user.contains("report introduction on the topic"),
        "{intro_user}"
    );
    let alpha_user = captured[3].body["messages"][1]["content"].as_str().unwrap();
    assert!(alpha_user.contains("currently writing the report on the subtopic: Alpha."));
    assert!(alpha_user.contains(INTRO_TEXT), "{alpha_user}");
    let beta_user = captured[4].body["messages"][1]["content"].as_str().unwrap();
    assert!(beta_user.contains("currently writing the report on the subtopic: Beta."));
    assert!(
        beta_user.contains("INTRO_TEXT\n\nALPHA_TEXT"),
        "{beta_user}"
    );
    stub.abort();
}

#[tokio::test]
async fn without_save_report_no_file_is_written() {
    let (addr, _captured, stub) = start_stub().await;
    let dir = tempfile::tempdir().expect("temp dir");
    let output = run_cli(
        dir.path(),
        &["--question", "What is AI?"],
        &format!("http://{addr}/v1"),
    )
    .await;
    assert!(
        output.status.success(),
        "exit {} stderr: {}",
        output.status,
        output.stderr
    );
    assert_eq!(output.stdout, "");
    assert!(
        dir_entries(dir.path()).is_empty(),
        "no report file without --save-report"
    );
    stub.abort();
}

#[tokio::test]
async fn argument_errors_exit_two_and_help_exits_zero() {
    let dir = tempfile::tempdir().expect("temp dir");

    let missing = run_cli(dir.path(), &[], "http://127.0.0.1:9/v1").await;
    assert_eq!(missing.status.code(), Some(2), "stderr: {}", missing.stderr);
    assert!(missing.stderr.contains("--question"), "{}", missing.stderr);

    let bogus = run_cli(
        dir.path(),
        &["--question", "q", "--report-type", "bogus"],
        "http://127.0.0.1:9/v1",
    )
    .await;
    assert_eq!(bogus.status.code(), Some(2), "stderr: {}", bogus.stderr);
    assert!(bogus.stderr.contains("bogus"), "{}", bogus.stderr);

    let help = run_cli(dir.path(), &["--help"], "http://127.0.0.1:9/v1").await;
    assert_eq!(help.status.code(), Some(0), "stderr: {}", help.stderr);
    assert!(help.stdout.contains("AI Research Agent"), "{}", help.stdout);
    for flag in ["--question", "--save-report", "--stream", "--report-type"] {
        assert!(
            help.stdout.contains(flag),
            "help lists {flag}: {}",
            help.stdout
        );
    }
}
