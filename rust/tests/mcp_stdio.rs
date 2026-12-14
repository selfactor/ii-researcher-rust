//! R91 — MCP public entry point.
//!
//! Source: `mcp/server.py` (FastMCP `II-Researcher` with one
//! `search` tool). The test spawns the real `ii-researcher-mcp`
//! binary against a loopback model stub and drives it over
//! stdio as an MCP client would: `initialize`, a
//! `notifications/initialized` notification (which must get no
//! response), `tools/list`, and `tools/call` for `search`.
//! The call runs one non-streaming advanced research request
//! (R82) and the final report text is observed exactly.
//! Stdout purity is asserted throughout: every line the server
//! writes must parse as one JSON-RPC message.

use std::net::SocketAddr;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::{Child, ChildStdin, Command};
use tokio::task::JoinHandle;

const REASONING_MODEL: &str = "r1";
const REPORT_MODEL: &str = "gpt-4o";
const INTRO_TEXT: &str = "INTRO_TEXT";
const ALPHA_TEXT: &str = "ALPHA_TEXT";
const BETA_TEXT: &str = "BETA_TEXT";
const ADVANCED_REPORT: &str = "INTRO_TEXT\n\nALPHA_TEXT\n\nBETA_TEXT\n\n\n## References\n\n";
const TIMEOUT: Duration = Duration::from_secs(30);

// ---------------------------------------------------------------------------
// Loopback model stub (non-streaming advanced report routing)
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

fn route(body: &Value) -> String {
    let model = body["model"].as_str().unwrap_or("");
    let user = body["messages"][1]["content"].as_str().unwrap_or("");
    if body.get("response_format").is_some() {
        let content = json!({ "subtopics": ["Alpha", "Beta"] }).to_string();
        completion_response(&content)
    } else if model == REASONING_MODEL {
        completion_response("terminal reasoning answer")
    } else if user.contains("report introduction on the topic") {
        completion_response(INTRO_TEXT)
    } else if user.contains("currently writing the report on the subtopic: Alpha") {
        completion_response(ALPHA_TEXT)
    } else if user.contains("currently writing the report on the subtopic: Beta") {
        completion_response(BETA_TEXT)
    } else {
        completion_response("unexpected report prompt")
    }
}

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
            let response_body = route(&body);
            let response = format!(
                "HTTP/1.1 200 X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                response_body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
        }
    });
    (addr, captured, handle)
}

// ---------------------------------------------------------------------------
// MCP stdio client
// ---------------------------------------------------------------------------

struct McpClient {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<tokio::process::ChildStdout>,
}

impl McpClient {
    fn spawn(base_url: &str, workdir: &std::path::Path) -> McpClient {
        let mut child = Command::new(env!("CARGO_BIN_EXE_ii-researcher-mcp"))
            .current_dir(workdir)
            .env_clear()
            .env("OPENAI_BASE_URL", base_url)
            .env("OPENAI_API_KEY", "mcp-test-key")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn ii-researcher-mcp");
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = BufReader::new(child.stdout.take().expect("piped stdout"));
        McpClient {
            child,
            stdin: Some(stdin),
            stdout,
        }
    }

    async fn send(&mut self, message: &Value) {
        let stdin = self.stdin.as_mut().expect("stdin still open");
        stdin
            .write_all(format!("{message}\n").as_bytes())
            .await
            .expect("write to server stdin");
        stdin.flush().await.expect("flush server stdin");
    }

    /// Read the next stdout line; it must be exactly one JSON
    /// MCP message (stdout carries only MCP messages).
    async fn recv(&mut self) -> Value {
        let mut line = String::new();
        let read = tokio::time::timeout(TIMEOUT, self.stdout.read_line(&mut line))
            .await
            .expect("response arrives within the deadline")
            .expect("read server stdout");
        assert!(read > 0, "server stdout closed before a response arrived");
        serde_json::from_str(line.trim_end())
            .unwrap_or_else(|e| panic!("stdout line is not one JSON MCP message ({e}): {line:?}"))
    }

    /// Close stdin, then assert stdout produces no further
    /// lines and the process exits 0.
    async fn finish(mut self) {
        drop(self.stdin.take());
        let mut extra = String::new();
        let read = tokio::time::timeout(TIMEOUT, self.stdout.read_line(&mut extra))
            .await
            .expect("stdout closes after stdin closes")
            .expect("read server stdout");
        assert_eq!(
            read, 0,
            "unexpected extra stdout after the final response: {extra:?}"
        );
        let status = tokio::time::timeout(TIMEOUT, self.child.wait())
            .await
            .expect("server exits within the deadline")
            .expect("wait for server exit");
        assert!(status.success(), "server exited with {status}");
    }
}

fn rpc(method: &str, id: Value, params: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })
}

#[tokio::test]
async fn initialize_list_and_search_call_over_stdio() {
    let (addr, captured, stub) = start_stub().await;
    let dir = tempfile::tempdir().expect("temp dir");
    let mut client = McpClient::spawn(&format!("http://{addr}/v1"), dir.path());

    // initialize: negotiated version echoed, server identity.
    client
        .send(&rpc(
            "initialize",
            json!(1),
            json!({
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "mcp-stdio-test", "version": "0" }
            }),
        ))
        .await;
    let initialize = client.recv().await;
    assert_eq!(initialize["jsonrpc"], "2.0");
    assert_eq!(initialize["id"], 1);
    assert_eq!(initialize["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(initialize["result"]["serverInfo"]["name"], "II-Researcher");
    assert_eq!(
        initialize["result"]["serverInfo"]["version"],
        json!(env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(
        initialize["result"]["capabilities"]["tools"]["listChanged"],
        false
    );

    // The initialized notification must not be answered: the
    // next line read is the tools/list response (id 2).
    client
        .send(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
        .await;
    client.send(&rpc("tools/list", json!(2), json!({}))).await;
    let list = client.recv().await;
    assert_eq!(list["id"], 2);
    let tools = list["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 1, "exactly one tool: {tools:?}");
    assert_eq!(tools[0]["name"], "search");
    assert!(tools[0]["description"]
        .as_str()
        .is_some_and(|text| text.contains("comprehensive web research")));
    assert_eq!(tools[0]["inputSchema"]["required"], json!(["question"]));
    assert_eq!(
        tools[0]["inputSchema"]["properties"]["question"]["type"],
        "string"
    );

    // tools/call runs one advanced research request and
    // returns the final report as MCP text.
    client
        .send(&rpc(
            "tools/call",
            json!(3),
            json!({ "name": "search", "arguments": { "question": "What is Rust?" } }),
        ))
        .await;
    let call = client.recv().await;
    assert_eq!(call["id"], 3);
    let result = &call["result"];
    assert!(
        result.get("isError").is_none(),
        "no error flag on success: {result}"
    );
    let content = result["content"].as_array().expect("text content");
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["type"], "text");
    assert_eq!(content[0]["text"], json!(ADVANCED_REPORT));

    // A second, independent call runs its own research request
    // and returns the same assembled report from the stub.
    client
        .send(&rpc(
            "tools/call",
            json!(4),
            json!({ "name": "search", "arguments": { "question": "What is MCP?" } }),
        ))
        .await;
    let call2 = client.recv().await;
    assert_eq!(call2["id"], 4);
    assert_eq!(
        call2["result"]["content"][0]["text"],
        json!(ADVANCED_REPORT)
    );

    // The server is still alive afterwards.
    client.send(&rpc("ping", json!(5), json!({}))).await;
    let ping = client.recv().await;
    assert_eq!(ping["id"], 5);
    assert_eq!(ping["result"], json!({}));

    client.finish().await;

    // Stub-side: two independent advanced runs, five model
    // requests each, all authenticated loopback calls.
    let captured = captured.lock().unwrap().clone();
    assert_eq!(captured.len(), 10, "request count: {captured:?}");
    for (index, request) in captured.iter().enumerate() {
        assert_eq!(request.path, "/v1/chat/completions", "request {index}");
        assert_eq!(
            request.authorization.as_deref(),
            Some("Bearer mcp-test-key")
        );
        let expected = if index % 5 == 0 {
            REASONING_MODEL
        } else {
            REPORT_MODEL
        };
        assert_eq!(request.body["model"], json!(expected), "request {index}");
    }
    for run in 0..2 {
        let base = run * 5;
        let question = if run == 0 {
            "What is Rust?"
        } else {
            "What is MCP?"
        };
        assert_eq!(
            captured[base].body["messages"][1]["content"],
            json!(question)
        );
        assert!(
            captured[base].body.get("stream").is_none(),
            "MCP never streams"
        );
        assert_eq!(
            captured[base + 1].body["response_format"]["json_schema"]["name"],
            json!("Subtopics")
        );
        assert!(captured[base + 2].body["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("report introduction on the topic"));
        assert!(captured[base + 3].body["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("currently writing the report on the subtopic: Alpha."));
        assert!(captured[base + 3].body["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains(INTRO_TEXT));
        let beta_user = captured[base + 4].body["messages"][1]["content"]
            .as_str()
            .unwrap();
        assert!(beta_user.contains("currently writing the report on the subtopic: Beta."));
        assert!(
            beta_user.contains("INTRO_TEXT\n\nALPHA_TEXT"),
            "{beta_user}"
        );
    }
    stub.abort();
}
