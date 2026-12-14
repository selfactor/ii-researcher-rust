//! R82 executable end-to-end tests for the MCP `search` tool:
//! spawn `ii-researcher-mcp` against a loopback stub model and
//! drive it over stdio — one non-streaming advanced report per
//! call returned as MCP text, two independent sequential calls,
//! a `notifications/cancelled` mid-flight (no success response,
//! server stays responsive), and stdin EOF mid-flight (prompt
//! exit, no success). Discovery-only behavior stays in
//! `mcp_discovery.rs` (R81).

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(15);

/// Loopback OpenAI-compatible stub: reasoning model `r1`
/// answers a terminal marker echo, the outline request returns
/// two subtopics, intro/sections return canned text. Every
/// request body is recorded. With `delay_reasoning` set, the
/// reasoning response is held for 30s so tests can cancel or
/// close stdin mid-flight (the client drops the connection;
/// the sleeping stub thread writes to a dead socket later).
struct StubModel {
    addr: SocketAddr,
    bodies: Arc<Mutex<Vec<String>>>,
    delay_reasoning: Arc<AtomicBool>,
}

fn read_request(stream: &mut TcpStream) -> String {
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        let n = stream.read(&mut chunk).unwrap();
        assert!(n > 0, "stub client closed early");
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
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
        let n = stream.read(&mut chunk).unwrap();
        assert!(n > 0, "stub client closed mid-body");
        buf.extend_from_slice(&chunk[..n]);
    }
    String::from_utf8_lossy(&buf[header_end..header_end + content_length]).into_owned()
}

fn stub_content_for(body: &str) -> String {
    let value: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let marker = if body.contains("AlphaMarker") {
        "AlphaMarker"
    } else if body.contains("BetaMarker") {
        "BetaMarker"
    } else {
        "NoMarker"
    };
    if value.get("response_format").is_some() {
        json!({"subtopics": ["Alpha topic", "Beta topic"]}).to_string()
    } else if value["model"] == "r1" {
        format!("terminal answer {marker}")
    } else if value["messages"][0]["content"]
        .as_str()
        .unwrap_or("")
        .contains("report introduction")
    {
        format!("# Stub introduction {marker}")
    } else if value["messages"][0]["content"]
        .as_str()
        .unwrap_or("")
        .contains("detailed report on the subtopic")
    {
        "STUB-SECTION-TEXT".to_string()
    } else {
        "# Stub report".to_string()
    }
}

fn is_reasoning_request(body: &str) -> bool {
    serde_json::from_str::<Value>(body)
        .map(|value| value["model"] == "r1")
        .unwrap_or(false)
}

impl StubModel {
    fn start(delay_reasoning: bool) -> StubModel {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback stub");
        let addr = listener.local_addr().unwrap();
        let bodies = Arc::new(Mutex::new(Vec::new()));
        let delay = Arc::new(AtomicBool::new(delay_reasoning));
        let thread_bodies = bodies.clone();
        let thread_delay = delay.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let conn_bodies = thread_bodies.clone();
                let conn_delay = thread_delay.clone();
                std::thread::spawn(move || {
                    let body = read_request(&mut stream);
                    conn_bodies.lock().unwrap().push(body.clone());
                    if conn_delay.load(Ordering::SeqCst) && is_reasoning_request(&body) {
                        std::thread::sleep(Duration::from_secs(30));
                    }
                    let payload = json!({
                        "choices": [{
                            "message": {"content": stub_content_for(&body)},
                            "finish_reason": "stop"
                        }]
                    })
                    .to_string();
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    let _ = stream.write_all(response.as_bytes());
                });
            }
        });
        StubModel {
            addr,
            bodies,
            delay_reasoning: delay,
        }
    }

    fn request_count(&self) -> usize {
        self.bodies.lock().unwrap().len()
    }

    fn wait_for_requests(&self, count: usize) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.request_count() < count {
            assert!(Instant::now() < deadline, "stub saw too few requests");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

/// Minimal MCP stdio client for the spawned binary (same shape
/// as `mcp_discovery.rs`, plus deadline-window reads).
struct McpClient {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<Option<String>>,
}

impl McpClient {
    fn spawn(stub: &StubModel) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_ii-researcher-mcp"))
            .env("OPENAI_BASE_URL", format!("http://{}/v1", stub.addr))
            .env("OPENAI_API_KEY", "test-key")
            .env_remove("R_MODEL")
            .env_remove("R_REPORT_MODEL")
            .env_remove("R_TEMPERATURE")
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn ii-researcher-mcp");
        let stdout = child.stdout.take().expect("piped stdout");
        let stdin = child.stdin.take().expect("piped stdin");
        let (sender, receiver) = channel();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                let message = line.ok();
                if message.is_none() || sender.send(message).is_err() {
                    break;
                }
            }
            let _ = sender.send(None);
        });
        Self {
            child,
            stdin: Some(stdin),
            lines: receiver,
        }
    }

    fn send(&mut self, message: &Value) {
        let stdin = self.stdin.as_mut().expect("stdin still open");
        writeln!(stdin, "{message}").expect("write to server stdin");
        stdin.flush().expect("flush server stdin");
    }

    fn recv(&self) -> Value {
        self.recv_timeout(TIMEOUT).expect("a response line")
    }

    fn recv_timeout(&self, timeout: Duration) -> Option<Value> {
        match self.lines.recv_timeout(timeout) {
            Ok(Some(line)) => Some(
                serde_json::from_str(&line)
                    .unwrap_or_else(|e| panic!("stdout line is not JSON ({e}): {line:?}")),
            ),
            Ok(None) => panic!("server stdout closed before a response arrived"),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => panic!("stdout reader thread died"),
        }
    }

    /// Read until a response with `id` arrives or `timeout`
    /// passes; returns every message seen meanwhile.
    fn recv_until_id(&self, id: &Value, timeout: Duration) -> (Option<Value>, Vec<Value>) {
        let deadline = Instant::now() + timeout;
        let mut seen = Vec::new();
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return (None, seen);
            }
            match self.recv_timeout(remaining) {
                Some(message) => {
                    let found = message["id"] == *id;
                    seen.push(message);
                    if found {
                        return (seen.last().cloned(), seen);
                    }
                }
                None => return (None, seen),
            }
        }
    }

    fn initialize(&mut self) {
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "mcp-search-stdio-test", "version": "0"}
            }
        }));
        let initialize = self.recv();
        assert_eq!(initialize["result"]["serverInfo"]["name"], "II-Researcher");
        self.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    }

    fn call_search(&mut self, id: i64, question: &str) {
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {"name": "search", "arguments": {"question": question}}
        }));
    }

    /// Close stdin and wait for exit; returns any stdout lines
    /// that arrived after the last explicit read.
    fn finish(mut self, wait: Duration) -> Vec<Value> {
        drop(self.stdin.take());
        let deadline = Instant::now() + wait;
        let mut extra = Vec::new();
        loop {
            match self
                .lines
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            {
                Ok(Some(line)) => {
                    extra.push(serde_json::from_str(&line).expect("stdout line is JSON"))
                }
                Ok(None) => break,
                Err(error) => panic!("waiting for server stdout to close: {error}"),
            }
        }
        let status = self.child.wait().expect("wait for server exit");
        assert!(status.success(), "server exited with {status}");
        extra
    }
}

fn report_text(message: &Value) -> &str {
    message["result"]["content"][0]["text"]
        .as_str()
        .expect("MCP text content")
}

#[test]
fn search_runs_advanced_report_and_second_call_is_independent() {
    let stub = StubModel::start(false);
    let mut client = McpClient::spawn(&stub);
    client.initialize();

    client.call_search(10, "AlphaMarker question");
    let first = client.recv();
    assert_eq!(first["id"], 10);
    assert!(first.get("error").is_none(), "{first}");
    assert!(first["result"].get("isError").is_none(), "{first}");
    let text = report_text(&first);
    assert!(
        text.starts_with("# Stub introduction AlphaMarker"),
        "{text}"
    );
    assert_eq!(text.matches("STUB-SECTION-TEXT").count(), 2, "{text}");
    assert!(text.contains("## References"), "{text}");
    assert!(!text.contains("BetaMarker"), "{text}");

    client.call_search(11, "BetaMarker question");
    let second = client.recv();
    assert_eq!(second["id"], 11);
    let text = report_text(&second);
    assert!(text.starts_with("# Stub introduction BetaMarker"), "{text}");
    assert!(!text.contains("AlphaMarker"), "{text}");

    // Two full advanced runs: reasoning + outline + intro +
    // two subtopics each, none of them streaming.
    stub.wait_for_requests(10);
    let bodies = stub.bodies.lock().unwrap();
    assert_eq!(bodies.len(), 10);
    assert!(
        bodies.iter().all(|body| !body.contains("\"stream\":true")),
        "MCP runs are non-streaming: {bodies:#?}"
    );

    let extra = client.finish(TIMEOUT);
    assert!(extra.is_empty(), "no extra stdout lines: {extra:?}");
}

#[test]
fn cancelled_search_gets_no_success_and_server_stays_responsive() {
    let stub = StubModel::start(true);
    let mut client = McpClient::spawn(&stub);
    client.initialize();

    client.call_search(20, "SlowMarker question");
    stub.wait_for_requests(1);

    // Cancel mid-flight, then prove stdin is still being read:
    // the ping must be answered while the search is in flight.
    client.send(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/cancelled",
        "params": {"requestId": 20}
    }));
    client.send(&json!({"jsonrpc": "2.0", "id": 21, "method": "ping", "params": {}}));
    let (ping, seen) = client.recv_until_id(&json!(21), TIMEOUT);
    let ping = ping.expect("ping answered while search was in flight");
    assert_eq!(ping["result"], json!({}));
    assert!(
        !seen.iter().any(|m| m["id"] == 20),
        "cancelled call produced a response: {seen:?}"
    );

    // No success (or any response) for the cancelled id arrives
    // in the following window either.
    let (late, _) = client.recv_until_id(&json!(20), Duration::from_millis(1500));
    assert!(late.is_none(), "cancelled call must stay silent: {late:?}");

    stub.delay_reasoning.store(false, Ordering::SeqCst);
    let extra = client.finish(TIMEOUT);
    assert!(
        !extra.iter().any(|m| m["id"] == 20),
        "cancelled call answered at exit: {extra:?}"
    );
}

#[test]
fn eof_mid_search_exits_promptly_without_success() {
    let stub = StubModel::start(true);
    let mut client = McpClient::spawn(&stub);
    client.initialize();

    client.call_search(30, "SlowMarker question");
    stub.wait_for_requests(1);

    // EOF fires the in-flight token: the process exits promptly
    // and success for id 30 is suppressed.
    let started = Instant::now();
    let extra = client.finish(Duration::from_secs(10));
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "server did not exit promptly on EOF"
    );
    assert!(
        !extra.iter().any(|m| m["id"] == 30),
        "EOF-cancelled call answered: {extra:?}"
    );
}
