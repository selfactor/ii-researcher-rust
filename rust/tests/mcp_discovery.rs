//! R81 focused tests for the MCP stdio binary (`ii-researcher-mcp`):
//! an MCP client initializes and lists the `II-Researcher` server with
//! one `search` tool, and stdout carries only MCP messages. The
//! `tools/call` research invocation is covered by R82/R91.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(15);

/// Minimal MCP stdio client: sends newline-delimited JSON-RPC and
/// reads one JSON message per stdout line.
struct McpClient {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<Option<String>>,
}

impl McpClient {
    fn spawn() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_ii-researcher-mcp"))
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
        self.send_raw(&message.to_string());
    }

    fn send_raw(&mut self, line: &str) {
        let stdin = self.stdin.as_mut().expect("stdin still open");
        writeln!(stdin, "{line}").expect("write to server stdin");
        stdin.flush().expect("flush server stdin");
    }

    /// Read the next stdout line; it must be a single JSON MCP message.
    fn recv(&self) -> Value {
        match self.lines.recv_timeout(TIMEOUT) {
            Ok(Some(line)) => serde_json::from_str(&line)
                .unwrap_or_else(|error| panic!("stdout line is not JSON ({error}): {line:?}")),
            Ok(None) => panic!("server stdout closed before a response arrived"),
            Err(RecvTimeoutError::Timeout) => panic!("timed out waiting for a response"),
            Err(RecvTimeoutError::Disconnected) => panic!("stdout reader thread died"),
        }
    }

    /// Close stdin, then assert stdout produced no further lines
    /// (only MCP messages were ever written) and the process exits 0.
    fn finish(mut self) {
        drop(self.stdin.take());
        match self.lines.recv_timeout(TIMEOUT) {
            Ok(Some(extra)) => panic!("unexpected extra stdout line: {extra:?}"),
            Ok(None) => {}
            Err(error) => panic!("waiting for server stdout to close: {error}"),
        }
        let status = self.child.wait().expect("wait for server exit");
        assert!(status.success(), "server exited with {status}");
    }
}

#[test]
fn initialize_and_tools_list_over_stdio() {
    let mut client = McpClient::spawn();

    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "mcp-discovery-test", "version": "0"}
        }
    }));
    let initialize = client.recv();
    assert_eq!(initialize["jsonrpc"], "2.0");
    assert_eq!(initialize["id"], 1);
    assert_eq!(initialize["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(initialize["result"]["serverInfo"]["name"], "II-Researcher");
    assert!(
        initialize["result"]["serverInfo"]["version"]
            .as_str()
            .is_some_and(|version| !version.is_empty()),
        "serverInfo carries a version: {initialize}"
    );
    assert_eq!(
        initialize["result"]["capabilities"]["tools"]["listChanged"],
        false
    );

    // Notifications must not be answered: the next line read below
    // has to be the tools/list response, not an initialized reply.
    client.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {}
    }));
    let list = client.recv();
    assert_eq!(list["id"], 2);
    let tools = list["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 1, "exactly one tool listed: {tools:?}");
    let tool = &tools[0];
    assert_eq!(tool["name"], "search");
    let description = tool["description"].as_str().expect("tool description");
    assert!(
        description.contains("comprehensive web research"),
        "description matches the Python search docstring: {description:?}"
    );
    assert_eq!(tool["inputSchema"]["type"], "object");
    assert_eq!(tool["inputSchema"]["required"], json!(["question"]));
    assert_eq!(
        tool["inputSchema"]["properties"]["question"]["type"],
        "string"
    );

    // A tools/call with a valid question gets a well-formed MCP text
    // result in this build; R82 replaces the placeholder payload with
    // the research report, which has the same content shape.
    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "search",
            "arguments": {"question": "What is MCP?"}
        }
    }));
    let call = client.recv();
    assert_eq!(call["id"], 3);
    let content = call["result"]["content"].as_array().expect("text content");
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["type"], "text");
    assert!(
        content[0]["text"]
            .as_str()
            .is_some_and(|text| !text.is_empty()),
        "tools/call returns text content: {call}"
    );

    // The server is still alive and preserves string ids on requests
    // sent after the calls above.
    client.send(&json!({
        "jsonrpc": "2.0",
        "id": "still-alive",
        "method": "ping",
        "params": {}
    }));
    let ping = client.recv();
    assert_eq!(ping["id"], "still-alive");
    assert_eq!(ping["result"], json!({}));

    client.finish();
}

#[test]
fn malformed_input_gets_parse_error_and_server_survives() {
    let mut client = McpClient::spawn();

    client.send_raw("this is not json");
    let parse_error = client.recv();
    assert_eq!(parse_error["id"], Value::Null);
    assert_eq!(parse_error["error"]["code"], -32700);

    // Blank lines are skipped without a response, and the next valid
    // request is still served.
    client.send_raw("");
    client.send(&json!({
        "jsonrpc": "2.0",
        "id": 9,
        "method": "ping",
        "params": {}
    }));
    let ping = client.recv();
    assert_eq!(ping["id"], 9);
    assert_eq!(ping["result"], json!({}));

    client.finish();
}
