//! II-Researcher MCP server over stdio (R81).
//!
//! Ports `mcp/server.py`: a FastMCP server named `II-Researcher` with one
//! `search` tool. This binary implements MCP initialization and tool
//! discovery (R81) and forwards valid `search` calls to the R82
//! handler in `ii_researcher::mcp::search`, which runs one
//! non-streaming advanced research request per call. Stdout
//! carries only newline-delimited JSON-RPC MCP messages, one per
//! line.
//!
//! Stdin is read continuously while searches run: each valid
//! `tools/call` gets its own cancellation token (registered by
//! request id), executes in a spawned task, and answers through
//! a single stdout writer whenever it finishes. A
//! `notifications/cancelled` naming an in-flight request fires
//! its token — the run's deadline/cancellation race (R73) drops
//! the model/tool/report work and no response is sent for that
//! request — and stdin EOF fires every in-flight token before
//! the process exits. Other messages (initialize, ping,
//! tools/list) are answered immediately, even mid-search.

use ii_researcher::mcp::search;
use ii_researcher::reasoning::agent::RunService;
use ii_researcher::reasoning::stream::RunCancellation;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

/// Server name from `FastMCP("II-Researcher")` in `mcp/server.py`.
const SERVER_NAME: &str = "II-Researcher";
/// Package version, mirroring the Python `__version__` in `pyproject.toml`.
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Newest MCP protocol version this server speaks.
const LATEST_PROTOCOL_VERSION: &str = "2025-06-18";
/// Protocol versions accepted during `initialize` negotiation.
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];
/// The single tool registered by `mcp/server.py`.
const TOOL_NAME: &str = "search";
/// Docstring of the Python `search` tool, which FastMCP uses as its
/// description.
const TOOL_DESCRIPTION: &str =
    "Performs comprehensive web research on the provided question using II-Researcher.\n\
    This tool is ideal for retrieving up-to-date information such as current events,\n\
    market data, biographical details, or specialized knowledge that requires\n\
    real-time sources.\n\
    \n\
    Args:\n\
    \x20   question: The research query or topic\n\
    \n\
    Returns:\n\
    \x20   A string containing the research results";

/// Echo a supported client-requested protocol version, otherwise fall
/// back to the newest version this server speaks.
fn negotiate_protocol_version(requested: Option<&str>) -> &str {
    match requested {
        Some(version) if SUPPORTED_PROTOCOL_VERSIONS.contains(&version) => version,
        _ => LATEST_PROTOCOL_VERSION,
    }
}

/// Tool definition advertised by `tools/list`, matching the Python
/// `search(question: str)` registration.
fn tool_definition() -> Value {
    json!({
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "title": "Question"
                }
            },
            "required": ["question"]
        }
    })
}

fn success_response(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn error_response(id: Value, code: i64, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

/// MCP `CallToolResult` carrying a text error, as FastMCP does for a
/// tool that raises.
fn tool_error_response(id: Value, text: String) -> Value {
    success_response(
        id,
        json!({
            "content": [{"type": "text", "text": text}],
            "isError": true
        }),
    )
}

/// Result of the `initialize` handshake.
fn initialize_result(params: &Value) -> Value {
    let requested = params.get("protocolVersion").and_then(Value::as_str);
    json!({
        "protocolVersion": negotiate_protocol_version(requested),
        "capabilities": {
            "tools": {"listChanged": false}
        },
        "serverInfo": {
            "name": SERVER_NAME,
            "version": SERVER_VERSION
        }
    })
}

/// Outcome of dispatching one incoming message. Pure and
/// synchronous: the reader loop acts on it without awaiting any
/// research work, so stdin keeps being read (and cancellations
/// keep arriving) while a search runs in its spawned task.
enum Dispatch {
    /// Answer this JSON-RPC response now.
    Respond(Value),
    /// Run the `search` tool for `question` under a fresh
    /// per-request cancellation token registered for `id`.
    Search { id: Value, question: String },
    /// `notifications/cancelled` for this request id: fire its
    /// token if a search is in flight under it.
    Cancel { request_id: Value },
    /// Notification with no action, or a client response: never
    /// answered.
    Drop,
}

/// Validate a `tools/call` request into a [`Dispatch`]. Argument
/// validation stays in the binary; a valid `search` call becom[es]
/// a [`Dispatch::Search`] for the R82 handler.
fn validate_tools_call(id: Value, params: &Value) -> Dispatch {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return Dispatch::Respond(error_response(id, -32602, "Missing tool name".to_string()));
    };
    if name != TOOL_NAME {
        return Dispatch::Respond(tool_error_response(id, format!("Unknown tool: {name}")));
    }
    let arguments = params.get("arguments").unwrap_or(&Value::Null);
    if !arguments.is_object() && !arguments.is_null() {
        return Dispatch::Respond(error_response(
            id,
            -32602,
            "Tool arguments must be an object".to_string(),
        ));
    }
    match arguments.get("question").and_then(Value::as_str) {
        Some(question) => Dispatch::Search {
            id,
            question: question.to_string(),
        },
        None => Dispatch::Respond(error_response(
            id,
            -32602,
            "Missing required argument: question (string)".to_string(),
        )),
    }
}

/// Dispatch one parsed JSON-RPC message without doing research
/// work. Discovery and validation behavior matches the R81
/// baseline exactly; see [`Dispatch`] for the concurrent shape.
fn dispatch_message(message: &Value) -> Dispatch {
    let Some(object) = message.as_object() else {
        return Dispatch::Respond(error_response(
            Value::Null,
            -32600,
            "Invalid Request: expected a JSON-RPC object".to_string(),
        ));
    };
    let Some(method) = object.get("method").and_then(Value::as_str) else {
        // A response from the client, or a malformed message with no
        // method. Answer only the malformed-with-id case.
        return match object.get("id") {
            Some(id) if !object.contains_key("result") && !object.contains_key("error") => {
                Dispatch::Respond(error_response(
                    id.clone(),
                    -32600,
                    "Invalid Request: missing method".to_string(),
                ))
            }
            _ => Dispatch::Drop,
        };
    };
    let params = object.get("params").cloned().unwrap_or(Value::Null);
    if method == "notifications/cancelled" {
        // Checked before the notification drop below: cancelling
        // a running search is the one notification with an effect.
        return match params.get("requestId").cloned() {
            Some(request_id) => Dispatch::Cancel { request_id },
            None => Dispatch::Drop,
        };
    }
    let Some(id) = object.get("id").cloned() else {
        // Notification: MCP forbids responding to these.
        return Dispatch::Drop;
    };
    match method {
        "initialize" => Dispatch::Respond(success_response(id, initialize_result(&params))),
        "ping" => Dispatch::Respond(success_response(id, json!({}))),
        "tools/list" => {
            Dispatch::Respond(success_response(id, json!({"tools": [tool_definition()]})))
        }
        "tools/call" => validate_tools_call(id, &params),
        "prompts/list" => Dispatch::Respond(success_response(id, json!({"prompts": []}))),
        "resources/list" => Dispatch::Respond(success_response(id, json!({"resources": []}))),
        "resources/templates/list" => {
            Dispatch::Respond(success_response(id, json!({"resourceTemplates": []})))
        }
        "logging/setLevel" => Dispatch::Respond(success_response(id, json!({}))),
        other => Dispatch::Respond(error_response(
            id,
            -32601,
            format!("Method not found: {other}"),
        )),
    }
}

/// Dispatch one stdio line. A malformed line yields a JSON-RPC
/// parse error response so stdout stays valid MCP messages and
/// later lines are still served.
fn dispatch_line(line: &str) -> Dispatch {
    match serde_json::from_str::<Value>(line) {
        Ok(message) => dispatch_message(&message),
        Err(_) => Dispatch::Respond(error_response(
            Value::Null,
            -32700,
            "Parse error".to_string(),
        )),
    }
}

/// Encode one response value as a single stdout line.
fn encode_response(response: &Value) -> Option<String> {
    serde_json::to_string(response).ok()
}

/// In-flight search tokens by request id (JSON text of the id,
/// so string and numeric ids stay distinct). The reader loop
/// registers each call's token when the call is spawned and
/// unregisters it when the task finishes; `notifications/
/// cancelled` and stdin EOF fire tokens out of this map.
type InFlight = Arc<Mutex<HashMap<String, RunCancellation>>>;

fn register_request(in_flight: &InFlight, id: &Value, token: RunCancellation) {
    in_flight.lock().unwrap().insert(id.to_string(), token);
}

/// Fire the token for `request_id`, if a search is in flight
/// under it. Returns whether a token was found.
fn cancel_request(in_flight: &InFlight, request_id: &Value) -> bool {
    match in_flight.lock().unwrap().get(&request_id.to_string()) {
        Some(token) => {
            token.cancel();
            true
        }
        None => false,
    }
}

fn unregister_request(in_flight: &InFlight, id: &Value) {
    in_flight.lock().unwrap().remove(&id.to_string());
}

/// Fire every in-flight token (stdin EOF or read failure).
fn cancel_all_requests(in_flight: &InFlight) {
    for token in in_flight.lock().unwrap().values() {
        token.cancel();
    }
}

/// One spawned `search` execution: run the R82 handler under its
/// token and enqueue the JSON-RPC response — unless the request
/// was cancelled, in which case nothing is sent for it at all
/// (no success, and no error text either: the client has told
/// us it no longer wants this response). The cancellation check
/// inside `execute_search_call` and the enqueue here happen with
/// no await between them, so on this runtime a cancellation
/// processed by the reader loop cannot slip between them.
async fn run_search_call(
    service: Option<RunService>,
    startup_error: Option<String>,
    id: Value,
    question: String,
    token: RunCancellation,
    in_flight: InFlight,
    out: mpsc::UnboundedSender<String>,
) {
    let result = search::execute_search_call(
        service.as_ref(),
        startup_error.as_deref(),
        &question,
        &token,
    )
    .await;
    unregister_request(&in_flight, &id);
    if let Some(result) = result {
        let response = success_response(id, result);
        match encode_response(&response) {
            Some(line) => {
                let _ = out.send(line);
            }
            None => {
                eprintln!("ii-researcher-mcp: failed to encode response");
            }
        }
    }
}

/// The single stdout writer: drains the response queue in
/// enqueue order, one newline-terminated JSON-RPC message per
/// line. Returns false on the first write/flush failure.
async fn write_stdout(mut lines: mpsc::UnboundedReceiver<String>) -> bool {
    let mut stdout = tokio::io::stdout();
    while let Some(mut line) = lines.recv().await {
        line.push('\n');
        if stdout.write_all(line.as_bytes()).await.is_err() || stdout.flush().await.is_err() {
            eprintln!("ii-researcher-mcp: failed to write stdout");
            return false;
        }
    }
    true
}

/// Serve newline-delimited JSON-RPC on stdio until stdin closes.
/// Nothing but MCP messages is written to stdout; diagnostics, if
/// any, go to stderr. Python loads `.env` at import time
/// (`load_dotenv()`, existing environment wins) before any config
/// is read; the production search service is built the same way
/// here. If it cannot be built, discovery keeps working and a
/// valid `search` call returns the startup failure as error text.
///
/// The reader loop never awaits research work: valid searches
/// run in spawned tasks under per-request cancellation tokens,
/// so `notifications/cancelled` and EOF are observed mid-flight.
/// On EOF (or a read failure) every in-flight token fires, the
/// tasks are awaited (their runs return the typed cancellation
/// error and send nothing), and the process exits.
#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    let _ = dotenvy::dotenv();
    let (service, startup_error) = match search::production_service() {
        Ok(service) => (Some(service), None),
        Err(error) => {
            let message = error.public_message();
            eprintln!("ii-researcher-mcp: search service unavailable: {message}");
            (None, Some(message))
        }
    };
    let (out_tx, out_rx) = mpsc::unbounded_channel::<String>();
    let writer = tokio::spawn(write_stdout(out_rx));
    let in_flight: InFlight = Arc::new(Mutex::new(HashMap::new()));
    let mut handles = Vec::new();
    let mut read_failed = false;
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    loop {
        let line = match lines.next_line().await {
            Ok(Some(line)) => line,
            Ok(None) => break,
            Err(error) => {
                eprintln!("ii-researcher-mcp: failed to read stdin: {error}");
                read_failed = true;
                break;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        match dispatch_line(&line) {
            Dispatch::Respond(response) => match encode_response(&response) {
                Some(encoded) => {
                    let _ = out_tx.send(encoded);
                }
                None => {
                    eprintln!("ii-researcher-mcp: failed to encode response");
                }
            },
            Dispatch::Drop => {}
            Dispatch::Cancel { request_id } => {
                cancel_request(&in_flight, &request_id);
            }
            Dispatch::Search { id, question } => {
                let token = RunCancellation::new();
                register_request(&in_flight, &id, token.clone());
                handles.push(tokio::spawn(run_search_call(
                    service.clone(),
                    startup_error.clone(),
                    id,
                    question,
                    token,
                    in_flight.clone(),
                    out_tx.clone(),
                )));
            }
        }
    }
    // EOF (or read failure): no client remains to receive
    // results, so cancel every in-flight search and suppress
    // their responses, then drain the writer.
    cancel_all_requests(&in_flight);
    for handle in handles {
        let _ = handle.await;
    }
    drop(out_tx);
    let writer_ok = writer.await.unwrap_or(false);
    if read_failed || !writer_ok {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rpc(method: &str, id: Value, params: Value) -> Value {
        json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
    }

    fn respond(dispatch: Dispatch) -> Value {
        match dispatch {
            Dispatch::Respond(response) => response,
            _ => panic!("expected an immediate response dispatch"),
        }
    }

    #[test]
    fn negotiates_supported_protocol_versions() {
        assert_eq!(negotiate_protocol_version(Some("2024-11-05")), "2024-11-05");
        assert_eq!(negotiate_protocol_version(Some("2025-03-26")), "2025-03-26");
        assert_eq!(
            negotiate_protocol_version(Some("1999-01-01")),
            LATEST_PROTOCOL_VERSION
        );
        assert_eq!(negotiate_protocol_version(None), LATEST_PROTOCOL_VERSION);
    }

    #[test]
    fn initialize_lists_ii_researcher_server() {
        let response = respond(dispatch_message(&rpc(
            "initialize",
            json!(1),
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "0"}
            }),
        )));
        assert_eq!(response["id"], json!(1));
        assert_eq!(response["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(response["result"]["serverInfo"]["name"], SERVER_NAME);
        assert_eq!(
            response["result"]["serverInfo"]["version"],
            env!("CARGO_PKG_VERSION")
        );
        assert_eq!(
            response["result"]["capabilities"]["tools"]["listChanged"],
            false
        );
    }

    #[test]
    fn tools_list_has_one_search_tool_with_required_question() {
        let response = respond(dispatch_message(&rpc(
            "tools/list",
            json!("list-1"),
            json!({}),
        )));
        assert_eq!(response["id"], json!("list-1"));
        let tools = response["result"]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 1);
        let tool = &tools[0];
        assert_eq!(tool["name"], "search");
        assert!(
            tool["description"]
                .as_str()
                .is_some_and(|text| text.contains("comprehensive web research")),
            "description names the Python tool docstring: {tool}"
        );
        assert_eq!(tool["inputSchema"]["type"], "object");
        assert_eq!(tool["inputSchema"]["required"], json!(["question"]));
        assert_eq!(
            tool["inputSchema"]["properties"]["question"]["type"],
            "string"
        );
    }

    #[test]
    fn notifications_get_no_response() {
        let notification = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
        assert!(matches!(dispatch_message(&notification), Dispatch::Drop));
    }

    #[test]
    fn cancelled_notification_dispatches_to_its_request_id() {
        let cancelled = json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 9}
        });
        match dispatch_message(&cancelled) {
            Dispatch::Cancel { request_id } => assert_eq!(request_id, json!(9)),
            _ => panic!("cancelled notification must dispatch Cancel"),
        }

        let string_id = json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": "req-9"}
        });
        match dispatch_message(&string_id) {
            Dispatch::Cancel { request_id } => assert_eq!(request_id, json!("req-9")),
            _ => panic!("cancelled notification must dispatch Cancel"),
        }

        // No requestId: nothing to cancel, still no response.
        let bare = json!({"jsonrpc": "2.0", "method": "notifications/cancelled"});
        assert!(matches!(dispatch_message(&bare), Dispatch::Drop));
    }

    #[test]
    fn in_flight_registry_fires_only_the_named_token() {
        let in_flight: InFlight = Arc::new(Mutex::new(HashMap::new()));
        let token_a = RunCancellation::new();
        let token_b = RunCancellation::new();
        register_request(&in_flight, &json!(9), token_a.clone());
        register_request(&in_flight, &json!("ten"), token_b.clone());

        assert!(cancel_request(&in_flight, &json!(9)));
        assert!(token_a.is_cancelled());
        assert!(!token_b.is_cancelled(), "other requests stay running");
        assert!(
            !cancel_request(&in_flight, &json!(404)),
            "unknown id is a no-op"
        );

        unregister_request(&in_flight, &json!(9));
        assert!(
            !cancel_request(&in_flight, &json!(9)),
            "completed id is gone"
        );

        cancel_all_requests(&in_flight);
        assert!(token_b.is_cancelled(), "EOF-style cancel fires the rest");
    }

    #[test]
    fn malformed_line_is_a_parse_error_and_unknown_method_not_found() {
        let parse_error = respond(dispatch_line("not json"));
        assert_eq!(parse_error["id"], Value::Null);
        assert_eq!(parse_error["error"]["code"], -32700);

        let unknown = respond(dispatch_message(&rpc("nope/nope", json!(7), json!({}))));
        assert_eq!(unknown["error"]["code"], -32601);
    }

    #[test]
    fn tools_call_validates_question_before_dispatching_search() {
        // Missing question is a JSON-RPC invalid-params error and
        // never reaches the research handler.
        let missing = respond(dispatch_message(&rpc(
            "tools/call",
            json!(3),
            json!({"name": "search", "arguments": {}}),
        )));
        assert_eq!(missing["error"]["code"], -32602);

        // Unknown tool is MCP error text, as before.
        let unknown = respond(dispatch_message(&rpc(
            "tools/call",
            json!(5),
            json!({"name": "nope", "arguments": {"question": "q"}}),
        )));
        assert_eq!(
            unknown["result"]["content"][0]["text"],
            "Unknown tool: nope"
        );
        assert_eq!(unknown["result"]["isError"], true);

        // A valid call dispatches to a spawned search carrying its
        // id and question; the R82 handler's success, provider
        // error, and cancellation suppression are covered in
        // `ii_researcher::mcp::search` tests.
        match dispatch_message(&rpc(
            "tools/call",
            json!(4),
            json!({"name": "search", "arguments": {"question": "What is MCP?"}}),
        )) {
            Dispatch::Search { id, question } => {
                assert_eq!(id, json!(4));
                assert_eq!(question, "What is MCP?");
            }
            _ => panic!("valid search call must dispatch Search"),
        }
    }
}
