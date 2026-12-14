//! Streaming model delta decode (R22).
//!
//! Ports the decode half of `generate_completion_stream` in
//! `ii_researcher/reasoning/clients/openai_client.py`: the Python
//! SDK turns the upstream SSE body into chunks and the client
//! yields `chunk.choices[0].delta.content` whenever it is truthy.
//! Over the shared HTTP transport that becomes two layers here:
//!
//! * [`SseDecoder`] — a pure incremental SSE decoder. Feed it
//!   arbitrary transport chunks with [`SseDecoder::push_bytes`];
//!   it buffers bytes until a line is complete, so events split
//!   across CRLF pairs, multi-byte UTF-8 sequences, and chunk
//!   boundaries decode exactly as unsplit bytes would. Events
//!   dispatch on the blank line (SSE framing, as the OpenAI SDK
//!   decoder does), multiple `data:` lines of one event join with
//!   a newline, comment and non-data lines are ignored, and the
//!   `[DONE]` sentinel ends the stream. [`SseDecoder::finish`]
//!   flushes a final event at EOF, including one whose last line
//!   has no terminator.
//! * [`DeltaStream`] — the async surface over a live response:
//!   [`stream_chat_deltas`] POSTs a body through
//!   [`ModelTransport`], checks the status, and returns a stream
//!   whose [`DeltaStream::next_delta`] yields each non-empty delta
//!   as soon as its event arrives, before the upstream closes.
//!   Reading the body uses `Response::chunk`, so no extra reqwest
//!   feature is needed; each chunk wait is bounded by the
//!   transport timeout.
//!
//! Empty deltas are skipped at both layers: payloads with no
//! choices, no delta, or missing/null/empty `delta.content` yield
//! nothing, mirroring Python's truthiness check. A payload that
//! is not JSON, or whose content is not text, surfaces through
//! [`ServiceError`] instead of being silently dropped.

use std::collections::VecDeque;
use std::time::Duration;

use serde_json::Value;

use super::transport::{ModelTransport, OPERATION};
use crate::error::{redact_credentials, ServiceError, REDACTED};

/// Context attached to stream decode failures.
pub const CONTEXT: &str = "model completion stream";

/// Maximum upstream text excerpt retained in an error message.
const MAX_EXCERPT: usize = 512;
/// The configured-key placeholder exempt from verbatim scrubbing.
const PLACEHOLDER_KEY: &str = "empty";

/// Decode one SSE `data` payload into a delta chunk.
///
/// `[DONE]` and empty payloads yield `Ok(None)`, as do valid
/// chunks with no usable text (no choices, no delta, or
/// missing/null/empty content). A JSON payload that carries a
/// top-level `error` surfaces as an upstream error; malformed
/// JSON or non-text content is a malformed-response error.
pub fn decode_delta_payload(payload: &str) -> Result<Option<String>, ServiceError> {
    let payload = payload.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return Ok(None);
    }
    let parsed: Value = serde_json::from_str(payload).map_err(|e| {
        ServiceError::malformed_response(CONTEXT, format!("stream payload is not valid JSON: {e}"))
    })?;
    let choices = parsed.get("choices");
    if choices.is_none() {
        if let Some(error) = parsed.get("error").filter(|v| !v.is_null()) {
            let detail = error
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| excerpt(&error.to_string()));
            return Err(ServiceError::upstream(
                Some("model".to_string()),
                None,
                format!("{OPERATION} streaming failed: {}", excerpt(&detail)),
            ));
        }
        return Ok(None);
    }
    let choices = choices.and_then(Value::as_array).ok_or_else(|| {
        ServiceError::malformed_response(CONTEXT, "stream payload choices is not an array")
    })?;
    let Some(choice) = choices.first() else {
        return Ok(None);
    };
    let Some(content) = choice
        .get("delta")
        .and_then(|delta| delta.get("content"))
        .filter(|content| !content.is_null())
    else {
        return Ok(None);
    };
    match content.as_str() {
        Some(text) if !text.is_empty() => Ok(Some(text.to_string())),
        Some(_) => Ok(None),
        None => Err(ServiceError::malformed_response(
            CONTEXT,
            "stream delta content is not text",
        )),
    }
}

/// Remove the configured credential from `text` when it appears
/// verbatim (mirrors the transport's scrub; the placeholder
/// default is exempt so ordinary words survive).
fn sanitize(text: &str, api_key: &str) -> String {
    if api_key.is_empty() || api_key == PLACEHOLDER_KEY {
        return redact_credentials(text);
    }
    redact_credentials(&text.replace(api_key, REDACTED))
}

/// Truncate `text` to [`MAX_EXCERPT`] bytes on a char boundary.
fn excerpt(text: &str) -> String {
    if text.len() <= MAX_EXCERPT {
        return text.to_string();
    }
    let mut end = MAX_EXCERPT;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

/// Scrub the verbatim configured key from an error's public text.
fn sanitize_error(error: ServiceError, api_key: &str) -> ServiceError {
    if api_key.is_empty() || api_key == PLACEHOLDER_KEY {
        return error;
    }
    let scrub = |text: &str| text.replace(api_key, REDACTED);
    match error {
        ServiceError::Config { key, message } => ServiceError::Config {
            key: key.map(|k| scrub(&k)),
            message: scrub(&message),
        },
        ServiceError::Input { message } => ServiceError::Input {
            message: scrub(&message),
        },
        ServiceError::Upstream {
            provider,
            status,
            message,
        } => ServiceError::Upstream {
            provider: provider.map(|p| scrub(&p)),
            status,
            message: scrub(&message),
        },
        ServiceError::Timeout { operation, message } => ServiceError::Timeout {
            operation: scrub(&operation),
            message: scrub(&message),
        },
        ServiceError::Cancelled { message } => ServiceError::Cancelled {
            message: scrub(&message),
        },
        ServiceError::MalformedResponse { context, message } => ServiceError::MalformedResponse {
            context: scrub(&context),
            message: scrub(&message),
        },
    }
}

/// Pure incremental Server-Sent Events decoder yielding delta text.
///
/// Feed transport chunks with [`SseDecoder::push_bytes`] (any split
/// is accepted, including inside a CRLF pair or a UTF-8 sequence)
/// and flush at EOF with [`SseDecoder::finish`]. Each returned item
/// is one non-empty delta, in wire order; empty deltas produce no
/// item. After the `[DONE]` sentinel, further input is ignored.
#[derive(Debug, Default)]
pub struct SseDecoder {
    buffer: Vec<u8>,
    data_lines: Vec<String>,
    done: bool,
    finished: bool,
}

impl SseDecoder {
    /// A new decoder with no buffered input.
    pub fn new() -> SseDecoder {
        SseDecoder::default()
    }

    /// Whether the `[DONE]` sentinel has been seen.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Feed one transport chunk; returns the deltas completed by it.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Vec<Result<String, ServiceError>> {
        let mut out = Vec::new();
        if self.done || self.finished {
            return out;
        }
        self.buffer.extend_from_slice(chunk);
        while let Some(line) = self.take_line(false) {
            self.process_line(&line, &mut out);
            if self.done {
                self.buffer.clear();
                self.data_lines.clear();
                break;
            }
        }
        out
    }

    /// Flush at EOF: completes a trailing unterminated line and
    /// dispatches a pending event that never got its blank line.
    pub fn finish(&mut self) -> Vec<Result<String, ServiceError>> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        self.finished = true;
        if self.done {
            self.buffer.clear();
            self.data_lines.clear();
            return out;
        }
        while let Some(line) = self.take_line(true) {
            self.process_line(&line, &mut out);
            if self.done {
                self.buffer.clear();
                self.data_lines.clear();
                return out;
            }
        }
        if !self.data_lines.is_empty() {
            let payload = std::mem::take(&mut self.data_lines).join("\n");
            self.dispatch(&payload, &mut out);
        }
        out
    }

    /// Take the next complete line without its terminator. A `\r`
    /// at the very end of the buffer waits for more input (it may
    /// be half of a split CRLF) unless `eof` is set.
    fn take_line(&mut self, eof: bool) -> Option<Vec<u8>> {
        let Some(pos) = self.buffer.iter().position(|b| *b == b'\n' || *b == b'\r') else {
            // No terminator buffered: at EOF the remainder is one
            // final unterminated line.
            if eof && !self.buffer.is_empty() {
                return Some(std::mem::take(&mut self.buffer));
            }
            return None;
        };
        match self.buffer[pos] {
            b'\n' => {
                let line: Vec<u8> = self.buffer.drain(..=pos).collect();
                Some(line[..pos].to_vec())
            }
            b'\r' => {
                if pos + 1 < self.buffer.len() {
                    let skip = if self.buffer[pos + 1] == b'\n' {
                        pos + 2
                    } else {
                        pos + 1
                    };
                    let line: Vec<u8> = self.buffer.drain(..skip).collect();
                    Some(line[..pos].to_vec())
                } else if eof {
                    let line: Vec<u8> = self.buffer.drain(..).collect();
                    Some(line[..pos].to_vec())
                } else {
                    None
                }
            }
            _ => unreachable!(),
        }
    }

    fn process_line(&mut self, line: &[u8], out: &mut Vec<Result<String, ServiceError>>) {
        let line = match String::from_utf8(line.to_vec()) {
            Ok(line) => line,
            Err(e) => {
                out.push(Err(ServiceError::malformed_response(
                    CONTEXT,
                    format!("stream line is not valid UTF-8: {e}"),
                )));
                return;
            }
        };
        if line.is_empty() {
            if !self.data_lines.is_empty() {
                let payload = std::mem::take(&mut self.data_lines).join("\n");
                self.dispatch(&payload, out);
            }
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line.as_str(), ""),
        };
        if field == "data" {
            self.data_lines.push(value.to_string());
        }
    }

    fn dispatch(&mut self, payload: &str, out: &mut Vec<Result<String, ServiceError>>) {
        if payload.trim() == "[DONE]" {
            self.done = true;
            return;
        }
        match decode_delta_payload(payload) {
            Ok(Some(delta)) => out.push(Ok(delta)),
            Ok(None) => {}
            Err(error) => out.push(Err(error)),
        }
    }
}

/// Async delta stream over a live chat-completions response.
///
/// Construct with [`stream_chat_deltas`], then pull deltas with
/// [`DeltaStream::next_delta`]. Each delta is yielded as soon as
/// its SSE event completes, without waiting for the upstream to
/// close; `None` ends the stream (after `[DONE]` or EOF). Dropping
/// the stream drops the response, closing the connection.
#[derive(Debug)]
pub struct DeltaStream {
    response: reqwest::Response,
    decoder: SseDecoder,
    pending: VecDeque<Result<String, ServiceError>>,
    timeout: Duration,
    api_key: String,
    eof: bool,
}

impl DeltaStream {
    fn new(response: reqwest::Response, timeout: Duration, api_key: &str) -> DeltaStream {
        DeltaStream {
            response,
            decoder: SseDecoder::new(),
            pending: VecDeque::new(),
            timeout,
            api_key: api_key.to_string(),
            eof: false,
        }
    }

    /// The next non-empty delta, or `None` at stream end.
    ///
    /// Transport failures, timeouts, and malformed payloads surface
    /// as `Some(Err(..))` through [`ServiceError`]; after an error
    /// the caller should stop consuming (the stream ends on the
    /// following call once buffered items drain, except that items
    /// already decoded from the same chunk are delivered first).
    pub async fn next_delta(&mut self) -> Option<Result<String, ServiceError>> {
        loop {
            if let Some(item) = self.pending.pop_front() {
                return Some(item);
            }
            if self.decoder.is_done() {
                return None;
            }
            if self.eof {
                // Buffer drained and EOF already flushed.
                self.pending.extend(self.decoder.finish());
                self.eof = false;
                if let Some(item) = self.pending.pop_front() {
                    return Some(item);
                }
                return None;
            }
            match tokio::time::timeout(self.timeout, self.response.chunk()).await {
                Err(_) => {
                    self.eof = true;
                    self.decoder.finish();
                    return Some(Err(self.timeout_error()));
                }
                Ok(Err(e)) => {
                    self.eof = true;
                    let status = self.response.status().as_u16();
                    return Some(Err(sanitize_error(
                        ServiceError::upstream(
                            Some("model".to_string()),
                            Some(status),
                            format!(
                                "{OPERATION} failed while streaming response: {}",
                                sanitize(&e.to_string(), &self.api_key)
                            ),
                        ),
                        &self.api_key,
                    )));
                }
                Ok(Ok(Some(bytes))) => {
                    for item in self.decoder.push_bytes(&bytes) {
                        self.pending
                            .push_back(item.map_err(|e| sanitize_error(e, &self.api_key)));
                    }
                }
                Ok(Ok(None)) => {
                    for item in self.decoder.finish() {
                        self.pending
                            .push_back(item.map_err(|e| sanitize_error(e, &self.api_key)));
                    }
                    self.eof = true;
                }
            }
        }
    }

    fn timeout_error(&self) -> ServiceError {
        let secs = self.timeout.as_secs_f64();
        let rendered = if secs.fract() == 0.0 {
            format!("{}", self.timeout.as_secs())
        } else {
            format!("{secs}")
        };
        ServiceError::timeout_with_message(
            OPERATION,
            format!("{OPERATION} timed out after {rendered}s while streaming response"),
        )
    }
}

/// POST `body` as a streaming chat completion through `transport`
/// and return the delta stream over its response.
///
/// A non-success status is read (bounded by the transport timeout)
/// and surfaced as [`ServiceError::Upstream`] with the status and a
/// truncated, redacted excerpt, matching the transport's normal
/// completion errors. Send failures surface from the transport the
/// same way.
pub async fn stream_chat_deltas(
    transport: &ModelTransport,
    body: &Value,
) -> Result<DeltaStream, ServiceError> {
    let response = transport.post_chat_completions_response(body).await?;
    let status = response.status();
    if !status.is_success() {
        let timeout = transport.config().timeout();
        let api_key = transport.config().api_key().to_string();
        let text = match tokio::time::timeout(timeout, response.text()).await {
            Ok(Ok(text)) => text,
            Ok(Err(e)) => {
                return Err(sanitize_error(
                    ServiceError::upstream(
                        Some("model".to_string()),
                        Some(status.as_u16()),
                        format!(
                            "{OPERATION} failed while reading response body: {}",
                            sanitize(&e.to_string(), &api_key)
                        ),
                    ),
                    &api_key,
                ))
            }
            Err(_) => {
                return Err(ServiceError::timeout_with_message(
                    OPERATION,
                    format!(
                        "{OPERATION} timed out after {}s while streaming response",
                        timeout.as_secs_f64()
                    ),
                ))
            }
        };
        return Err(sanitize_error(
            ServiceError::upstream(
                Some("model".to_string()),
                Some(status.as_u16()),
                format!(
                    "{OPERATION} failed with HTTP {}: {}",
                    status.as_u16(),
                    excerpt(&sanitize(&text, &api_key))
                ),
            ),
            &api_key,
        ));
    }
    Ok(DeltaStream::new(
        response,
        transport.config().timeout(),
        transport.config().api_key(),
    ))
}

#[cfg(test)]
mod tests {
    use super::super::transport::test_support::{http_response, serve_once};
    use super::*;
    use serde_json::json;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn delta_event(content: &str) -> String {
        format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":{}}}}}]}}",
            json!(content)
        )
    }

    fn collect(results: Vec<Result<String, ServiceError>>) -> Vec<String> {
        results.into_iter().map(|r| r.unwrap()).collect()
    }

    #[test]
    fn payload_decode_skips_empty_and_done_and_rejects_malformed() {
        assert_eq!(decode_delta_payload("").unwrap(), None);
        assert_eq!(decode_delta_payload("[DONE]").unwrap(), None);
        assert_eq!(
            decode_delta_payload("{\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}").unwrap(),
            Some("hi".to_string())
        );
        for skipped in [
            "{\"choices\":[]}",
            "{\"choices\":[{}]}",
            "{\"choices\":[{\"delta\":{}}]}",
            "{\"choices\":[{\"delta\":{\"content\":null}}]}",
            "{\"choices\":[{\"delta\":{\"content\":\"\"}}]}",
            "{\"usage\":{\"total_tokens\":3}}",
        ] {
            assert_eq!(decode_delta_payload(skipped).unwrap(), None, "{skipped}");
        }
        let error = decode_delta_payload("not json").unwrap_err();
        assert_eq!(error.kind(), "malformed_response");
        let error =
            decode_delta_payload("{\"choices\":[{\"delta\":{\"content\":7}}]}").unwrap_err();
        assert_eq!(error.kind(), "malformed_response");
        let error =
            decode_delta_payload("{\"error\":{\"message\":\"stream exploded\"}}").unwrap_err();
        assert_eq!(error.kind(), "upstream");
        assert!(error.public_message().contains("stream exploded"));
    }

    #[test]
    fn decoder_handles_crlf_events_and_skips_empty_deltas() {
        let wire = format!(
            ": comment\r\n{}\r\n\r\n{}\r\n\r\ndata: {{\"choices\":[{{\"delta\":{{\"content\":\"\"}}}}]}}\r\n\r\ndata: [DONE]\r\n\r\n{}\r\n\r\n",
            delta_event("Hello "),
            delta_event("world"),
            delta_event("late"),
        );
        let mut decoder = SseDecoder::new();
        let mut out = decoder.push_bytes(wire.as_bytes());
        out.extend(decoder.finish());
        assert_eq!(collect(out), vec!["Hello ", "world"]);
        assert!(decoder.is_done());
    }

    #[test]
    fn decoder_survives_byte_by_byte_splits_including_crlf_and_utf8() {
        // Content carries multi-byte UTF-8; feeding one byte at a
        // time splits CRLF pairs and UTF-8 sequences alike.
        let wire = format!(
            "{}\r\n\r\n{}\r\n\r\ndata: [DONE]\r\n\r\n",
            delta_event("héllo→ "),
            delta_event("wörld"),
        );
        let mut decoder = SseDecoder::new();
        let mut out = Vec::new();
        for byte in wire.as_bytes() {
            out.extend(decoder.push_bytes(&[*byte]));
        }
        out.extend(decoder.finish());
        assert_eq!(collect(out), vec!["héllo→ ", "wörld"]);
    }

    #[test]
    fn decoder_joins_multiline_data_and_flushes_at_eof() {
        let mut decoder = SseDecoder::new();
        // One JSON payload split across two data lines, event
        // closed by blank line; then a last event with no trailing
        // newline at all, flushed by finish().
        let first = "data: {\"choices\":[{\"delta\":\ndata: {\"content\":\"joined\"}}]}\n\n";
        assert_eq!(
            collect(decoder.push_bytes(first.as_bytes())),
            vec!["joined"]
        );
        let last = delta_event("tail");
        assert!(decoder.push_bytes(last.as_bytes()).is_empty());
        assert_eq!(collect(decoder.finish()), vec!["tail"]);
        // finish is idempotent.
        assert!(decoder.finish().is_empty());
    }

    #[test]
    fn decoder_surfaces_invalid_utf8_at_eof() {
        let mut decoder = SseDecoder::new();
        let mut wire = delta_event("ok").into_bytes();
        wire.extend_from_slice(b"\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"");
        wire.extend_from_slice(&[0xF0, 0x9F]);
        let out = decoder.push_bytes(&wire);
        let mut results = collect(out.into_iter().take(1).collect());
        assert_eq!(results, vec!["ok"]);
        results.clear();
        let tail = decoder.finish();
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0].as_ref().unwrap_err().kind(), "malformed_response");
    }

    #[test]
    fn decoder_reports_malformed_json_payload() {
        let mut decoder = SseDecoder::new();
        let out = decoder.push_bytes(b"data: not json\n\n");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].as_ref().unwrap_err().kind(), "malformed_response");
    }

    #[tokio::test]
    async fn stream_chat_deltas_yields_each_nonempty_delta_via_stub() {
        let sse = format!(
            "{}\n\n{}\n\ndata: [DONE]\n\n",
            delta_event("Test "),
            delta_event("stream")
        );
        let (addr, captured) = serve_once(http_response(200, &sse).to_vec(), Duration::ZERO).await;
        let transport = ModelTransport::from_parts(format!("http://{addr}"), "test-key").unwrap();
        let mut stream = stream_chat_deltas(&transport, &json!({"model": "r1", "stream": true}))
            .await
            .unwrap();
        let mut tokens = Vec::new();
        while let Some(delta) = stream.next_delta().await {
            tokens.push(delta.unwrap());
        }
        assert_eq!(tokens, vec!["Test ", "stream"]);
        let _ = captured.await.unwrap();
    }

    #[tokio::test]
    async fn stream_chat_deltas_non_success_status_is_upstream_error() {
        let (addr, captured) = serve_once(
            http_response(500, "{\"error\":\"boom test-key\"}"),
            Duration::ZERO,
        )
        .await;
        // Zero retries: the single-response stub cannot serve the
        // transport's production retries of a 500.
        let transport = ModelTransport::new(
            super::super::transport::TransportConfig::new(format!("http://{addr}"), "test-key")
                .with_max_retries(0),
        )
        .unwrap();
        let error = stream_chat_deltas(&transport, &json!({"model": "r1"}))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), "upstream");
        assert_eq!(error.to_public_json()["status"], json!(500));
        assert!(!error.public_message().contains("test-key"));
        let _ = captured.await.unwrap();
    }

    /// Loopback stub that sends headers plus the first SSE event,
    /// holds the connection open, then sends the rest. Returns the
    /// address and a handle yielding the captured request body.
    async fn serve_in_two_writes(
        first: Vec<u8>,
        rest: Vec<u8>,
        hold: Duration,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<String>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback stub");
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept stub request");
            // Read the request headers and body before replying.
            let mut buf: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
                let n = socket.read(&mut chunk).await.expect("read stub request");
                assert!(n > 0, "client closed before sending request");
                buf.extend_from_slice(&chunk[..n]);
            };
            let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
            let content_length: usize = head
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
                .and_then(|(_, value)| value.trim().parse().ok())
                .unwrap_or(0);
            while buf.len() - header_end < content_length {
                let n = socket.read(&mut chunk).await.expect("read stub body");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            let body = String::from_utf8_lossy(&buf[header_end..]).into_owned();
            socket.write_all(&first).await.expect("write first part");
            socket.flush().await.expect("flush first part");
            tokio::time::sleep(hold).await;
            let _ = socket.write_all(&rest).await;
            let _ = socket.flush().await;
            body
        });
        (addr, handle)
    }

    #[tokio::test]
    async fn stream_yields_first_delta_before_upstream_closes() {
        let first_event = format!("{}\r\n\r\n", delta_event("early "));
        let rest_body = format!("{}\r\n\r\ndata: [DONE]\r\n\r\n", delta_event("late"));
        let rest = rest_body.as_bytes().to_vec();
        let total = first_event.len() + rest.len();
        let headers = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {total}\r\nconnection: close\r\n\r\n"
        );
        let mut first = headers.into_bytes();
        first.extend_from_slice(first_event.as_bytes());
        let hold = Duration::from_millis(600);
        let (addr, captured) = serve_in_two_writes(first, rest, hold).await;
        let transport = ModelTransport::from_parts(format!("http://{addr}"), "test-key").unwrap();
        let mut stream = stream_chat_deltas(&transport, &json!({"model": "r1", "stream": true}))
            .await
            .unwrap();

        let started = std::time::Instant::now();
        let first_delta = stream.next_delta().await.unwrap().unwrap();
        let elapsed = started.elapsed();
        assert_eq!(first_delta, "early ");
        assert!(
            elapsed < hold,
            "first delta waited for upstream close: {elapsed:?} >= {hold:?}"
        );

        assert_eq!(stream.next_delta().await.unwrap().unwrap(), "late");
        assert!(stream.next_delta().await.is_none());
        let _ = captured.await.unwrap();
    }
}
