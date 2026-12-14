//! Stream event messages ported from `ii_researcher/utils/stream.py`.
//!
//! Every event serializes to the Python shape
//! `{"type": <str>, "data": <object>, "timestamp": <epoch seconds>}`,
//! where `timestamp` is a JSON number (seconds since the Unix epoch,
//! with fractional part), matching `datetime.now().timestamp()` /
//! `time.time()` in the Python baseline.

use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Event type emitted for each reasoning (model stream) token:
/// `data` is `{"reasoning": token}`.
pub const EVENT_REASONING: &str = "reasoning";
/// Event type emitted before a tool runs:
/// `data` is `{"name": tool_name, "arguments": {...}}`.
pub const EVENT_TOOL: &str = "tool";
/// Event type emitted with the cumulative report text while writing:
/// `data` is `{"final_report": <cumulative text>}`.
pub const EVENT_WRITING_REPORT: &str = "writing_report";
/// Terminal success event: `data` is `{"final_report": <report>}`.
pub const EVENT_COMPLETE: &str = "complete";
/// Terminal failure event: `data` is `{"message": <error message>}`.
pub const EVENT_ERROR: &str = "error";
/// Stream-closed event: `data` is `{"reason": "Connection closed"}`.
pub const EVENT_STREAM_CLOSED: &str = "stream_closed";

/// Seconds since the Unix epoch as a float, like Python `time.time()`.
pub fn epoch_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// One streaming event message. Port of the Python `EventMessage`
/// dataclass; `event_type` serializes under the key `"type"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EventMessage {
    #[serde(rename = "type")]
    pub event_type: String,
    pub data: Value,
    pub timestamp: f64,
}

impl EventMessage {
    /// Create an event of any type stamped with the current time.
    pub fn new(event_type: impl Into<String>, data: Value) -> Self {
        Self::with_timestamp(event_type, data, epoch_seconds())
    }

    /// Create an event with an explicit timestamp (fixed clocks in tests).
    pub fn with_timestamp(event_type: impl Into<String>, data: Value, timestamp: f64) -> Self {
        EventMessage {
            event_type: event_type.into(),
            data,
            timestamp,
        }
    }

    /// `reasoning` event carrying one streamed token.
    pub fn reasoning(token: impl Into<String>) -> Self {
        EventMessage::new(EVENT_REASONING, json!({ "reasoning": token.into() }))
    }

    /// `tool` event emitted before executing a tool.
    pub fn tool(name: impl Into<String>, arguments: Value) -> Self {
        EventMessage::new(
            EVENT_TOOL,
            json!({ "name": name.into(), "arguments": arguments }),
        )
    }

    /// `writing_report` event carrying the cumulative report text.
    pub fn writing_report(final_report: impl Into<String>) -> Self {
        EventMessage::new(
            EVENT_WRITING_REPORT,
            json!({ "final_report": final_report.into() }),
        )
    }

    /// Terminal `complete` event carrying the final report (any JSON value,
    /// mirroring the Python `Any` payload).
    pub fn complete(final_report: Value) -> Self {
        EventMessage::new(EVENT_COMPLETE, json!({ "final_report": final_report }))
    }

    /// Terminal `error` event carrying a human-readable message.
    pub fn error(message: impl Into<String>) -> Self {
        EventMessage::new(EVENT_ERROR, json!({ "message": message.into() }))
    }

    /// `stream_closed` event sent when the stream ends without completion.
    pub fn stream_closed() -> Self {
        EventMessage::new(
            EVENT_STREAM_CLOSED,
            json!({ "reason": "Connection closed" }),
        )
    }

    /// Serialize as one SSE frame: `data: {json}\n\n`, matching the
    /// Python `StreamManager.create_*_event` return values.
    pub fn to_sse(&self) -> String {
        let json = serde_json::to_string(self).expect("event serializes to JSON");
        format!("data: {json}\n\n")
    }
}

/// Port of the Python `StreamManager`: hands events to the consumer
/// through a channel and formats the terminal SSE frames.
///
/// `create_event_message` queues an [`EventMessage`] for the consumer;
/// the receiver end is drained with [`StreamManager::recv`] /
/// [`StreamManager::try_recv`]. If the receiver has been dropped, queued
/// events are silently discarded (the Python `asyncio.Queue.put` never
/// blocks or fails either).
pub struct StreamManager {
    sender: Sender<EventMessage>,
    receiver: Receiver<EventMessage>,
}

impl StreamManager {
    pub fn new() -> Self {
        let (sender, receiver) = std::sync::mpsc::channel();
        StreamManager { sender, receiver }
    }

    /// A cloneable handle for queueing events from another producer.
    pub fn sender(&self) -> Sender<EventMessage> {
        self.sender.clone()
    }

    /// Queue an event of the given type and data.
    pub fn create_event_message(&self, event_type: impl Into<String>, data: Value) {
        let event = EventMessage::new(event_type, data);
        let _ = self.sender.send(event);
    }

    /// Block until the next queued event arrives, or the channel closes.
    pub fn recv(&self) -> Result<EventMessage, std::sync::mpsc::RecvError> {
        self.receiver.recv()
    }

    /// Take the next queued event without blocking.
    pub fn try_recv(&self) -> Result<EventMessage, TryRecvError> {
        self.receiver.try_recv()
    }

    /// SSE frame for an `error` event.
    pub fn create_error_event(&self, error_message: impl Into<String>) -> String {
        EventMessage::error(error_message).to_sse()
    }

    /// SSE frame for a `complete` event.
    pub fn create_complete_event(&self, final_report: Value) -> String {
        EventMessage::complete(final_report).to_sse()
    }

    /// SSE frame for a `stream_closed` event.
    pub fn create_close_event(&self) -> String {
        EventMessage::stream_closed().to_sse()
    }
}

impl Default for StreamManager {
    fn default() -> Self {
        StreamManager::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_sse(frame: &str) -> Value {
        assert!(frame.starts_with("data: "), "frame: {frame:?}");
        assert!(frame.ends_with("\n\n"), "frame: {frame:?}");
        serde_json::from_str(frame.strip_prefix("data: ").unwrap().trim())
            .expect("SSE payload is JSON")
    }

    #[test]
    fn serializes_type_data_and_numeric_timestamp() {
        let event =
            EventMessage::with_timestamp("test_event", json!({ "key": "value" }), 1_700_000_000.25);
        let value = serde_json::to_value(&event).unwrap();
        assert_eq!(value["type"], "test_event");
        assert_eq!(value["data"], json!({ "key": "value" }));
        assert_eq!(value["timestamp"], json!(1_700_000_000.25));
        assert!(value["timestamp"].is_number());

        // Round-trip through the serialized form.
        let parsed: EventMessage = serde_json::from_value(value).expect("event deserializes");
        assert_eq!(parsed, event);
    }

    #[test]
    fn new_event_has_current_numeric_timestamp() {
        let before = epoch_seconds();
        let event = EventMessage::new("test_event", json!({ "key": "value" }));
        let after = epoch_seconds();
        assert_eq!(event.event_type, "test_event");
        assert_eq!(event.data, json!({ "key": "value" }));
        assert!(event.timestamp.is_finite());
        assert!((before..=after).contains(&event.timestamp));
    }

    #[test]
    fn reasoning_event() {
        let value = serde_json::to_value(EventMessage::reasoning("thinking...")).unwrap();
        assert_eq!(value["type"], "reasoning");
        assert_eq!(value["data"], json!({ "reasoning": "thinking..." }));
        assert!(value["timestamp"].is_number());
    }

    #[test]
    fn tool_event() {
        let arguments = json!({ "queries": ["rust deep research"] });
        let value =
            serde_json::to_value(EventMessage::tool("web_search", arguments.clone())).unwrap();
        assert_eq!(value["type"], "tool");
        assert_eq!(
            value["data"],
            json!({ "name": "web_search", "arguments": arguments })
        );
        assert!(value["timestamp"].is_number());
    }

    #[test]
    fn writing_report_event() {
        let value = serde_json::to_value(EventMessage::writing_report("# Report so far")).unwrap();
        assert_eq!(value["type"], "writing_report");
        assert_eq!(value["data"], json!({ "final_report": "# Report so far" }));
        assert!(value["timestamp"].is_number());
    }

    #[test]
    fn complete_event() {
        let value = serde_json::to_value(EventMessage::complete(json!("# Final report"))).unwrap();
        assert_eq!(value["type"], "complete");
        assert_eq!(value["data"], json!({ "final_report": "# Final report" }));
        assert!(value["timestamp"].is_number());

        // The Python payload is `Any`; a structured value passes through too.
        let value =
            serde_json::to_value(EventMessage::complete(json!({ "status": "completed" }))).unwrap();
        assert_eq!(value["type"], "complete");
        assert_eq!(
            value["data"]["final_report"],
            json!({ "status": "completed" })
        );
    }

    #[test]
    fn error_event() {
        let value = serde_json::to_value(EventMessage::error("Test error")).unwrap();
        assert_eq!(value["type"], "error");
        assert_eq!(value["data"], json!({ "message": "Test error" }));
        assert!(value["timestamp"].is_number());
    }

    #[test]
    fn stream_closed_event() {
        let value = serde_json::to_value(EventMessage::stream_closed()).unwrap();
        assert_eq!(value["type"], "stream_closed");
        assert_eq!(value["data"], json!({ "reason": "Connection closed" }));
        assert!(value["timestamp"].is_number());
    }

    #[test]
    fn stream_manager_queues_event_messages() {
        let manager = StreamManager::new();
        manager.create_event_message("test_event", json!({ "key": "value" }));
        let event = manager.try_recv().expect("queued event");
        assert_eq!(event.event_type, "test_event");
        assert_eq!(event.data, json!({ "key": "value" }));
        assert!(event.timestamp.is_finite());
    }

    #[test]
    fn stream_manager_terminal_sse_frames() {
        let manager = StreamManager::new();

        let error = parse_sse(&manager.create_error_event("Test error"));
        assert_eq!(error["type"], "error");
        assert_eq!(error["data"]["message"], "Test error");
        assert!(error["timestamp"].is_number());

        let complete = parse_sse(&manager.create_complete_event(json!({ "status": "completed" })));
        assert_eq!(complete["type"], "complete");
        assert_eq!(
            complete["data"]["final_report"],
            json!({ "status": "completed" })
        );
        assert!(complete["timestamp"].is_number());

        let closed = parse_sse(&manager.create_close_event());
        assert_eq!(closed["type"], "stream_closed");
        assert_eq!(closed["data"]["reason"], "Connection closed");
        assert!(closed["timestamp"].is_number());
    }
}
