//! SSE framing, event ordering, and termination (R78, R79).
//!
//! Port of `stream_generator` and `handle_reasoning_event` in
//! `api.py`, with the framing of `StreamManager` in
//! `ii_researcher/utils/stream.py` (already carried by
//! [`EventMessage::to_sse`]):
//!
//! * Every frame is a default SSE `data:` message:
//!   `data: {json}\n\n` where the JSON is
//!   `{"type": ..., "data": ..., "timestamp": <epoch seconds>}`.
//! * Frames are yielded as the research run produces them, so a
//!   client can read the first event long before the run
//!   completes; nothing is buffered until the end.
//! * Ordering mirrors the Python generator: queued
//!   reasoning/tool/report events drain in production order, then
//!   a success sends exactly one `complete` event and closes
//!   (no `stream_closed` — the Python `finally` only emits that
//!   when the task failed or was cancelled); a failure emits one
//!   `error` event followed by one `stream_closed` event.
//! * Dropping the stream (client disconnect) cancels the run
//!   through its [`RunCancellation`] handle (R73): the in-flight
//!   model/tool/report future is dropped and no successful
//!   completion can be emitted afterwards.
//!
//! The producer runs against the injectable [`RunService`] from
//! R69–R73: tool and report events arrive through the run's
//! `stream_event` callback and reasoning/report tokens through
//! the token callback, both queueing frames onto one unbounded
//! channel (the Python `asyncio.Queue` never blocks either).

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use futures_core::Stream;
use serde_json::Value;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use crate::error::ServiceError;
use crate::events::EventMessage;
use crate::reasoning::agent::{RunRequest, RunService, StreamEventFn};
use crate::reasoning::stream::RunCancellation;

/// One SSE frame for `event`: a `data:` line carrying the JSON
/// event, terminated by a blank line (`data: {json}\n\n`).
pub fn frame_event(event: &EventMessage) -> String {
    event.to_sse()
}

/// The response body stream for one research run.
///
/// Polling yields one framed SSE message per item as soon as the
/// producer queues it. Terminal frames ride the same channel:
/// `complete` on success, `error` then `stream_closed` on
/// failure. Dropping the stream cancels the run.
pub struct ResearchStream {
    receiver: UnboundedReceiver<String>,
    cancellation: RunCancellation,
}

impl ResearchStream {
    /// This run's cancellation handle (shared with the producer).
    pub fn cancellation(&self) -> RunCancellation {
        self.cancellation.clone()
    }
}

impl Stream for ResearchStream {
    type Item = std::result::Result<String, ServiceError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.receiver.poll_recv(cx) {
            Poll::Ready(Some(frame)) => Poll::Ready(Some(Ok(frame))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for ResearchStream {
    /// Client disconnect (or any early drop): stop the producer.
    /// Cancelling a completed run is a no-op in effect.
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

/// Start one research run in a spawned producer task and return
/// its SSE stream. The run deadline is the service's (R73).
pub fn spawn_research_stream(service: RunService, question: String) -> ResearchStream {
    let (sender, receiver) = unbounded_channel::<String>();
    let cancellation = RunCancellation::new();
    let producer_cancellation = cancellation.clone();
    tokio::spawn(async move {
        produce(service, question, producer_cancellation, sender).await;
    });
    ResearchStream {
        receiver,
        cancellation,
    }
}

/// Queue one framed event; a disconnected client makes the send
/// fail, which is silently dropped (the run itself is cancelled
/// via the stream's `Drop`, R73).
fn queue(sender: &UnboundedSender<String>, event: EventMessage) {
    let _ = sender.send(frame_event(&event));
}

/// Producer body: run the agent, forwarding every event in
/// order, then exactly the Python terminal sequence.
async fn produce(
    service: RunService,
    question: String,
    cancellation: RunCancellation,
    sender: UnboundedSender<String>,
) {
    let event_sender = sender.clone();
    let stream_event: StreamEventFn = Arc::new(move |event_type: &str, data: Value| {
        queue(&event_sender, EventMessage::new(event_type, data));
    });
    let token_sender = sender.clone();
    let on_token = move |token: &str| {
        queue(&token_sender, EventMessage::reasoning(token.to_string()));
    };

    let request = RunRequest {
        stream_event: Some(stream_event),
        cancellation: cancellation.clone(),
        ..RunRequest::default()
    };
    let mut agent = match service.create_run(question, request) {
        Ok(agent) => agent,
        Err(error) => {
            queue(&sender, EventMessage::error(error.public_message()));
            queue(&sender, EventMessage::stream_closed());
            return;
        }
    };
    match agent.run(Some(&on_token), true).await {
        Ok(final_report) => {
            queue(&sender, EventMessage::complete(Value::String(final_report)));
        }
        Err(error) => {
            queue(&sender, EventMessage::error(error.public_message()));
            queue(&sender, EventMessage::stream_closed());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::runtime::RuntimeConfig;
    use crate::config::settings::AgentConfig;
    use crate::error::Result;
    use crate::events::EVENT_WRITING_REPORT;
    use crate::reasoning::agent::{
        FixedClock, ModelClient, ReportGenerator, ReportType, TurnSleeper,
    };
    use crate::reasoning::stream::{token_channel, TokenReceiver, TokenSender, RUN_OPERATION};
    use crate::reasoning::trace::Trace;
    use crate::tools::history::ToolHistory;
    use crate::tools::registry::ToolStreamEvent;
    use async_trait::async_trait;
    use serde_json::json;
    use std::future::poll_fn;
    use std::sync::Mutex;
    use std::time::Duration;

    struct NoopSleeper;
    #[async_trait]
    impl TurnSleeper for NoopSleeper {
        async fn sleep(&self, _duration: Duration) {}
    }

    enum ModelMode {
        Tokens(Vec<String>),
        Blocked,
        Failing(String),
    }

    struct FakeModel {
        mode: ModelMode,
        blocked_sender: Mutex<Option<TokenSender>>,
        cancellation: Mutex<Option<RunCancellation>>,
        stream_calls: std::sync::atomic::AtomicUsize,
    }

    impl FakeModel {
        fn new(mode: ModelMode) -> Arc<FakeModel> {
            Arc::new(FakeModel {
                mode,
                blocked_sender: Mutex::new(None),
                cancellation: Mutex::new(None),
                stream_calls: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        fn recorded_cancellation(&self) -> Option<RunCancellation> {
            self.cancellation.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl ModelClient for FakeModel {
        async fn complete(
            &self,
            _config: &AgentConfig,
            _trace: &mut Trace,
            _instructions: &str,
            _available_tools: &str,
            _current_date: &str,
            _cancellation: &RunCancellation,
        ) -> Result<String> {
            Ok("terminal answer".to_string())
        }

        async fn stream(
            &self,
            _config: &AgentConfig,
            _trace: &mut Trace,
            _instructions: &str,
            _available_tools: &str,
            _current_date: &str,
            cancellation: &RunCancellation,
        ) -> Result<TokenReceiver> {
            use std::sync::atomic::Ordering;
            self.stream_calls.fetch_add(1, Ordering::SeqCst);
            *self.cancellation.lock().unwrap() = Some(cancellation.clone());
            let (sender, receiver) = token_channel(16);
            match &self.mode {
                ModelMode::Tokens(tokens) => {
                    let tokens = tokens.clone();
                    tokio::spawn(async move {
                        for token in tokens {
                            if sender.send(Ok(token)).await.is_err() {
                                break;
                            }
                        }
                    });
                }
                ModelMode::Blocked => {
                    *self.blocked_sender.lock().unwrap() = Some(sender);
                }
                ModelMode::Failing(message) => {
                    let message = message.clone();
                    tokio::spawn(async move {
                        let _ = sender
                            .send(Err(ServiceError::upstream(None, Some(503), message)))
                            .await;
                    });
                }
            }
            Ok(receiver)
        }
    }

    struct FakeReporter {
        calls: std::sync::atomic::AtomicUsize,
    }

    impl FakeReporter {
        fn new() -> Arc<FakeReporter> {
            Arc::new(FakeReporter {
                calls: std::sync::atomic::AtomicUsize::new(0),
            })
        }
    }

    #[async_trait]
    impl ReportGenerator for FakeReporter {
        async fn generate(
            &self,
            _tool_history: &mut ToolHistory,
            _trace: &mut Trace,
            _report_type: ReportType,
            stream_event: Option<ToolStreamEvent<'_>>,
            _on_token: Option<crate::reasoning::stream::TokenCallback<'_>>,
            _cancellation: &RunCancellation,
        ) -> Result<String> {
            use std::sync::atomic::Ordering;
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(emit) = stream_event {
                emit(EVENT_WRITING_REPORT, json!({ "final_report": "# Report" }));
            }
            Ok("# Report".to_string())
        }

        async fn generate_stream(
            &self,
            tool_history: &mut ToolHistory,
            trace: &mut Trace,
            report_type: ReportType,
            stream_event: Option<ToolStreamEvent<'_>>,
            on_token: Option<crate::reasoning::stream::TokenCallback<'_>>,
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

    fn service(model: Arc<FakeModel>, reporter: Arc<FakeReporter>) -> RunService {
        RunService::new(model, reporter)
            .unwrap()
            .with_base_config(AgentConfig::default())
            .with_clock(Arc::new(FixedClock::new("Mon, 01 Jan 2024 00:00:00 GMT")))
            .with_sleeper(Arc::new(NoopSleeper))
            .with_inter_turn_delay(Duration::ZERO)
    }

    async fn next_frame(
        stream: &mut ResearchStream,
    ) -> Option<std::result::Result<String, ServiceError>> {
        poll_fn(|cx| Pin::new(&mut *stream).poll_next(cx)).await
    }

    async fn collect_frames(stream: &mut ResearchStream) -> Vec<String> {
        let mut frames = Vec::new();
        while let Some(item) = next_frame(stream).await {
            frames.push(item.expect("frames are never Err items"));
        }
        frames
    }

    fn parse_frames(frames: &[String]) -> Vec<Value> {
        frames
            .iter()
            .map(|frame| {
                assert!(frame.starts_with("data: "), "frame: {frame:?}");
                assert!(frame.ends_with("\n\n"), "frame: {frame:?}");
                let payload = frame.strip_prefix("data: ").unwrap().trim_end();
                let value: Value = serde_json::from_str(payload).expect("frame payload is JSON");
                assert!(value["timestamp"].is_number(), "timestamp: {value}");
                value
            })
            .collect()
    }

    fn frame_types(events: &[Value]) -> Vec<&str> {
        events
            .iter()
            .map(|event| event["type"].as_str().expect("type string"))
            .collect()
    }

    #[tokio::test]
    async fn success_drains_events_then_one_complete_and_closes() {
        let model = FakeModel::new(ModelMode::Tokens(vec![
            "think ".to_string(),
            "done".to_string(),
        ]));
        let reporter = FakeReporter::new();
        let stream = spawn_research_stream(
            service(model.clone(), reporter.clone()),
            "a question".to_string(),
        );
        let mut stream = stream;
        let frames = collect_frames(&mut stream).await;
        let events = parse_frames(&frames);
        assert_eq!(
            frame_types(&events),
            vec!["reasoning", "reasoning", "writing_report", "complete"]
        );
        assert_eq!(events[0]["data"], json!({ "reasoning": "think " }));
        assert_eq!(events[1]["data"], json!({ "reasoning": "done" }));
        assert_eq!(events[2]["data"], json!({ "final_report": "# Report" }));
        assert_eq!(events[3]["data"], json!({ "final_report": "# Report" }));
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "complete")
                .count(),
            1
        );
        assert!(
            !events.iter().any(|event| event["type"] == "stream_closed"),
            "success closes without stream_closed: {events:?}"
        );
        use std::sync::atomic::Ordering;
        assert_eq!(reporter.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn first_event_arrives_before_completion() {
        let model = FakeModel::new(ModelMode::Blocked);
        let reporter = FakeReporter::new();
        let mut stream = spawn_research_stream(
            service(model.clone(), reporter.clone()),
            "a question".to_string(),
        );
        // Wait until the run is inside the blocked model stream.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let sender = loop {
            if let Some(sender) = model.blocked_sender.lock().unwrap().take() {
                break sender;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "model never started"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        sender.send(Ok("early token".to_string())).await.unwrap();
        // The run has not completed (sender still open, reporter
        // untouched), yet the first frame is already readable.
        let first = tokio::time::timeout(Duration::from_secs(2), next_frame(&mut stream))
            .await
            .expect("first frame must arrive before completion")
            .expect("first frame present")
            .expect("frame is Ok");
        let events = parse_frames(&[first]);
        assert_eq!(frame_types(&events), vec!["reasoning"]);
        assert_eq!(events[0]["data"], json!({ "reasoning": "early token" }));
        use std::sync::atomic::Ordering;
        assert_eq!(reporter.calls.load(Ordering::SeqCst), 0);

        sender.send(Ok(" tail".to_string())).await.unwrap();
        drop(sender);
        let rest = collect_frames(&mut stream).await;
        let events = parse_frames(&rest);
        assert_eq!(
            frame_types(&events),
            vec!["reasoning", "writing_report", "complete"]
        );
    }

    #[tokio::test]
    async fn failure_emits_error_then_stream_closed() {
        let model = FakeModel::new(ModelMode::Failing("model exploded".to_string()));
        let reporter = FakeReporter::new();
        let mut stream = spawn_research_stream(service(model, reporter), "a question".to_string());
        let frames = collect_frames(&mut stream).await;
        let events = parse_frames(&frames);
        assert_eq!(frame_types(&events), vec!["error", "stream_closed"]);
        assert_eq!(events[0]["data"], json!({ "message": "model exploded" }));
        assert_eq!(events[1]["data"], json!({ "reason": "Connection closed" }));
    }

    #[tokio::test]
    async fn deadline_failure_emits_error_then_stream_closed() {
        let model = FakeModel::new(ModelMode::Blocked);
        let reporter = FakeReporter::new();
        let runtime = RuntimeConfig {
            search_process_timeout: 1,
            ..RuntimeConfig::default()
        };
        let svc = service(model, reporter).with_runtime_config(runtime);
        let mut stream = spawn_research_stream(svc, "a question".to_string());
        let frames = tokio::time::timeout(Duration::from_secs(5), collect_frames(&mut stream))
            .await
            .expect("deadline must end the run");
        let events = parse_frames(&frames);
        assert_eq!(frame_types(&events), vec!["error", "stream_closed"]);
        let message = events[0]["data"]["message"]
            .as_str()
            .expect("error message string");
        assert!(
            message.contains(RUN_OPERATION) && message.contains("timed out"),
            "deadline error message: {message}"
        );
    }

    #[tokio::test]
    async fn disconnect_cancels_the_producer() {
        let model = FakeModel::new(ModelMode::Blocked);
        let reporter = FakeReporter::new();
        let stream = spawn_research_stream(
            service(model.clone(), reporter.clone()),
            "a question".to_string(),
        );
        // Wait until the run holds the cancellation handle, then
        // drop the stream as a disconnected client would.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            if model.recorded_cancellation().is_some() {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "model never started"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        drop(stream);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            let handle = model.recorded_cancellation().expect("recorded handle");
            if handle.is_cancelled() {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "producer never cancelled"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        use std::sync::atomic::Ordering;
        assert_eq!(
            reporter.calls.load(Ordering::SeqCst),
            0,
            "no report after drop"
        );
    }

    #[tokio::test]
    async fn split_chunks_parse_to_the_same_events() {
        let model = FakeModel::new(ModelMode::Tokens(vec![
            "alpha ".to_string(),
            "beta".to_string(),
        ]));
        let reporter = FakeReporter::new();
        let mut stream = spawn_research_stream(service(model, reporter), "a question".to_string());
        let frames = collect_frames(&mut stream).await;
        let joined: String = frames.concat();
        let expected = parse_frames(&frames);

        // Feed the byte stream split at every possible point (and
        // byte-by-byte): a buffered SSE reader must extract the
        // same frames regardless of transport chunking.
        let bytes = joined.as_bytes();
        for split in 0..=bytes.len() {
            let mut events = Vec::new();
            let mut buffer = String::new();
            for chunk in [&bytes[..split], &bytes[split..]] {
                buffer.push_str(std::str::from_utf8(chunk).expect("utf8 chunk"));
                while let Some(end) = buffer.find("\n\n") {
                    let frame = buffer[..end + 2].to_string();
                    buffer.drain(..end + 2);
                    events.extend(parse_frames(&[frame]));
                }
            }
            assert!(buffer.is_empty(), "trailing partial frame at split {split}");
            assert_eq!(events, expected, "events differ at split {split}");
        }
        assert_eq!(
            frame_types(&expected),
            vec!["reasoning", "reasoning", "writing_report", "complete"]
        );
    }

    #[test]
    fn frame_event_is_default_data_message() {
        let event = EventMessage::with_timestamp(
            "reasoning",
            json!({ "reasoning": "tok" }),
            1_700_000_000.5,
        );
        let frame = frame_event(&event);
        assert!(frame.starts_with("data: "), "{frame:?}");
        assert!(frame.ends_with("\n\n"), "{frame:?}");
        // Exactly one data line: no embedded blank line in the JSON.
        assert_eq!(frame.matches('\n').count(), 2, "{frame:?}");
        let value: Value =
            serde_json::from_str(frame.strip_prefix("data: ").unwrap().trim()).unwrap();
        assert_eq!(value["type"], "reasoning");
        assert_eq!(value["data"], json!({ "reasoning": "tok" }));
        assert_eq!(value["timestamp"], json!(1_700_000_000.5));
    }
}
