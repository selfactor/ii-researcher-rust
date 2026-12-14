//! Reasoning-token stream accumulation (R70) and the run
//! cancellation token (R73).
//!
//! Port of `ReasoningAgent.process_stream` in
//! `ii_researcher/reasoning/agent.py`:
//!
//! * Every received token is appended to the accumulated content
//!   and forwarded to the token callback exactly once, in order,
//!   before any stop check runs (the Python order).
//! * After forwarding each token, the accumulated content is
//!   checked for each configured stop sequence; the first match
//!   ends the stream immediately. Because the check runs against
//!   the whole accumulated content, a stop marker split across
//!   chunks (for example `"<end_"` then `"code>"`) still stops it.
//! * A timeout or cancellation while waiting for the next token
//!   ends the stream with the partial content preserved, as the
//!   Python `except (TimeoutError, CancelledError)` path does.
//!   The termination reason is explicit here so the agent loop
//!   (R73) can turn timeout/cancellation into a failed run instead
//!   of treating partial content as a completed answer.
//! * An upstream token error ends the stream as
//!   [`StreamTermination::Upstream`]; Python raised it out of
//!   `process_stream`, which the Rust port surfaces here.
//!
//! Token sources are [`TokenSource`]s; the model-client seam in
//! [`crate::reasoning::agent`] produces the channel-backed source
//! ([`TokenReceiver`]). Cancellation is a cloneable
//! [`RunCancellation`] handle: the HTTP layer cancels it on client
//! disconnect (Python `api.py` cancels the search task), and every
//! await point in the run races against it so cancelling drops the
//! in-flight model, tool, report, or subprocess future.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::{mpsc, Notify};

use crate::error::ServiceError;

/// Operation name attached to run-deadline timeouts.
pub const RUN_OPERATION: &str = "research run";

/// Synchronous token callback: receives each streamed token once,
/// in order, exactly as Python's `callback(token)` receives it.
pub type TokenCallback<'a> = &'a (dyn Fn(&str) + Send + Sync);

/// Channel of streamed model tokens: `Ok(token)` per delta, one
/// terminal `Err` for an upstream failure, then the channel closes.
pub type TokenReceiver = mpsc::Receiver<Result<String, ServiceError>>;

/// Sending end of a [`TokenReceiver`].
pub type TokenSender = mpsc::Sender<Result<String, ServiceError>>;

/// Create a token channel with the given capacity.
pub fn token_channel(capacity: usize) -> (TokenSender, TokenReceiver) {
    mpsc::channel(capacity)
}

/// A source of streamed tokens pulled one at a time.
#[async_trait]
pub trait TokenSource: Send {
    /// The next token, an upstream error, or `None` at end of stream.
    async fn next_token(&mut self) -> Option<Result<String, ServiceError>>;
}

#[async_trait]
impl TokenSource for TokenReceiver {
    async fn next_token(&mut self) -> Option<Result<String, ServiceError>> {
        self.recv().await
    }
}

#[async_trait]
impl TokenSource for mpsc::Receiver<String> {
    async fn next_token(&mut self) -> Option<Result<String, ServiceError>> {
        self.recv().await.map(Ok)
    }
}

/// Cloneable cancellation handle for one run.
///
/// Cancelling is idempotent and wakes every waiter immediately.
/// Clones share one flag, so a disconnect handler holding a clone
/// cancels the run holding the original (and vice versa).
#[derive(Clone, Debug)]
pub struct RunCancellation {
    cancelled: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl RunCancellation {
    /// A fresh, not-yet-cancelled handle.
    pub fn new() -> RunCancellation {
        RunCancellation {
            cancelled: Arc::new(AtomicBool::new(false)),
            notify: Arc::new(Notify::new()),
        }
    }

    /// Cancel the run. Wakes all current and future waiters.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Wait until cancellation is requested. Returns immediately
    /// when already cancelled.
    pub async fn cancelled(&self) {
        loop {
            if self.is_cancelled() {
                return;
            }
            let notified = self.notify.notified();
            tokio::pin!(notified);
            // Register interest before re-checking the flag so a
            // cancel racing this wait cannot be lost.
            if notified.as_mut().enable() || self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

impl Default for RunCancellation {
    fn default() -> Self {
        RunCancellation::new()
    }
}

/// How a token stream ended.
#[derive(Debug)]
pub enum StreamTermination {
    /// The source ended without a stop marker.
    EndOfStream,
    /// Accumulated content contained this stop sequence.
    StopMarker(String),
    /// The run deadline elapsed while waiting for a token.
    Timeout,
    /// The run was cancelled while waiting for a token.
    Cancelled,
    /// The source reported an upstream failure.
    Upstream(ServiceError),
}

impl StreamTermination {
    /// The typed error for a failed termination, or `None` when the
    /// stream ended normally (end of stream or stop marker).
    pub fn into_error(self) -> Option<ServiceError> {
        match self {
            StreamTermination::Timeout => Some(ServiceError::timeout_with_message(
                RUN_OPERATION,
                "research run timed out while waiting for the model stream",
            )),
            StreamTermination::Cancelled => Some(ServiceError::cancelled()),
            StreamTermination::Upstream(error) => Some(error),
            StreamTermination::EndOfStream | StreamTermination::StopMarker(_) => None,
        }
    }
}

/// The outcome of [`process_stream`]: accumulated content plus the
/// reason the stream ended. Partial content is preserved on
/// timeout and cancellation, matching Python.
#[derive(Debug)]
pub struct StreamProcessing {
    /// Every token received, in order, concatenated.
    pub content: String,
    /// Why the stream ended.
    pub termination: StreamTermination,
}

impl StreamProcessing {
    /// The accumulated content when the stream ended normally;
    /// the typed failure otherwise.
    pub fn into_result(self) -> Result<String, ServiceError> {
        match self.termination.into_error() {
            Some(error) => Err(error),
            None => Ok(self.content),
        }
    }
}

/// Accumulate tokens from `source`, forwarding each token to
/// `callback` exactly once. Ends at end of stream, at the first
/// accumulated stop marker, on `deadline`, or on cancellation —
/// the last two preserve the partial content accumulated so far.
pub async fn process_stream<S: TokenSource + ?Sized>(
    source: &mut S,
    stop_sequences: &[String],
    callback: Option<TokenCallback<'_>>,
    cancellation: &RunCancellation,
    deadline: Option<tokio::time::Instant>,
) -> StreamProcessing {
    let mut content = String::new();
    loop {
        if cancellation.is_cancelled() {
            return StreamProcessing {
                content,
                termination: StreamTermination::Cancelled,
            };
        }
        let next = wait_for_token(source, cancellation, deadline).await;
        match next {
            TokenWait::Token(token) => {
                content.push_str(&token);
                if let Some(forward) = callback {
                    forward(&token);
                }
                if let Some(stop) = stop_sequences
                    .iter()
                    .find(|stop| !stop.is_empty() && content.contains(stop.as_str()))
                {
                    return StreamProcessing {
                        content,
                        termination: StreamTermination::StopMarker(stop.clone()),
                    };
                }
            }
            TokenWait::End => {
                return StreamProcessing {
                    content,
                    termination: StreamTermination::EndOfStream,
                }
            }
            TokenWait::Failed(error) => {
                return StreamProcessing {
                    content,
                    termination: StreamTermination::Upstream(error),
                }
            }
            TokenWait::Timeout => {
                return StreamProcessing {
                    content,
                    termination: StreamTermination::Timeout,
                }
            }
            TokenWait::Cancelled => {
                return StreamProcessing {
                    content,
                    termination: StreamTermination::Cancelled,
                }
            }
        }
    }
}

enum TokenWait {
    Token(String),
    End,
    Failed(ServiceError),
    Timeout,
    Cancelled,
}

async fn wait_for_token<S: TokenSource + ?Sized>(
    source: &mut S,
    cancellation: &RunCancellation,
    deadline: Option<tokio::time::Instant>,
) -> TokenWait {
    if let Some(deadline) = deadline {
        if tokio::time::Instant::now() >= deadline {
            return TokenWait::Timeout;
        }
    }
    let token = async {
        match source.next_token().await {
            None => TokenWait::End,
            Some(Ok(token)) => TokenWait::Token(token),
            Some(Err(error)) => TokenWait::Failed(error),
        }
    };
    match deadline {
        Some(deadline) => {
            tokio::select! {
                biased;
                _ = cancellation.cancelled() => TokenWait::Cancelled,
                _ = tokio::time::sleep_until(deadline) => TokenWait::Timeout,
                waited = token => waited,
            }
        }
        None => {
            tokio::select! {
                biased;
                _ = cancellation.cancelled() => TokenWait::Cancelled,
                waited = token => waited,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::time::Duration;

    fn collector() -> (Arc<Mutex<Vec<String>>>, impl Fn(&str) + Send + Sync) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        (seen, move |token: &str| {
            sink.lock().unwrap().push(token.to_string())
        })
    }

    fn loaded_channel(tokens: &[&str]) -> (TokenSender, TokenReceiver) {
        let (sender, receiver) = token_channel(16);
        for token in tokens {
            sender.try_send(Ok(token.to_string())).unwrap();
        }
        (sender, receiver)
    }

    #[test]
    fn cancellation_is_cloneable_and_idempotent() {
        let token = RunCancellation::new();
        let clone = token.clone();
        assert!(!token.is_cancelled());
        clone.cancel();
        clone.cancel();
        assert!(token.is_cancelled());
    }

    #[tokio::test]
    async fn accumulates_and_forwards_each_token_once() {
        let (sender, mut source) = loaded_channel(&["hel", "lo ", "world"]);
        // EOF fixture: dropping the sender closes the channel so
        // the stream ends instead of waiting forever.
        drop(sender);
        let (seen, forward) = collector();
        let callback: TokenCallback<'_> = &forward;
        let processed = process_stream(
            &mut source,
            &["<end_code>".to_string()],
            Some(callback),
            &RunCancellation::new(),
            None,
        )
        .await;
        assert_eq!(processed.content, "hello world");
        assert!(matches!(
            &processed.termination,
            StreamTermination::EndOfStream
        ));
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["hel".to_string(), "lo ".to_string(), "world".to_string()]
        );
        assert_eq!(processed.into_result().unwrap(), "hello world");
    }

    #[tokio::test]
    async fn stops_on_marker_split_across_chunks() {
        let (_sender, mut source) =
            loaded_channel(&["reasoning<end_", "code>ignored tail", "never seen"]);
        let (seen, forward) = collector();
        let callback: TokenCallback<'_> = &forward;
        let processed = process_stream(
            &mut source,
            &["<end_code>".to_string()],
            Some(callback),
            &RunCancellation::new(),
            None,
        )
        .await;
        assert_eq!(processed.content, "reasoning<end_code>ignored tail");
        match processed.termination {
            StreamTermination::StopMarker(marker) => assert_eq!(marker, "<end_code>"),
            other => panic!("unexpected termination: {other:?}"),
        }
        // The completing token was forwarded once; the third never was.
        assert_eq!(
            *seen.lock().unwrap(),
            vec![
                "reasoning<end_".to_string(),
                "code>ignored tail".to_string()
            ]
        );
    }

    #[tokio::test]
    async fn no_stop_sequence_means_no_early_stop() {
        let (sender, mut source) = loaded_channel(&["a<end_code>b"]);
        drop(sender);
        let processed = process_stream(&mut source, &[], None, &RunCancellation::new(), None).await;
        assert!(matches!(
            &processed.termination,
            StreamTermination::EndOfStream
        ));
        assert_eq!(processed.content, "a<end_code>b");
    }

    #[tokio::test]
    async fn upstream_error_ends_stream_with_partial_content() {
        let (sender, mut source) = token_channel(4);
        sender.try_send(Ok("part".to_string())).unwrap();
        sender
            .try_send(Err(ServiceError::upstream(None, Some(503), "model down")))
            .unwrap();
        let processed = process_stream(&mut source, &[], None, &RunCancellation::new(), None).await;
        assert_eq!(processed.content, "part");
        let error = processed.into_result().unwrap_err();
        assert_eq!(error.kind(), "upstream");
    }

    #[tokio::test]
    async fn timeout_preserves_partial_content() {
        let (sender, mut source) = token_channel(4);
        sender.try_send(Ok("ab".to_string())).unwrap();
        // Sender stays open with no more tokens: the deadline must end it.
        let (seen, forward) = collector();
        let callback: TokenCallback<'_> = &forward;
        let processed = process_stream(
            &mut source,
            &[],
            Some(callback),
            &RunCancellation::new(),
            Some(tokio::time::Instant::now() + Duration::from_millis(50)),
        )
        .await;
        assert_eq!(processed.content, "ab");
        assert!(matches!(&processed.termination, StreamTermination::Timeout));
        assert_eq!(*seen.lock().unwrap(), vec!["ab".to_string()]);
        assert_eq!(processed.into_result().unwrap_err().kind(), "timeout");
    }

    #[tokio::test]
    async fn cancellation_preserves_partial_content() {
        let (sender, mut source) = token_channel(4);
        sender.try_send(Ok("ab".to_string())).unwrap();
        let cancellation = RunCancellation::new();
        let canceller = cancellation.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            canceller.cancel();
        });
        let processed = process_stream(&mut source, &[], None, &cancellation, None).await;
        assert_eq!(processed.content, "ab");
        assert!(matches!(
            &processed.termination,
            StreamTermination::Cancelled
        ));
        assert_eq!(processed.into_result().unwrap_err().kind(), "cancelled");
    }

    #[tokio::test]
    async fn already_cancelled_stream_yields_no_content() {
        let (_sender, mut source) = loaded_channel(&["never read"]);
        let cancellation = RunCancellation::new();
        cancellation.cancel();
        let processed = process_stream(&mut source, &[], None, &cancellation, None).await;
        assert_eq!(processed.content, "");
        assert!(matches!(
            &processed.termination,
            StreamTermination::Cancelled
        ));
    }

    #[tokio::test]
    async fn cancelled_waiter_wakes_immediately() {
        let cancellation = RunCancellation::new();
        let canceller = cancellation.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            canceller.cancel();
        });
        tokio::time::timeout(Duration::from_secs(2), cancellation.cancelled())
            .await
            .expect("cancelled() must wake after cancel()");
    }
}
