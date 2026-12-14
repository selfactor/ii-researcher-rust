//! R87 — compression test-case parity.
//!
//! Each test maps one Python baseline test method to the Rust
//! public API that ports it. Python sources:
//!
//! * `tests/tool_clients/compressors/test_compressor_client.py`
//!   (`TestCompressorClient`)
//! * `tests/tool_clients/compressors/test_context_compressor.py`
//!   (module-level `test_acompress_*`, `MockCompressor` fixture)
//! * `tests/tool_clients/compressors/test_embedding_compressor.py`
//!   (`test_acompress_*`, `test_cosine_similarity_batch`)
//! * `tests/tool_clients/compressors/test_llm_compressor.py`
//!   (`test_parse_segment_numbers_*`, `test_llm_compressor_acompress_*`)
//!
//! Rust dispositions where the Python shape has no counterpart:
//!
//! * `patch.dict(os.environ, …)` + mocked `AsyncOpenAI` becomes a
//!   [`ModelTransport`] built with the same values the Python test
//!   asserts on the SDK constructor (base URL, API key,
//!   `max_retries=2`, `timeout=30.0`) pointed at a loopback stub;
//!   the wire request (path, bearer auth, model, temperature,
//!   `response_format`, prompt content) replaces the mock-call
//!   assertions. The `FAST_LLM` model is the explicit `model`
//!   argument, as Python reads it from the environment per call.
//! * `test_extract_relevant_segments_json_error` asserts Python's
//!   `logging.error("LLM Compressor Error …")` side effect. Rust
//!   decoding has no logging side effect to observe; the parity
//!   test pins the returned `""` (the Python handler's result)
//!   and documents the dropped log assertion. A missing/non-string
//!   `segment_list` or a transport failure is a typed error in
//!   Rust where Python would raise `KeyError`/propagate the SDK
//!   error — pinned by the two provider-failure tests.
//! * The embedding suite mocks `cosine_similarity_batch` itself,
//!   so the similarities under test never pass through real
//!   cosine math. Rust has no method to stub; instead the fake
//!   provider returns unit vectors whose *true* cosines against
//!   the query/title axes equal the Python mock matrix entries
//!   (see `unit_vector`), so the same selections come out of the
//!   real `rank_relevant_indices` path. `aembed_query` /
//!   `aembed_documents` call assertions map to the recorded
//!   provider calls (order-insensitive: Rust fetches query, title,
//!   and documents concurrently).
//! * `test_llm_compressor_acompress_invalid_segment_number`:
//!   Python filters only segments `< 1`, so `"0,2,4,6"` over five
//!   chunks returns `[1, 3, 5]` — index 5 does not exist yet
//!   flows on to a downstream assertion. Rust tightens this
//!   (PRD R52): segment 6 is [`CompressError::IndexOutOfRange`].
//!   The parity test pins the typed error, plus the `< 1`
//!   filtering Python and Rust agree on (`"0,2,4"` → `[1, 3]`).
//! * Malformed segment ranges raise `ValueError` in Python; Rust
//!   returns [`CompressError::InvalidSegment`] with the offending
//!   token. Descending ranges expand to nothing in both.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use ii_researcher::compress::embedding::EmbeddingProvider;
use ii_researcher::compress::llm::LlmCompressor;
use ii_researcher::compress::prompt::{
    decode_segment_list, extract_relevant_segments, Passage, SegmentExtractor,
};
use ii_researcher::compress::{
    cosine_similarity_batch, parse_segment_numbers, CompressError, Compressor, ContextCompressor,
    EmbeddingCompressor,
};
use ii_researcher::error::ServiceError;
use ii_researcher::model::transport::{ModelTransport, TransportConfig};

// ---------------------------------------------------------------------------
// Loopback HTTP stub for the chat-completions endpoint (own copy:
// the crate's `test_support` stub is crate-private).
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct StubServer {
    base_url: String,
    captured: Arc<Mutex<Vec<String>>>,
    hits: Arc<AtomicUsize>,
    handle: JoinHandle<()>,
}

impl StubServer {
    async fn start(status: u16, body: &str) -> StubServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
        let port = listener.local_addr().expect("stub addr").port();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let hits = Arc::new(AtomicUsize::new(0));
        let reason = match status {
            200 => "OK",
            500 => "Internal Server Error",
            _ => "Status",
        };
        let response = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let (cap, hit) = (Arc::clone(&captured), Arc::clone(&hits));
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let (cap, hit, response) = (Arc::clone(&cap), Arc::clone(&hit), response.clone());
                tokio::spawn(async move {
                    let mut buf: Vec<u8> = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
                    loop {
                        match tokio::time::timeout_at(deadline, socket.read(&mut chunk)).await {
                            Ok(Ok(0)) | Err(_) => break,
                            Ok(Ok(n)) => {
                                buf.extend_from_slice(&chunk[..n]);
                                if request_complete(&buf) {
                                    break;
                                }
                            }
                            Ok(Err(_)) => break,
                        }
                    }
                    cap.lock()
                        .expect("captured")
                        .push(String::from_utf8_lossy(&buf).into_owned());
                    hit.fetch_add(1, Ordering::SeqCst);
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        StubServer {
            base_url: format!("http://127.0.0.1:{port}"),
            captured,
            hits,
            handle,
        }
    }

    fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }

    fn captured(&self) -> Vec<String> {
        self.captured.lock().expect("captured").clone()
    }

    fn stop(&self) {
        self.handle.abort();
    }
}

fn request_complete(buf: &[u8]) -> bool {
    let text = String::from_utf8_lossy(buf);
    let Some(header_end) = text.find("\r\n\r\n") else {
        return false;
    };
    let mut content_length = 0usize;
    for line in text[..header_end].lines() {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    header_end + 4 + content_length <= buf.len()
}

/// Chat-completions body whose first choice carries `content`.
fn completion_body(content: &str) -> String {
    serde_json::json!({
        "choices": [{
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }]
    })
    .to_string()
}

/// Transport mirroring the Python test's asserted
/// `AsyncOpenAI(base_url=…, api_key="test-key", max_retries=2,
/// timeout=30.0)` construction, aimed at the stub.
fn transport_for(stub: &StubServer) -> ModelTransport {
    ModelTransport::new(
        TransportConfig::new(stub.base_url.clone(), "test-key")
            .with_timeout(Duration::from_secs(30))
            .with_max_retries(2),
    )
    .expect("transport")
}

// ---------------------------------------------------------------------------
// tests/tool_clients/compressors/test_compressor_client.py
// ---------------------------------------------------------------------------

const SAMPLE_TEXT: &str = "<#1#>This is the first segment.<#2#>This is the second segment.<#3#>This is the third segment.";
const SAMPLE_CODE_TEXT: &str =
    "<#1#>Documentation text.<#2#>```python\ndef hello():\n    print('world')\n```<#3#>More text.";

/// Python: `TestCompressorClient.test_extract_relevant_segments_success`.
#[tokio::test]
async fn compressor_client_extract_success() {
    let content = serde_json::json!({"segment_list": "2"}).to_string();
    let stub = StubServer::start(200, &completion_body(&content)).await;
    let transport = transport_for(&stub);
    // The Python constructor-call assertions, on the Rust config.
    assert_eq!(transport.config().base_url(), stub.base_url);
    assert_eq!(transport.config().api_key(), "test-key");
    assert_eq!(transport.config().max_retries(), 2);
    assert_eq!(transport.config().timeout(), Duration::from_secs(30));

    let passage = Passage::new(SAMPLE_TEXT, "Tell me about the second segment");
    let result = extract_relevant_segments(&transport, "gpt-3.5-turbo", &passage)
        .await
        .expect("extract");
    assert_eq!(result, "2");

    assert_eq!(stub.hits(), 1);
    let raw = &stub.captured()[0];
    assert!(raw.starts_with("POST /chat/completions"), "{raw}");
    assert!(
        raw.to_lowercase()
            .contains("authorization: bearer test-key"),
        "{raw}"
    );
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).expect("body")).expect("json");
    assert_eq!(body["model"], "gpt-3.5-turbo");
    assert_eq!(body["temperature"], 0.0);
    assert_eq!(
        body["response_format"],
        serde_json::json!({"type": "json_object"})
    );
    let prompt = body["messages"][0]["content"].as_str().expect("prompt");
    assert_eq!(body["messages"][0]["role"], "user");
    assert!(prompt.contains("PASSAGE:"), "{prompt}");
    assert!(prompt.contains(SAMPLE_TEXT), "{prompt}");
    assert!(
        prompt.contains("Tell me about the second segment"),
        "{prompt}"
    );
    stub.stop();
}

/// Python: `TestCompressorClient.test_extract_relevant_segments_code`.
#[tokio::test]
async fn compressor_client_extract_code() {
    let content = serde_json::json!({"segment_list": "2-3"}).to_string();
    let stub = StubServer::start(200, &completion_body(&content)).await;
    let transport = transport_for(&stub);
    let passage = Passage::new(SAMPLE_CODE_TEXT, "Show me code examples");
    let result = extract_relevant_segments(&transport, "gpt-3.5-turbo", &passage)
        .await
        .expect("extract");
    assert_eq!(result, "2-3");
    assert_eq!(stub.hits(), 1);
    stub.stop();
}

/// Python: `TestCompressorClient.test_extract_relevant_segments_no_relevant`.
#[tokio::test]
async fn compressor_client_extract_no_relevant() {
    let content = serde_json::json!({"segment_list": ""}).to_string();
    let stub = StubServer::start(200, &completion_body(&content)).await;
    let transport = transport_for(&stub);
    let passage = Passage::new(
        "<#1#>Irrelevant text.<#2#>More irrelevant text.",
        "Something completely different",
    );
    let result = extract_relevant_segments(&transport, "gpt-3.5-turbo", &passage)
        .await
        .expect("extract");
    assert_eq!(result, "");
    stub.stop();
}

/// Python: `TestCompressorClient.test_extract_relevant_segments_json_error`.
///
/// Python catches the JSON decode error, logs
/// `"LLM Compressor Error …"`, and returns `""`. Rust returns the
/// same `""` from `decode_segment_list`; the log assertion has no
/// Rust counterpart (see file header).
#[tokio::test]
async fn compressor_client_extract_json_error() {
    let stub = StubServer::start(200, &completion_body("Invalid JSON")).await;
    let transport = transport_for(&stub);
    let passage = Passage::new(SAMPLE_TEXT, "Tell me about the second segment");
    let result = extract_relevant_segments(&transport, "gpt-3.5-turbo", &passage)
        .await
        .expect("invalid JSON decodes to empty like Python");
    assert_eq!(result, "");
    stub.stop();
}

/// Extension beyond the Python suite (provider failure): a
/// non-success upstream status is a typed error through the
/// transport, where Python would propagate the SDK exception.
/// Retries are disabled here so the stub sees exactly one hit.
#[tokio::test]
async fn compressor_client_provider_failure_is_typed_error() {
    let stub = StubServer::start(500, r#"{"error":"boom"}"#).await;
    let transport = ModelTransport::new(
        TransportConfig::new(stub.base_url.clone(), "test-key").with_max_retries(0),
    )
    .expect("transport");
    let passage = Passage::new(SAMPLE_TEXT, "Tell me about the second segment");
    let error = extract_relevant_segments(&transport, "gpt-3.5-turbo", &passage)
        .await
        .expect_err("upstream failure");
    assert!(
        matches!(
            &error,
            CompressError::Service(ServiceError::Upstream { .. })
        ),
        "{error:?}"
    );
    assert_eq!(stub.hits(), 1);
    stub.stop();
}

/// Extension beyond the Python suite (malformed payload): valid
/// JSON without a string `segment_list` is a typed
/// malformed-response error, where Python's `["segment_list"]`
/// access would raise `KeyError`.
#[test]
fn compressor_client_decode_missing_segment_list_is_malformed() {
    for content in [r#"{"other": "1"}"#, r#"{"segment_list": 3}"#] {
        let response: serde_json::Value =
            serde_json::from_str(&completion_body(content)).expect("completion JSON");
        let error = decode_segment_list(&response).expect_err("malformed segment_list");
        assert!(
            matches!(
                &error,
                CompressError::Service(ServiceError::MalformedResponse { .. })
            ),
            "{error:?} for {content}"
        );
    }
}

// ---------------------------------------------------------------------------
// tests/tool_clients/compressors/test_context_compressor.py
// ---------------------------------------------------------------------------

/// The Python `MockCompressor`: returns fixed indices and counts
/// calls (Python asserts `.acompress.called`).
struct FixedCompressor {
    indices: Vec<usize>,
    calls: Arc<AtomicUsize>,
}

impl FixedCompressor {
    fn new(indices: Vec<usize>) -> (FixedCompressor, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (
            FixedCompressor {
                indices,
                calls: calls.clone(),
            },
            calls,
        )
    }
}

impl Compressor for FixedCompressor {
    fn acompress<'a>(
        &'a self,
        _chunks: &'a [String],
        _title: &'a str,
        _query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<usize>, CompressError>> + Send + 'a>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let indices = self.indices.clone();
        Box::pin(async move { Ok(indices) })
    }
}

fn paragraph(word: &str) -> String {
    format!("This is the {word} paragraph of the sample text.")
}

/// The Python `sample_text` fixture: eight paragraphs.
fn sample_text() -> String {
    let mut text = String::from("\n");
    for word in [
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
    ] {
        text.push_str(&format!("    {} \n    \n", paragraph(word)));
    }
    text
}

fn joined(words: &[&str]) -> String {
    words
        .iter()
        .map(|word| paragraph(word))
        .collect::<Vec<_>>()
        .join("\n")
}

fn context_pipeline(
    compressors: Vec<Arc<dyn Compressor>>,
    max_output_words: usize,
    max_input_words: usize,
    chunk_size: usize,
) -> ContextCompressor {
    ContextCompressor::with_compressors(
        compressors,
        max_output_words,
        max_input_words,
        chunk_size,
        0,
    )
    .expect("pipeline")
}

/// Python: `test_acompress_intersection_scenario`
/// (intersection alone exceeds the 19-word budget).
#[tokio::test]
async fn context_acompress_intersection_scenario() {
    let (first, first_calls) = FixedCompressor::new(vec![0, 1, 2, 3, 4]);
    let (second, second_calls) = FixedCompressor::new(vec![2, 0, 1, 5, 6]);
    let pipeline = context_pipeline(vec![Arc::new(first), Arc::new(second)], 19, 1000, 50);

    let result = pipeline
        .acompress(&sample_text(), "Sample Text", "relevant information")
        .await
        .expect("acompress");

    assert!(!result.is_empty());
    assert!(result.contains("first paragraph"), "{result}");
    assert!(result.contains("second paragraph"), "{result}");
    assert!(!result.contains("third paragraph"), "{result}");
    assert_eq!(result, joined(&["first", "second"]));
    assert_eq!(first_calls.load(Ordering::SeqCst), 1);
    assert_eq!(second_calls.load(Ordering::SeqCst), 1);
}

/// Python: `test_acompress_union_scenario` (intersection fits,
/// union exceeds the budget).
#[tokio::test]
async fn context_acompress_union_scenario() {
    let (first, first_calls) = FixedCompressor::new(vec![0, 1, 3, 5]);
    let (second, second_calls) = FixedCompressor::new(vec![0, 2, 4, 6]);
    let pipeline = context_pipeline(vec![Arc::new(first), Arc::new(second)], 19, 1000, 50);

    let result = pipeline
        .acompress(&sample_text(), "Sample Text", "relevant information")
        .await
        .expect("acompress");

    assert!(!result.is_empty());
    assert!(result.contains("first paragraph"), "{result}");
    assert!(result.contains("second paragraph"), "{result}");
    assert!(!result.contains("third paragraph"), "{result}");
    assert_eq!(result, joined(&["first", "second"]));
    assert_eq!(first_calls.load(Ordering::SeqCst), 1);
    assert_eq!(second_calls.load(Ordering::SeqCst), 1);
}

/// Python: `test_acompress_small_union_scenario` (union fits).
#[tokio::test]
async fn context_acompress_small_union_scenario() {
    let (first, first_calls) = FixedCompressor::new(vec![0, 2]);
    let (second, second_calls) = FixedCompressor::new(vec![1, 3]);
    let pipeline = context_pipeline(vec![Arc::new(first), Arc::new(second)], 10000, 10000, 50);

    let result = pipeline
        .acompress(&sample_text(), "Sample Text", "relevant information")
        .await
        .expect("acompress");

    assert!(!result.is_empty());
    assert!(result.contains("first paragraph"), "{result}");
    assert!(result.contains("second paragraph"), "{result}");
    assert!(result.contains("third paragraph"), "{result}");
    assert!(result.contains("fourth paragraph"), "{result}");
    assert!(!result.contains("fifth paragraph"), "{result}");
    assert_eq!(result, joined(&["first", "second", "third", "fourth"]));
    assert_eq!(first_calls.load(Ordering::SeqCst), 1);
    assert_eq!(second_calls.load(Ordering::SeqCst), 1);
}

/// Python: `test_acompress_empty_input`.
#[tokio::test]
async fn context_acompress_empty_input() {
    let (first, _) = FixedCompressor::new(vec![]);
    let (second, _) = FixedCompressor::new(vec![]);
    let pipeline = context_pipeline(vec![Arc::new(first), Arc::new(second)], 100, 1000, 100);
    let result = pipeline
        .acompress("", "Empty Text", "relevant information")
        .await
        .expect("acompress");
    assert_eq!(result, "");
}

/// Python: `test_acompress_single_chunk`.
#[tokio::test]
async fn context_acompress_single_chunk() {
    let (first, _) = FixedCompressor::new(vec![0]);
    let (second, _) = FixedCompressor::new(vec![0]);
    let pipeline = context_pipeline(vec![Arc::new(first), Arc::new(second)], 100, 1000, 1000);
    let short_text = "This is a short piece of text that will fit in a single chunk.";
    let result = pipeline
        .acompress(short_text, "Short Text", "relevant information")
        .await
        .expect("acompress");
    assert!(result.contains(short_text), "{result}");
    assert_eq!(result, short_text);
}

/// Python: `test_acompress_disagreeing_compressors`
/// (empty intersection; rank ties keep the earlier chunk first).
#[tokio::test]
async fn context_acompress_disagreeing_compressors() {
    let (first, _) = FixedCompressor::new(vec![0, 1, 2]);
    let (second, _) = FixedCompressor::new(vec![3, 4, 5]);
    let pipeline = context_pipeline(vec![Arc::new(first), Arc::new(second)], 18, 1000, 50);

    let result = pipeline
        .acompress(
            &sample_text(),
            "Disagreeing Compressors",
            "relevant information",
        )
        .await
        .expect("acompress");

    assert!(!result.is_empty());
    assert!(result.contains("first paragraph"), "{result}");
    assert!(!result.contains("second paragraph"), "{result}");
    assert!(!result.contains("third paragraph"), "{result}");
    assert!(result.contains("fourth paragraph"), "{result}");
    assert_eq!(result, joined(&["first", "fourth"]));
}

/// Python: `test_acompress_truncates_input` (input clamped to the
/// first `max_input_words` words before chunking).
#[tokio::test]
async fn context_acompress_truncates_input() {
    let (only, _) = FixedCompressor::new(vec![0]);
    let pipeline = context_pipeline(vec![Arc::new(only)], 100, 7, 50);
    let long_text = format!("This is a {}with many words.", "word ".repeat(20));

    let result = pipeline
        .acompress(&long_text, "Long Text", "relevant information")
        .await
        .expect("acompress");

    let words_in_result = result.split_whitespace().count();
    assert!(words_in_result <= 7, "{result}");
    assert_eq!(result, "This is a word word word word");
}

// ---------------------------------------------------------------------------
// tests/tool_clients/compressors/test_embedding_compressor.py
// ---------------------------------------------------------------------------

/// Unit vector whose cosines against the +x (query) and +y
/// (title) axes are exactly `a` and `b` — reproduces one row of
/// the Python suite's mocked similarity matrix through real
/// cosine math (see file header).
fn unit_vector(a: f64, b: f64) -> Vec<f64> {
    let rest = 1.0 - a * a - b * b;
    assert!(rest >= 0.0, "cosines {a}, {b} exceed a unit vector");
    vec![a, b, rest.sqrt()]
}

fn docs_from_similarities(rows: &[(f64, f64)]) -> Vec<Vec<f64>> {
    rows.iter().map(|(a, b)| unit_vector(*a, *b)).collect()
}

/// Embeds by text lookup: query/title vectors keyed by their
/// literal text, document vectors fixed — recording calls the
/// way the Python suite asserts `aembed_query` /
/// `aembed_documents` invocations.
type EmbeddingQueryCalls = Arc<Mutex<Vec<String>>>;

type EmbeddingDocumentInputs = Arc<Mutex<Vec<Vec<String>>>>;

struct FakeEmbeddingProvider {
    query_vectors: Vec<(String, Vec<f64>)>,
    document_vectors: Vec<Vec<f64>>,
    query_calls: EmbeddingQueryCalls,
    document_inputs: EmbeddingDocumentInputs,
}

#[async_trait]
impl EmbeddingProvider for FakeEmbeddingProvider {
    async fn embed_query(&self, text: &str) -> Result<Vec<f64>, CompressError> {
        self.query_calls
            .lock()
            .expect("calls")
            .push(text.to_string());
        self.query_vectors
            .iter()
            .find(|(candidate, _)| candidate == text)
            .map(|(_, vector)| vector.clone())
            .ok_or(CompressError::DimensionMismatch {
                left_dim: 0,
                right_dim: 0,
            })
    }

    async fn embed_documents(&self, documents: &[String]) -> Result<Vec<Vec<f64>>, CompressError> {
        self.document_inputs
            .lock()
            .expect("document inputs")
            .push(documents.to_vec());
        Ok(self.document_vectors.clone())
    }
}

fn fake_embedding_compressor(
    similarities: &[(f64, f64)],
    threshold: f64,
) -> (
    EmbeddingCompressor,
    EmbeddingQueryCalls,
    EmbeddingDocumentInputs,
) {
    let query_calls = Arc::new(Mutex::new(Vec::new()));
    let document_inputs = Arc::new(Mutex::new(Vec::new()));
    let provider = FakeEmbeddingProvider {
        query_vectors: vec![
            ("test query".to_string(), vec![1.0, 0.0, 0.0]),
            ("test title".to_string(), vec![0.0, 1.0, 0.0]),
        ],
        document_vectors: docs_from_similarities(similarities),
        query_calls: query_calls.clone(),
        document_inputs: document_inputs.clone(),
    };
    (
        EmbeddingCompressor::with_provider(Arc::new(provider), threshold, "text-embedding-3-large"),
        query_calls,
        document_inputs,
    )
}

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| value.to_string()).collect()
}

/// Python: `test_acompress_with_relevant_chunks` (mocked
/// similarities `[[0.8,0.3],[0.2,0.4],[0.3,0.9],[0.1,0.3]]` at
/// threshold 0.7 → `[2, 0]`).
#[tokio::test]
async fn embedding_acompress_with_relevant_chunks() {
    let (compressor, query_calls, document_inputs) =
        fake_embedding_compressor(&[(0.8, 0.3), (0.2, 0.4), (0.3, 0.9), (0.1, 0.3)], 0.7);
    assert_eq!(compressor.name(), "embedding");
    assert_eq!(compressor.similarity_threshold(), 0.7);

    let chunks = strings(&["chunk1", "chunk2", "chunk3", "chunk4"]);
    let result = compressor
        .acompress(&chunks, "test title", "test query")
        .await
        .expect("acompress");

    assert_eq!(result, vec![2, 0]);
    let mut recorded = query_calls.lock().expect("calls").clone();
    recorded.sort();
    assert_eq!(recorded, vec!["test query", "test title"]);
    assert_eq!(
        document_inputs.lock().expect("document inputs").as_slice(),
        &[chunks]
    );
}

/// Python: `test_acompress_with_no_relevant_chunks`
/// (threshold 0.9, all similarities below → `[]`).
#[tokio::test]
async fn embedding_acompress_with_no_relevant_chunks() {
    let (compressor, _, _) = fake_embedding_compressor(&[(0.3, 0.4), (0.5, 0.6)], 0.9);
    let chunks = strings(&["chunk1", "chunk2"]);
    let result = compressor
        .acompress(&chunks, "test title", "test query")
        .await
        .expect("acompress");
    assert_eq!(result, Vec::<usize>::new());
}

/// Python: `test_acompress_sorting_by_relevance`
/// (max similarities 0.6/0.7/0.8/0.9/0.4 at threshold 0.5 →
/// `[3, 2, 1, 0]`).
#[tokio::test]
async fn embedding_acompress_sorting_by_relevance() {
    let (compressor, _, _) = fake_embedding_compressor(
        &[(0.6, 0.5), (0.7, 0.3), (0.4, 0.8), (0.9, 0.2), (0.3, 0.4)],
        0.5,
    );
    let chunks = strings(&["chunk1", "chunk2", "chunk3", "chunk4", "chunk5"]);
    let result = compressor
        .acompress(&chunks, "test title", "test query")
        .await
        .expect("acompress");
    assert_eq!(result, vec![3, 2, 1, 0]);
}

fn assert_matrix_close(actual: &[Vec<f64>], expected: &[&[f64]]) {
    assert_eq!(actual.len(), expected.len(), "row count");
    for (i, (row, want)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(row.len(), want.len(), "row {i} length");
        for (j, (value, want)) in row.iter().zip(*want).enumerate() {
            assert!(
                (value - want).abs() <= 1e-12,
                "[{i}][{j}] expected {want}, got {value}"
            );
        }
    }
}

/// Python: `test_cosine_similarity_batch` (both NumPy fixtures).
/// Extensions beyond Python, per PRD R48: zero norms are `NaN`
/// (ineligible) and mismatched dimensions are a typed error.
#[test]
fn embedding_cosine_similarity_batch() {
    let result = cosine_similarity_batch(
        &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
        &[vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0]],
    )
    .expect("cosine");
    assert_matrix_close(&result, &[&[1.0, 0.0], &[0.0, 0.0]]);

    let result = cosine_similarity_batch(
        &[vec![1.0, 1.0, 0.0], vec![0.0, 1.0, 1.0]],
        &[vec![1.0, 0.0, 1.0]],
    )
    .expect("cosine");
    assert_matrix_close(&result, &[&[0.5], &[0.5]]);

    // Zero-norm rows produce NaN, which no threshold admits.
    let result = cosine_similarity_batch(&[vec![0.0, 0.0]], &[vec![1.0, 0.0]]).expect("cosine");
    assert!(result[0][0].is_nan());
    assert_eq!(result[0][0].partial_cmp(&0.0), None);

    assert_eq!(
        cosine_similarity_batch(&[vec![1.0, 0.0, 0.0]], &[vec![1.0, 0.0]]),
        Err(CompressError::DimensionMismatch {
            left_dim: 3,
            right_dim: 2,
        })
    );
}

// ---------------------------------------------------------------------------
// tests/tool_clients/compressors/test_llm_compressor.py
// ---------------------------------------------------------------------------

/// Python: `test_parse_segment_numbers_single_number`.
#[test]
fn llm_parse_segment_numbers_single_number() {
    assert_eq!(parse_segment_numbers("5").expect("parse"), vec![5]);
}

/// Python: `test_parse_segment_numbers_multiple_numbers`.
#[test]
fn llm_parse_segment_numbers_multiple_numbers() {
    assert_eq!(
        parse_segment_numbers("1,3,7").expect("parse"),
        vec![1, 3, 7]
    );
}

/// Python: `test_parse_segment_numbers_range`.
#[test]
fn llm_parse_segment_numbers_range() {
    assert_eq!(
        parse_segment_numbers("2-5").expect("parse"),
        vec![2, 3, 4, 5]
    );
}

/// Python: `test_parse_segment_numbers_mixed`.
#[test]
fn llm_parse_segment_numbers_mixed() {
    assert_eq!(
        parse_segment_numbers("1,3-5,8").expect("parse"),
        vec![1, 3, 4, 5, 8]
    );
}

/// Python: `test_parse_segment_numbers_duplicate`.
#[test]
fn llm_parse_segment_numbers_duplicate() {
    assert_eq!(
        parse_segment_numbers("1,3,3,5").expect("parse"),
        vec![1, 3, 5]
    );
}

/// Python: `test_parse_segment_numbers_overlapping_ranges`.
#[test]
fn llm_parse_segment_numbers_overlapping_ranges() {
    assert_eq!(
        parse_segment_numbers("1-3,2-5").expect("parse"),
        vec![1, 2, 3, 4, 5]
    );
}

/// Python: `test_parse_segment_numbers_empty_string`.
#[test]
fn llm_parse_segment_numbers_empty_string() {
    assert_eq!(parse_segment_numbers("").expect("parse"), Vec::<i64>::new());
}

/// Python: `test_parse_segment_numbers_whitespace`.
#[test]
fn llm_parse_segment_numbers_whitespace() {
    assert_eq!(
        parse_segment_numbers("  1, 3-5 , 7  ").expect("parse"),
        vec![1, 3, 4, 5, 7]
    );
}

/// Extension beyond the Python suite (malformed and descending
/// ranges): Python raises `ValueError` on malformed tokens and
/// expands descending ranges to nothing (`range(5, 3)` is empty).
#[test]
fn llm_parse_segment_numbers_malformed_and_descending() {
    for (input, token) in [("1-", "1-"), ("a", "a"), ("1-2-3", "1-2-3"), ("1,x,3", "x")] {
        assert_eq!(
            parse_segment_numbers(input),
            Err(CompressError::InvalidSegment {
                token: token.to_string()
            }),
            "input {input:?}"
        );
    }
    assert_eq!(
        parse_segment_numbers("5-2").expect("parse"),
        Vec::<i64>::new()
    );
    assert_eq!(parse_segment_numbers("5-2,7").expect("parse"), vec![7]);
}

/// Records the passage it was asked about and replies with a
/// canned segment list — the stand-in for Python's patched
/// `extract_relevant_segments`.
type SeenPairs = Arc<Mutex<Vec<(String, String)>>>;

struct FakeExtractor {
    reply: Result<String, CompressError>,
    seen: SeenPairs,
}

#[async_trait]
impl SegmentExtractor for FakeExtractor {
    async fn extract(&self, text: &str, query: &str) -> Result<String, CompressError> {
        self.seen
            .lock()
            .expect("seen")
            .push((text.to_string(), query.to_string()));
        match &self.reply {
            Ok(reply) => Ok(reply.clone()),
            Err(error) => Err(error.clone()),
        }
    }
}

fn fake_llm_compressor(reply: Result<String, CompressError>) -> (LlmCompressor, SeenPairs) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let compressor = LlmCompressor::with_extractor(Arc::new(FakeExtractor {
        reply,
        seen: seen.clone(),
    }));
    (compressor, seen)
}

/// Python: `test_llm_compressor_acompress`
/// (`"2-3,5"` over five chunks → `[1, 2, 4]`).
#[tokio::test]
async fn llm_compressor_acompress() {
    let (compressor, seen) = fake_llm_compressor(Ok("2-3,5".to_string()));
    assert_eq!(compressor.name(), "llm");
    let chunks = strings(&["chunk1", "chunk2", "chunk3", "chunk4", "chunk5"]);

    let result = compressor
        .acompress(&chunks, "Test Title", "Test Query")
        .await
        .expect("acompress");

    assert_eq!(result, vec![1, 2, 4]);
    let seen = seen.lock().expect("seen");
    assert_eq!(seen.len(), 1);
    // Python asserts each `<#n#> chunkn` label is present and the
    // passage query is the run query (the title is not passed to
    // the extractor, matching the Python `Passage` shape).
    assert_eq!(
        seen[0].0,
        "<#1#> chunk1 <#2#> chunk2 <#3#> chunk3 <#4#> chunk4 <#5#> chunk5"
    );
    assert_eq!(seen[0].1, "Test Query");
}

/// Python: `test_llm_compressor_acompress_empty_result`.
#[tokio::test]
async fn llm_compressor_acompress_empty_result() {
    let (compressor, seen) = fake_llm_compressor(Ok(String::new()));
    let chunks = strings(&["chunk1", "chunk2", "chunk3"]);
    let result = compressor
        .acompress(&chunks, "Title", "Query")
        .await
        .expect("acompress");
    assert_eq!(result, Vec::<usize>::new());
    assert_eq!(seen.lock().expect("seen").len(), 1);
}

/// Python: `test_llm_compressor_acompress_invalid_segment_number`.
///
/// Deliberate tightening (see file header): Python returns
/// `[1, 3, 5]` for `"0,2,4,6"`; Rust filters `0` the same way but
/// rejects segment 6 (zero-based index 5 over five chunks) with
/// the typed out-of-range error PRD R52 requires.
#[tokio::test]
async fn llm_compressor_acompress_invalid_segment_number() {
    let chunks = strings(&["chunk1", "chunk2", "chunk3", "chunk4", "chunk5"]);

    let (compressor, _) = fake_llm_compressor(Ok("0,2,4,6".to_string()));
    let error = compressor
        .acompress(&chunks, "Title", "Query")
        .await
        .expect_err("segment past the last chunk");
    assert_eq!(
        error,
        CompressError::IndexOutOfRange {
            index: 5,
            num_chunks: 5
        }
    );

    // The `< 1` filtering Python and Rust agree on:
    let (compressor, _) = fake_llm_compressor(Ok("0,2,4".to_string()));
    assert_eq!(
        compressor
            .acompress(&chunks, "Title", "Query")
            .await
            .expect("acompress"),
        vec![1, 3]
    );
}

/// Extension beyond the Python suite (provider failure): an
/// extractor error propagates unchanged instead of being
/// swallowed into segment indices.
#[tokio::test]
async fn llm_compressor_acompress_extractor_failure_propagates() {
    let upstream = CompressError::Service(ServiceError::upstream(
        Some("model".to_string()),
        Some(500),
        "model chat completion failed with HTTP 500: down",
    ));
    let (compressor, _) = fake_llm_compressor(Err(upstream.clone()));
    let chunks = strings(&["chunk1", "chunk2", "chunk3"]);
    assert_eq!(
        compressor
            .acompress(&chunks, "Title", "Query")
            .await
            .expect_err("extractor failure"),
        upstream
    );
}
