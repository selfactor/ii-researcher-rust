//! LLM-backed compression (R52).
//!
//! Ports `LLMCompressor.acompress` from
//! `ii_researcher/tool_clients/compressor/llm_compressor.py`: chunks
//! are prefixed with one-based (`<#1#>`, `<#2#>`, ...) labels and
//! joined with single spaces, the segment extractor (R51) returns a
//! comma-separated segment list in relevance order, and each
//! one-based segment number is converted to its zero-based chunk
//! index for the selector. Segment numbers below 1 are dropped,
//! matching the Python `num >= 1` filter.
//!
//! One deliberate tightening over Python: a segment number past the
//! last chunk is rejected with
//! [`CompressError::IndexOutOfRange`] here instead of flowing into
//! the pipeline assertion, as the port contract requires.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use super::prompt::{SegmentExtractor, TransportSegmentExtractor};
use super::{CompressError, Compressor};
use crate::model::transport::ModelTransport;

/// Prefix `chunks` with one-based labels and join with single
/// spaces, exactly as Python builds `numbered_chunks`.
pub fn number_chunks(chunks: &[String]) -> String {
    chunks
        .iter()
        .enumerate()
        .map(|(index, chunk)| format!("<#{}#> {}", index + 1, chunk))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Compressor that keeps the chunks an LLM extractor judges relevant
/// to the query, returned as zero-based indices in relevance order.
pub struct LlmCompressor {
    extractor: Arc<dyn SegmentExtractor>,
}

impl LlmCompressor {
    /// Build a compressor sending through `transport` to the
    /// `FAST_LLM` model named `model`.
    pub fn new(transport: Arc<ModelTransport>, model: impl Into<String>) -> Self {
        LlmCompressor {
            extractor: Arc::new(TransportSegmentExtractor::new(transport, model)),
        }
    }

    /// Build a compressor over an arbitrary segment extractor (the
    /// seam tests and alternative deployments plug into).
    pub fn with_extractor(extractor: Arc<dyn SegmentExtractor>) -> Self {
        LlmCompressor { extractor }
    }
}

impl Compressor for LlmCompressor {
    fn name(&self) -> &'static str {
        "llm"
    }

    fn acompress<'a>(
        &'a self,
        chunks: &'a [String],
        _title: &'a str,
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<usize>, CompressError>> + Send + 'a>> {
        Box::pin(async move {
            let numbered_chunks = number_chunks(chunks);
            let related = self.extractor.extract(&numbered_chunks, query).await?;
            let segments = super::segments::parse_segment_numbers(&related)?;
            let mut indices = Vec::with_capacity(segments.len());
            for num in segments {
                if num < 1 {
                    continue;
                }
                let index = (num - 1) as usize;
                if index >= chunks.len() {
                    return Err(CompressError::IndexOutOfRange {
                        index,
                        num_chunks: chunks.len(),
                    });
                }
                indices.push(index);
            }
            Ok(indices)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::prompt::SegmentExtractor;
    use super::*;
    use crate::error::ServiceError;
    use crate::model::transport::test_support::{http_response, serve_once};
    use serde_json::json;
    use std::sync::Mutex;
    use std::time::Duration;

    /// Records the passage it was asked about and replies with a
    /// canned segment list (or error), standing in for the HTTP
    /// extractor the way the Python tests mock
    /// `extract_relevant_segments`.
    struct FakeExtractor {
        reply: Result<String, CompressError>,
        seen: Arc<Mutex<Vec<(String, String)>>>,
    }

    #[async_trait::async_trait]
    impl SegmentExtractor for FakeExtractor {
        async fn extract(&self, text: &str, query: &str) -> Result<String, CompressError> {
            self.seen
                .lock()
                .unwrap()
                .push((text.to_string(), query.to_string()));
            match &self.reply {
                Ok(reply) => Ok(reply.clone()),
                Err(error) => Err(error.clone()),
            }
        }
    }

    type SeenCalls = Arc<Mutex<Vec<(String, String)>>>;

    fn fake(reply: Result<String, CompressError>) -> (LlmCompressor, SeenCalls) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let compressor = LlmCompressor::with_extractor(Arc::new(FakeExtractor {
            reply,
            seen: seen.clone(),
        }));
        (compressor, seen)
    }

    fn chunks(count: usize) -> Vec<String> {
        (1..=count).map(|i| format!("chunk{i}")).collect()
    }

    #[test]
    fn number_chunks_prefixes_one_based_labels() {
        assert_eq!(
            number_chunks(&chunks(3)),
            "<#1#> chunk1 <#2#> chunk2 <#3#> chunk3"
        );
        assert_eq!(number_chunks(&[]), "");
    }

    #[tokio::test]
    async fn prefixes_labels_and_returns_zero_based_ids() {
        let (compressor, seen) = fake(Ok("2-3,5".to_string()));
        assert_eq!(compressor.name(), "llm");
        let result = compressor
            .acompress(&chunks(5), "Test Title", "Test Query")
            .await
            .unwrap();
        assert_eq!(result, vec![1, 2, 4]);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(
            seen[0].0,
            "<#1#> chunk1 <#2#> chunk2 <#3#> chunk3 <#4#> chunk4 <#5#> chunk5"
        );
        assert_eq!(seen[0].1, "Test Query");
    }

    #[tokio::test]
    async fn empty_result_and_below_one_segments() {
        let (compressor, _) = fake(Ok(String::new()));
        assert_eq!(
            compressor
                .acompress(&chunks(3), "Title", "Query")
                .await
                .unwrap(),
            Vec::<usize>::new()
        );
        // Segment 0 is filtered like Python's `num >= 1` check.
        let (compressor, _) = fake(Ok("0,2".to_string()));
        assert_eq!(
            compressor
                .acompress(&chunks(3), "Title", "Query")
                .await
                .unwrap(),
            vec![1]
        );
    }

    #[tokio::test]
    async fn out_of_range_segment_is_typed_error() {
        let (compressor, _) = fake(Ok("6".to_string()));
        let error = compressor
            .acompress(&chunks(5), "Title", "Query")
            .await
            .unwrap_err();
        assert_eq!(
            error,
            CompressError::IndexOutOfRange {
                index: 5,
                num_chunks: 5
            }
        );
        let (compressor, _) = fake(Ok("1".to_string()));
        let error = compressor
            .acompress(&[], "Title", "Query")
            .await
            .unwrap_err();
        assert_eq!(
            error,
            CompressError::IndexOutOfRange {
                index: 0,
                num_chunks: 0
            }
        );
    }

    #[tokio::test]
    async fn malformed_and_extractor_errors_propagate() {
        let (compressor, _) = fake(Ok("a".to_string()));
        let error = compressor
            .acompress(&chunks(3), "Title", "Query")
            .await
            .unwrap_err();
        assert_eq!(
            error,
            CompressError::InvalidSegment {
                token: "a".to_string()
            }
        );

        let upstream = CompressError::Service(ServiceError::upstream(
            Some("model".to_string()),
            Some(500),
            "model chat completion failed with HTTP 500: down",
        ));
        let (compressor, _) = fake(Err(upstream.clone()));
        assert_eq!(
            compressor
                .acompress(&chunks(3), "Title", "Query")
                .await
                .unwrap_err(),
            upstream
        );
    }

    #[tokio::test]
    async fn loopback_stub_round_trip() {
        let content = json!({"segment_list": "1,3"}).to_string();
        let body = json!({
            "choices": [{
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }]
        })
        .to_string();
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let transport =
            Arc::new(ModelTransport::from_parts(format!("http://{addr}"), "test-key").unwrap());
        let compressor = LlmCompressor::new(transport, "fast-model");
        let result = compressor
            .acompress(&chunks(3), "Title", "Query")
            .await
            .unwrap();
        assert_eq!(result, vec![0, 2]);
        let captured = captured.await.unwrap();
        let sent: serde_json::Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("fast-model"));
        let prompt = sent["messages"][0]["content"].as_str().unwrap();
        assert!(prompt.contains("<#1#> chunk1 <#2#> chunk2 <#3#> chunk3"));
        assert!(prompt.contains("Query"));
    }
}
