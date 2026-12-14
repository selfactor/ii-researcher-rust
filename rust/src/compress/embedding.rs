//! Cosine similarity over embedding matrices, mirroring
//! `EmbeddingCompressor.cosine_similarity_batch` in Python:
//! `dot(matrix1, matrix2.T) / (norm1 * norm2)` with per-row norms.
//!
//! A zero norm on either side makes the entry `NaN`, matching the NumPy
//! result; `NaN` never satisfies a `>= threshold` relevance check, so
//! zero-norm rows are ineligible. Rows whose dimensions disagree are
//! reported as [`CompressError::DimensionMismatch`] instead of the
//! NumPy broadcast/dot failure.

use std::cmp::Ordering;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde_json::{json, Value};

use super::CompressError;
use crate::error::ServiceError;
use crate::model::transport::ModelTransport;

/// Context attached to decode failures from this module's provider.
pub const EMBEDDING_CONTEXT: &str = "embedding";

fn malformed(detail: impl Into<String>) -> CompressError {
    CompressError::Service(ServiceError::malformed_response(EMBEDDING_CONTEXT, detail))
}

fn euclidean_norm(row: &[f64]) -> f64 {
    row.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Cosine similarity between one pair of vectors. Returns `Ok(None)`
/// when either vector has zero norm (ineligible), and
/// [`CompressError::DimensionMismatch`] when lengths differ.
pub fn cosine_similarity(left: &[f64], right: &[f64]) -> Result<Option<f64>, CompressError> {
    if left.len() != right.len() {
        return Err(CompressError::DimensionMismatch {
            left_dim: left.len(),
            right_dim: right.len(),
        });
    }
    let norm_left = euclidean_norm(left);
    let norm_right = euclidean_norm(right);
    if norm_left == 0.0 || norm_right == 0.0 {
        return Ok(None);
    }
    let dot: f64 = left.iter().zip(right).map(|(a, b)| a * b).sum();
    Ok(Some(dot / (norm_left * norm_right)))
}

/// Cosine similarity of every row of `matrix1` against every row of
/// `matrix2`: result `[i][j]` is the similarity of `matrix1[i]` and
/// `matrix2[j]`, or `NaN` when either row has zero norm.
///
/// An empty `matrix1` yields an empty result; an empty `matrix2` yields
/// one empty row per `matrix1` row. Ragged rows are reported as a
/// dimension mismatch.
pub fn cosine_similarity_batch(
    matrix1: &[Vec<f64>],
    matrix2: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, CompressError> {
    let dim1 = checked_dim(matrix1)?;
    let dim2 = checked_dim(matrix2)?;
    if let (Some(d1), Some(d2)) = (dim1, dim2) {
        if d1 != d2 {
            return Err(CompressError::DimensionMismatch {
                left_dim: d1,
                right_dim: d2,
            });
        }
    }

    let norms2: Vec<f64> = matrix2.iter().map(|row| euclidean_norm(row)).collect();
    let mut result = Vec::with_capacity(matrix1.len());
    for row1 in matrix1 {
        let norm1 = euclidean_norm(row1);
        let mut similarities = Vec::with_capacity(matrix2.len());
        for (row2, norm2) in matrix2.iter().zip(&norms2) {
            if norm1 == 0.0 || *norm2 == 0.0 {
                similarities.push(f64::NAN);
            } else {
                let dot: f64 = row1.iter().zip(row2).map(|(a, b)| a * b).sum();
                similarities.push(dot / (norm1 * norm2));
            }
        }
        result.push(similarities);
    }
    Ok(result)
}

/// Maximum of the query/title similarities for one chunk, with
/// NumPy semantics: a `NaN` on either side propagates, so a chunk
/// compared against a zero-norm query vector is ineligible even if
/// its title similarity is high (Rust `f64::max` would drop the
/// `NaN` instead, hence the explicit check).
fn numpy_max(left: f64, right: f64) -> f64 {
    if left.is_nan() || right.is_nan() {
        f64::NAN
    } else {
        left.max(right)
    }
}

/// Rank chunks by their maximum query/title cosine similarity:
/// keep the chunks whose maximum similarity meets
/// `similarity_threshold` inclusively (`>=`, so `NaN` scores never
/// qualify), sorted by decreasing score. The sort is stable, so
/// equal scores keep their original batch (chunk) order.
///
/// `similarities[i]` must be the similarity row for chunk `i`;
/// ragged or dimension-mismatched vectors surface as
/// [`CompressError::DimensionMismatch`] from
/// [`cosine_similarity_batch`].
pub fn rank_relevant_indices(
    chunks_emb: &[Vec<f64>],
    query_emb: &[f64],
    title_emb: &[f64],
    similarity_threshold: f64,
) -> Result<Vec<usize>, CompressError> {
    let query_title = [query_emb.to_vec(), title_emb.to_vec()];
    let similarities = cosine_similarity_batch(chunks_emb, &query_title)?;
    let mut scored: Vec<(usize, f64)> = similarities
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let query_sim = row.first().copied().unwrap_or(f64::NAN);
            let title_sim = row.get(1).copied().unwrap_or(f64::NAN);
            (index, numpy_max(query_sim, title_sim))
        })
        .filter(|(_, score)| *score >= similarity_threshold)
        .collect();
    scored.sort_by(|left, right| right.1.partial_cmp(&left.1).unwrap_or(Ordering::Equal));
    Ok(scored.into_iter().map(|(index, _)| index).collect())
}

/// Source of embedding vectors for the embedding compressor: the
/// seam between [`EmbeddingCompressor`] and the model call,
/// mirroring the `aembed_query` / `aembed_documents` pair of the
/// Python `OpenAIEmbeddings` client. Implementations return
/// document vectors in input order, one per document.
#[async_trait::async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Embed one text (the query or the title).
    async fn embed_query(&self, text: &str) -> Result<Vec<f64>, CompressError>;

    /// Embed every document, preserving input order.
    async fn embed_documents(&self, documents: &[String]) -> Result<Vec<Vec<f64>>, CompressError>;
}

/// Build the `/embeddings` request body: `input` is a single
/// string for one query text and a list of strings for a document
/// batch, matching the two Python embedding entry points.
fn embeddings_request_body(model: &str, input: &Value) -> Value {
    json!({"model": model, "input": input})
}

/// Decode an OpenAI-compatible embeddings response into vectors in
/// batch order.
///
/// Entries carrying an `index` field are placed by that index (so
/// an out-of-order `data` array still preserves batch position);
/// entries without indices keep array order. Exactly
/// `expected_count` entries are required, each `embedding` must be
/// an array of numbers, and supplied indices must be a permutation
/// of `0..expected_count`; anything else is a typed
/// malformed-response error.
pub fn decode_embeddings_response(
    response: &Value,
    expected_count: usize,
) -> Result<Vec<Vec<f64>>, CompressError> {
    let data = response
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("embeddings response has no data array"))?;
    if data.len() != expected_count {
        return Err(malformed(format!(
            "expected {expected_count} embeddings, got {}",
            data.len()
        )));
    }
    let mut indexed: Vec<(usize, Vec<f64>)> = Vec::with_capacity(data.len());
    for (position, entry) in data.iter().enumerate() {
        let raw = entry
            .get("embedding")
            .and_then(Value::as_array)
            .ok_or_else(|| malformed("embedding entry has no embedding array"))?;
        let mut vector = Vec::with_capacity(raw.len());
        for value in raw {
            let number = value
                .as_f64()
                .ok_or_else(|| malformed("embedding entry contains a non-number"))?;
            vector.push(number);
        }
        let index = match entry.get("index") {
            Some(Value::Number(number)) => number
                .as_u64()
                .map(|value| value as usize)
                .ok_or_else(|| malformed("embedding index is not a non-negative integer"))?,
            Some(_) => return Err(malformed("embedding index is not a non-negative integer")),
            None => position,
        };
        indexed.push((index, vector));
    }
    indexed.sort_by_key(|(index, _)| *index);
    let mut vectors = Vec::with_capacity(expected_count);
    for (expected, (index, vector)) in indexed.into_iter().enumerate() {
        if index != expected {
            return Err(malformed(format!(
                "embedding indices are not a permutation of 0..{expected_count}"
            )));
        }
        vectors.push(vector);
    }
    Ok(vectors)
}

/// Decode a single-vector embeddings response (one `embed_query`).
pub fn decode_single_embedding_response(response: &Value) -> Result<Vec<f64>, CompressError> {
    let mut vectors = decode_embeddings_response(response, 1)?;
    Ok(vectors.pop().expect("exactly one vector decoded"))
}

/// [`EmbeddingProvider`] backed by the shared model transport:
/// `POST {base_url}/embeddings` with the configured embedding
/// model. An empty document list needs no request and yields no
/// vectors.
pub struct TransportEmbeddingProvider {
    transport: Arc<ModelTransport>,
    model: String,
}

impl TransportEmbeddingProvider {
    /// Build a provider sending through `transport` to `model`
    /// (for example `"text-embedding-3-large"`).
    pub fn new(transport: Arc<ModelTransport>, model: impl Into<String>) -> Self {
        TransportEmbeddingProvider {
            transport,
            model: model.into(),
        }
    }

    /// The embedding model this provider sends to.
    pub fn model(&self) -> &str {
        &self.model
    }
}

#[async_trait::async_trait]
impl EmbeddingProvider for TransportEmbeddingProvider {
    async fn embed_query(&self, text: &str) -> Result<Vec<f64>, CompressError> {
        let body = embeddings_request_body(&self.model, &json!(text));
        let response = self.transport.post_embeddings(&body).await?;
        decode_single_embedding_response(&response)
    }

    async fn embed_documents(&self, documents: &[String]) -> Result<Vec<Vec<f64>>, CompressError> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let body = embeddings_request_body(&self.model, &json!(documents));
        let response = self.transport.post_embeddings(&body).await?;
        decode_embeddings_response(&response, documents.len())
    }
}

/// Compressor that keeps the chunks whose embedding is most similar
/// to the query or the title. Ports `EmbeddingCompressor` from
/// `embedding_compressor.py`: query, title, and document vectors
/// are fetched concurrently so document vectors keep their batch
/// (chunk) index, then chunks are ranked by maximum query/title
/// similarity at or above the threshold, most relevant first. The
/// title argument is ignored by the LLM compressor but not here.
pub struct EmbeddingCompressor {
    provider: Arc<dyn EmbeddingProvider>,
    similarity_threshold: f64,
    embedding_model: String,
}

impl EmbeddingCompressor {
    /// Build a compressor over `provider` with the given inclusive
    /// similarity threshold and embedding model name (kept for
    /// diagnostics; the provider owns sending it).
    pub fn with_provider(
        provider: Arc<dyn EmbeddingProvider>,
        similarity_threshold: f64,
        embedding_model: impl Into<String>,
    ) -> Self {
        EmbeddingCompressor {
            provider,
            similarity_threshold,
            embedding_model: embedding_model.into(),
        }
    }

    /// Build a compressor sending through `transport` to
    /// `embedding_model`, mirroring the Python constructor
    /// arguments `(similarity_threshold, embedding_model)`.
    pub fn with_transport(
        transport: Arc<ModelTransport>,
        similarity_threshold: f64,
        embedding_model: impl Into<String>,
    ) -> Self {
        let embedding_model = embedding_model.into();
        let provider = Arc::new(TransportEmbeddingProvider::new(
            transport,
            embedding_model.clone(),
        ));
        Self::with_provider(provider, similarity_threshold, embedding_model)
    }

    /// Inclusive similarity threshold (`COMPRESS_SIMILARITY_THRESHOLD`).
    pub fn similarity_threshold(&self) -> f64 {
        self.similarity_threshold
    }

    /// Embedding model name this compressor was configured with.
    pub fn embedding_model(&self) -> &str {
        &self.embedding_model
    }
}

impl super::Compressor for EmbeddingCompressor {
    fn name(&self) -> &'static str {
        "embedding"
    }

    fn acompress<'a>(
        &'a self,
        chunks: &'a [String],
        title: &'a str,
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<usize>, CompressError>> + Send + 'a>> {
        Box::pin(async move {
            let provider = &self.provider;
            let (query_result, title_result, documents_result) = tokio::join!(
                provider.embed_query(query),
                provider.embed_query(title),
                provider.embed_documents(chunks),
            );
            let query_emb = query_result?;
            let title_emb = title_result?;
            let chunks_emb = documents_result?;
            if chunks_emb.len() != chunks.len() {
                return Err(malformed(format!(
                    "expected {} chunk embeddings, got {}",
                    chunks.len(),
                    chunks_emb.len()
                )));
            }
            rank_relevant_indices(
                &chunks_emb,
                &query_emb,
                &title_emb,
                self.similarity_threshold,
            )
        })
    }
}

/// The common row length of a matrix, verifying rows are not ragged.
fn checked_dim(matrix: &[Vec<f64>]) -> Result<Option<usize>, CompressError> {
    let Some(first) = matrix.first() else {
        return Ok(None);
    };
    let dim = first.len();
    for row in &matrix[1..] {
        if row.len() != dim {
            return Err(CompressError::DimensionMismatch {
                left_dim: dim,
                right_dim: row.len(),
            });
        }
    }
    Ok(Some(dim))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(data: &[&[f64]]) -> Vec<Vec<f64>> {
        data.iter().map(|r| r.to_vec()).collect()
    }

    fn assert_matrix_close(actual: &[Vec<f64>], expected: &[&[f64]]) {
        assert_eq!(actual.len(), expected.len(), "row count");
        for (i, (row, want)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(row.len(), want.len(), "row {i} length");
            for (j, (value, want)) in row.iter().zip(*want).enumerate() {
                if want.is_nan() {
                    assert!(value.is_nan(), "[{i}][{j}] expected NaN, got {value}");
                } else {
                    assert!(
                        (value - want).abs() <= 1e-12,
                        "[{i}][{j}] expected {want}, got {value}"
                    );
                }
            }
        }
    }

    // Expected values captured from the Python baseline
    // (EmbeddingCompressor.cosine_similarity_batch, NumPy).

    #[test]
    fn basis_vectors_match_python() {
        let result = cosine_similarity_batch(
            &rows(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]]),
            &rows(&[&[1.0, 0.0, 0.0], &[0.0, 0.0, 1.0]]),
        )
        .unwrap();
        assert_matrix_close(&result, &[&[1.0, 0.0], &[0.0, 0.0]]);
    }

    #[test]
    fn complex_vectors_match_python() {
        let result = cosine_similarity_batch(
            &rows(&[&[1.0, 1.0, 0.0], &[0.0, 1.0, 1.0]]),
            &rows(&[&[1.0, 0.0, 1.0]]),
        )
        .unwrap();
        assert_matrix_close(&result, &[&[0.5], &[0.5]]);
    }

    #[test]
    fn scaled_and_negative_vectors_match_python() {
        let result = cosine_similarity_batch(
            &rows(&[&[2.0, 0.0, 0.0], &[1.0, 1.0, 1.0]]),
            &rows(&[&[5.0, 0.0, 0.0], &[3.0, 0.0, 0.0]]),
        )
        .unwrap();
        assert_matrix_close(
            &result,
            &[&[1.0, 1.0], &[0.5773502691896258, 0.5773502691896258]],
        );

        let result = cosine_similarity_batch(
            &rows(&[&[1.0, 0.0], &[-1.0, 0.0]]),
            &rows(&[&[-1.0, 0.0], &[1.0, 1.0]]),
        )
        .unwrap();
        assert_matrix_close(
            &result,
            &[&[-1.0, 0.7071067811865475], &[1.0, -0.7071067811865475]],
        );

        let result = cosine_similarity_batch(&rows(&[&[3.0, 4.0]]), &rows(&[&[4.0, 3.0]])).unwrap();
        assert_matrix_close(&result, &[&[0.96]]);
    }

    #[test]
    fn zero_norms_are_nan_and_ineligible() {
        let result = cosine_similarity_batch(
            &rows(&[&[0.0, 0.0], &[1.0, 0.0]]),
            &rows(&[&[1.0, 0.0], &[0.0, 1.0]]),
        )
        .unwrap();
        assert_matrix_close(&result, &[&[f64::NAN, f64::NAN], &[1.0, 0.0]]);
        // NaN never meets a relevance threshold, even a zero or negative one.
        assert_eq!(result[0][0].partial_cmp(&0.0), None);
        assert_eq!(result[0][0].partial_cmp(&-1.0), None);

        let result = cosine_similarity_batch(
            &rows(&[&[1.0, 0.0], &[0.0, 1.0]]),
            &rows(&[&[0.0, 0.0], &[1.0, 1.0]]),
        )
        .unwrap();
        assert_matrix_close(
            &result,
            &[
                &[f64::NAN, 0.7071067811865475],
                &[f64::NAN, 0.7071067811865475],
            ],
        );

        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]).unwrap(), None);
        assert_eq!(cosine_similarity(&[1.0, 0.0], &[0.0, 0.0]).unwrap(), None);
        assert_eq!(cosine_similarity(&[], &[]).unwrap(), None);
        let value = cosine_similarity(&[3.0, 4.0], &[4.0, 3.0])
            .unwrap()
            .unwrap();
        assert!((value - 0.96).abs() <= 1e-12);
    }

    #[test]
    fn mismatched_dimensions_are_reported() {
        assert_eq!(
            cosine_similarity_batch(&rows(&[&[1.0, 0.0, 0.0]]), &rows(&[&[1.0, 0.0]])),
            Err(CompressError::DimensionMismatch {
                left_dim: 3,
                right_dim: 2,
            })
        );
        assert_eq!(
            cosine_similarity(&[1.0, 2.0], &[1.0]),
            Err(CompressError::DimensionMismatch {
                left_dim: 2,
                right_dim: 1,
            })
        );
        // Ragged rows within one matrix disagree in dimension.
        assert_eq!(
            cosine_similarity_batch(
                &rows(&[&[1.0, 0.0], &[1.0, 0.0, 0.0]]),
                &rows(&[&[1.0, 0.0]])
            ),
            Err(CompressError::DimensionMismatch {
                left_dim: 2,
                right_dim: 3,
            })
        );
        assert_eq!(
            cosine_similarity_batch(&rows(&[&[1.0, 0.0]]), &rows(&[&[1.0, 0.0], &[1.0]])),
            Err(CompressError::DimensionMismatch {
                left_dim: 2,
                right_dim: 1,
            })
        );
    }

    #[test]
    fn empty_matrices_keep_their_shape() {
        assert_eq!(
            cosine_similarity_batch(&[], &rows(&[&[1.0]])).unwrap(),
            Vec::<Vec<f64>>::new()
        );
        assert_eq!(
            cosine_similarity_batch(&rows(&[&[1.0], &[0.0]]), &[]).unwrap(),
            vec![Vec::<f64>::new(), Vec::<f64>::new()]
        );
        assert_eq!(
            cosine_similarity_batch(&[], &[]).unwrap(),
            Vec::<Vec<f64>>::new()
        );
    }

    // -- R49: wiring over the similarity batch --------------------

    use super::super::Compressor;
    use crate::model::transport::test_support::{http_response, serve_once};
    use serde_json::json;
    use std::sync::Mutex;
    use std::time::Duration;

    /// Embeds by text lookup: queries/titles by their literal text,
    /// documents by position, recording every call so tests can
    /// verify the batch goes out in chunk order.
    struct FakeProvider {
        query_vectors: Vec<(String, Vec<f64>)>,
        document_vectors: Vec<Vec<f64>>,
        calls: Arc<Mutex<Vec<String>>>,
        document_inputs: Arc<Mutex<Vec<Vec<String>>>>,
    }

    #[async_trait::async_trait]
    impl EmbeddingProvider for FakeProvider {
        async fn embed_query(&self, text: &str) -> Result<Vec<f64>, CompressError> {
            self.calls.lock().unwrap().push(format!("query:{text}"));
            self.query_vectors
                .iter()
                .find(|(candidate, _)| candidate == text)
                .map(|(_, vector)| vector.clone())
                .ok_or_else(|| CompressError::DimensionMismatch {
                    left_dim: 0,
                    right_dim: 0,
                })
        }

        async fn embed_documents(
            &self,
            documents: &[String],
        ) -> Result<Vec<Vec<f64>>, CompressError> {
            self.document_inputs
                .lock()
                .unwrap()
                .push(documents.to_vec());
            Ok(self.document_vectors.clone())
        }
    }

    type StringCalls = Arc<Mutex<Vec<String>>>;
    type DocumentInputCalls = Arc<Mutex<Vec<Vec<String>>>>;

    fn fake_compressor(
        query_vectors: Vec<(String, Vec<f64>)>,
        document_vectors: Vec<Vec<f64>>,
        threshold: f64,
    ) -> (EmbeddingCompressor, StringCalls, DocumentInputCalls) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let document_inputs = Arc::new(Mutex::new(Vec::new()));
        let provider = FakeProvider {
            query_vectors,
            document_vectors,
            calls: calls.clone(),
            document_inputs: document_inputs.clone(),
        };
        (
            EmbeddingCompressor::with_provider(
                Arc::new(provider),
                threshold,
                "text-embedding-3-large",
            ),
            calls,
            document_inputs,
        )
    }

    #[test]
    fn rank_uses_max_of_query_and_title_descending() {
        // Query direction is +x, title direction is +y. Chunk 0 is
        // query-strong (cos ~0.93), chunk 1 is title-strong
        // (cos ~0.96), chunk 2 spreads across a third axis so its
        // best cosine (~0.58) stays below the threshold.
        let chunks_emb = rows(&[&[1.0, 0.4, 0.0], &[0.3, 1.0, 0.0], &[1.0, 1.0, 1.0]]);
        let ranked =
            rank_relevant_indices(&chunks_emb, &[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0], 0.7).unwrap();
        assert_eq!(ranked, vec![1, 0]);
    }

    #[test]
    fn rank_threshold_is_inclusive_and_ties_keep_batch_order() {
        // cos([1,1,1,1], [1,0,0,0]) is exactly 0.5.
        let chunks_emb = rows(&[
            &[1.0, 1.0, 1.0, 1.0],
            &[1.0, 1.0, 1.0, 1.0],
            &[0.0, 1.0, 0.0, 0.0],
        ]);
        let ranked = rank_relevant_indices(
            &chunks_emb,
            &[1.0, 0.0, 0.0, 0.0],
            &[1.0, 0.0, 0.0, 0.0],
            0.5,
        )
        .unwrap();
        assert_eq!(ranked, vec![0, 1]);
        let ranked = rank_relevant_indices(
            &chunks_emb,
            &[1.0, 0.0, 0.0, 0.0],
            &[1.0, 0.0, 0.0, 0.0],
            0.51,
        )
        .unwrap();
        assert_eq!(ranked, Vec::<usize>::new());
    }

    #[test]
    fn rank_zero_norm_query_poisons_max_like_numpy() {
        // Query is zero-norm (NaN column); title similarity is 1.0
        // but NumPy's max propagates NaN, so nothing qualifies at
        // any threshold, matching the Python baseline.
        let chunks_emb = rows(&[&[1.0, 0.0]]);
        let ranked = rank_relevant_indices(&chunks_emb, &[0.0, 0.0], &[1.0, 0.0], -1.0).unwrap();
        assert_eq!(ranked, Vec::<usize>::new());
        // Zero-norm chunk is likewise ineligible.
        let chunks_emb = rows(&[&[0.0, 0.0], &[1.0, 0.0]]);
        let ranked = rank_relevant_indices(&chunks_emb, &[1.0, 0.0], &[1.0, 0.0], 0.0).unwrap();
        assert_eq!(ranked, vec![1]);
    }

    #[test]
    fn rank_dimension_mismatch_is_reported() {
        let chunks_emb = rows(&[&[1.0, 0.0, 0.0]]);
        assert_eq!(
            rank_relevant_indices(&chunks_emb, &[1.0, 0.0], &[1.0, 0.0], 0.0),
            Err(CompressError::DimensionMismatch {
                left_dim: 3,
                right_dim: 2,
            })
        );
    }

    #[tokio::test]
    async fn compressor_preserves_batch_order_and_ranks_by_max() {
        let (compressor, calls, document_inputs) = fake_compressor(
            vec![
                ("the query".to_string(), vec![1.0, 0.0, 0.0]),
                ("the title".to_string(), vec![0.0, 1.0, 0.0]),
            ],
            rows(&[
                &[1.0, 0.3, 0.0],
                &[1.0, 1.0, 1.0],
                &[0.2, 1.0, 0.0],
                &[2.0, 1.0, 2.0],
            ]),
            0.7,
        );
        assert_eq!(compressor.name(), "embedding");
        assert_eq!(compressor.embedding_model(), "text-embedding-3-large");
        let chunks = vec![
            "chunk1".to_string(),
            "chunk2".to_string(),
            "chunk3".to_string(),
            "chunk4".to_string(),
        ];
        let ranked = compressor
            .acompress(&chunks, "the title", "the query")
            .await
            .unwrap();
        // Chunk 2 wins via title similarity, chunk 0 via query.
        assert_eq!(ranked, vec![2, 0]);
        let mut recorded = calls.lock().unwrap().clone();
        recorded.sort();
        assert_eq!(recorded, vec!["query:the query", "query:the title"]);
        assert_eq!(document_inputs.lock().unwrap().as_slice(), &[chunks]);
    }

    #[tokio::test]
    async fn compressor_returns_empty_below_threshold() {
        let (compressor, _, _) = fake_compressor(
            vec![
                ("q".to_string(), vec![1.0, 0.0]),
                ("t".to_string(), vec![0.0, 1.0]),
            ],
            rows(&[&[0.3, 0.4]]),
            0.9,
        );
        let ranked = compressor
            .acompress(&["only".to_string()], "t", "q")
            .await
            .unwrap();
        assert_eq!(ranked, Vec::<usize>::new());
    }

    #[test]
    fn decode_places_vectors_by_index() {
        let response = json!({
            "data": [
                {"index": 2, "embedding": [3.0, 3.0]},
                {"index": 0, "embedding": [1.0, 1.0]},
                {"index": 1, "embedding": [2.0, 2.0]}
            ]
        });
        assert_eq!(
            decode_embeddings_response(&response, 3).unwrap(),
            rows(&[&[1.0, 1.0], &[2.0, 2.0], &[3.0, 3.0]])
        );
        // No index fields: array order is the batch order.
        let response = json!({"data": [{"embedding": [1.0]}, {"embedding": [2.0]}]});
        assert_eq!(
            decode_embeddings_response(&response, 2).unwrap(),
            rows(&[&[1.0], &[2.0]])
        );
    }

    #[test]
    fn decode_rejects_malformed_responses() {
        for (response, expected) in [
            (json!({}), 1),
            (json!({"data": []}), 1),
            (json!({"data": [{"embedding": [1.0]}]}), 2),
            (json!({"data": [{"embedding": ["x"]}]}), 1),
            (json!({"data": [{"index": 1, "embedding": [1.0]}]}), 1),
            (json!({"data": [{"index": -1, "embedding": [1.0]}]}), 1),
            (json!({"data": [{"index": "0", "embedding": [1.0]}]}), 1),
        ] {
            let error = decode_embeddings_response(&response, expected).unwrap_err();
            assert!(
                matches!(
                    &error,
                    CompressError::Service(ServiceError::MalformedResponse { .. })
                ),
                "{error:?} for {response}"
            );
        }
    }

    #[tokio::test]
    async fn transport_provider_posts_indexed_batch_and_single() {
        // Shuffled data array must come back in index order.
        let batch = json!({
            "data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]}
            ]
        })
        .to_string();
        let (addr, captured) = serve_once(http_response(200, &batch), Duration::ZERO).await;
        let transport =
            Arc::new(ModelTransport::from_parts(format!("http://{addr}/v1"), "test-key").unwrap());
        let provider = TransportEmbeddingProvider::new(transport, "embed-model");
        assert_eq!(provider.model(), "embed-model");
        let documents = vec!["first".to_string(), "second".to_string()];
        let vectors = provider.embed_documents(&documents).await.unwrap();
        assert_eq!(vectors, rows(&[&[1.0, 0.0], &[0.0, 1.0]]));
        let captured = captured.await.unwrap();
        assert_eq!(captured.path, "/v1/embeddings");
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("embed-model"));
        assert_eq!(sent["input"], json!(["first", "second"]));

        let single = json!({"data": [{"index": 0, "embedding": [0.5, 0.5]}]}).to_string();
        let (addr, captured) = serve_once(http_response(200, &single), Duration::ZERO).await;
        let transport =
            Arc::new(ModelTransport::from_parts(format!("http://{addr}"), "test-key").unwrap());
        let provider = TransportEmbeddingProvider::new(transport, "embed-model");
        assert_eq!(provider.embed_query("hello").await.unwrap(), vec![0.5, 0.5]);
        assert_eq!(
            provider.embed_documents(&[]).await.unwrap(),
            Vec::<Vec<f64>>::new()
        );
        let captured = captured.await.unwrap();
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["input"], json!("hello"));
    }
}
