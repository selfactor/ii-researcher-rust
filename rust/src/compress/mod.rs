//! Document compression: chunking, budget selection, embedding
//! similarity, and LLM segment parsing.
//!
//! The pure selection, similarity, and parsing helpers in this module are
//! synchronous. The [`Compressor`] trait mirrors the Python
//! `Compressor.acompress(chunks, title, query) -> list[int]` interface
//! (indices sorted by decreasing relevance) as an object-safe async trait.
//! The model-backed implementations are [`EmbeddingCompressor`] and
//! [`LlmCompressor`] (its prompt lives in [`prompt`]);
//! [`ContextCompressor`] runs the configured compressors concurrently
//! over the chunked input, combines their selections with the budget
//! selector in [`select`], and joins the chosen chunks.
//! [`build_context_compressor`] assembles one from runtime/model
//! settings the way the Python `ScrapeClient` constructor does.

pub mod chunks;
pub mod embedding;
pub mod llm;
pub mod prompt;
pub mod segments;
pub mod select;

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

pub use chunks::{clamp_input_words, word_count, RecursiveCharacterSplitter};
pub use embedding::{
    cosine_similarity_batch, EmbeddingCompressor, EmbeddingProvider, TransportEmbeddingProvider,
};
pub use llm::LlmCompressor;
pub use prompt::{
    build_prompt, extract_relevant_segments, Passage, SegmentExtractor, TransportSegmentExtractor,
};
pub use segments::parse_segment_numbers;
pub use select::{select_chunks, select_indices};

use crate::config::{LlmConfig, RuntimeConfig};
use crate::error::ServiceError;
use crate::model::transport::{ModelTransport, TransportConfig};

/// Default `max_output_words` from the Python `ContextCompressor`
/// constructor. Deployment wiring overrides it from runtime config
/// (`COMPRESS_MAX_OUTPUT_WORDS`, default 6500).
pub const DEFAULT_MAX_OUTPUT_WORDS: usize = 4000;
/// Default `max_input_words` from the Python `ContextCompressor` constructor.
pub const DEFAULT_MAX_INPUT_WORDS: usize = 16000;
/// Default `chunk_size` from the Python `ContextCompressor` constructor.
pub const DEFAULT_CHUNK_SIZE: usize = 1000;
/// Default `chunk_overlap` from the Python `ContextCompressor` constructor.
pub const DEFAULT_CHUNK_OVERLAP: usize = 0;

/// Errors raised by the pure compressor helpers.
#[derive(Debug, Clone, PartialEq)]
pub enum CompressError {
    /// `chunk_overlap` exceeded `chunk_size` (LangChain validation).
    InvalidChunkConfig {
        chunk_size: usize,
        chunk_overlap: usize,
    },
    /// A compressor selected a chunk index outside the chunk list.
    /// The Python pipeline asserts selections are subsets of all chunks;
    /// this is the typed equivalent.
    IndexOutOfRange { index: usize, num_chunks: usize },
    /// Embedding rows with mismatched dimensions.
    DimensionMismatch { left_dim: usize, right_dim: usize },
    /// A segment token that is neither an integer nor an integer range.
    /// `token` is the offending comma-separated part, verbatim.
    InvalidSegment { token: String },
    /// No compressor could be built from the settings. Mirrors the
    /// `ValueError` raised by the Python `ScrapeClient` constructor
    /// when neither an embedding nor an LLM compressor is configured.
    NoCompressorsAvailable,
    /// A model-backed compressor failure (transport, upstream, or
    /// malformed model response) surfaced through the shared service
    /// error type.
    Service(crate::error::ServiceError),
}

impl fmt::Display for CompressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompressError::InvalidChunkConfig {
                chunk_size,
                chunk_overlap,
            } => write!(
                f,
                "Got a larger chunk overlap ({chunk_overlap}) than chunk size \
                 ({chunk_size}), should be smaller."
            ),
            CompressError::IndexOutOfRange { index, num_chunks } => write!(
                f,
                "Compressor result index {index} is not a subset of all \
                 chunks 0..{num_chunks}"
            ),
            CompressError::DimensionMismatch {
                left_dim,
                right_dim,
            } => write!(
                f,
                "embedding dimension mismatch: left dimension {left_dim} \
                 does not match right dimension {right_dim}"
            ),
            CompressError::InvalidSegment { token } => {
                write!(f, "invalid segment number or range: {token:?}")
            }
            CompressError::NoCompressorsAvailable => {
                write!(
                    f,
                    "No compressors available. Please check your configuration."
                )
            }
            CompressError::Service(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for CompressError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CompressError::Service(error) => Some(error),
            _ => None,
        }
    }
}

impl From<crate::error::ServiceError> for CompressError {
    fn from(error: crate::error::ServiceError) -> Self {
        CompressError::Service(error)
    }
}

impl From<CompressError> for crate::error::ServiceError {
    fn from(err: CompressError) -> Self {
        match err {
            CompressError::Service(error) => error,
            CompressError::InvalidChunkConfig { .. } => {
                crate::error::ServiceError::config(err.to_string())
            }
            CompressError::NoCompressorsAvailable => {
                crate::error::ServiceError::config(err.to_string())
            }
            other => crate::error::ServiceError::input(other.to_string()),
        }
    }
}

/// A compressor selects relevant chunk indices, sorted by decreasing
/// relevance. Mirrors the Python `Compressor` abstract base class.
pub trait Compressor: Send + Sync {
    /// Short stable name (`"embedding"`, `"llm"`, ...) used in
    /// diagnostics and pipeline wiring checks.
    fn name(&self) -> &'static str {
        "compressor"
    }

    fn acompress<'a>(
        &'a self,
        chunks: &'a [String],
        title: &'a str,
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<usize>, CompressError>> + Send + 'a>>;
}

/// Adapter turning a plain closure into a [`Compressor`].
pub struct FnCompressor<F>(pub F);

impl<F> Compressor for FnCompressor<F>
where
    F: for<'a> Fn(&'a [String], &'a str, &'a str) -> Vec<usize> + Send + Sync,
{
    fn acompress<'a>(
        &'a self,
        chunks: &'a [String],
        title: &'a str,
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<usize>, CompressError>> + Send + 'a>> {
        Box::pin(async move { Ok((self.0)(chunks, title, query)) })
    }
}

/// Chunking configuration and input clamping from the Python
/// `ContextCompressor` constructor, plus the compressors it runs.
/// Selecting and joining chunks from compressor results lives in
/// [`select`]; [`ContextCompressor::acompress`] runs every
/// configured compressor concurrently (in the Python
/// `asyncio.gather` order) and hands the kept selections, in
/// compressor order, to the selector.
pub struct ContextCompressor {
    compressors: Vec<Arc<dyn Compressor>>,
    max_output_words: usize,
    max_input_words: usize,
    chunk_size: usize,
    chunk_overlap: usize,
}

/// Pipelines compare by chunking/budget configuration and
/// compressor order (by name); the compressor objects themselves
/// have no equality.
impl PartialEq for ContextCompressor {
    fn eq(&self, other: &Self) -> bool {
        self.max_output_words == other.max_output_words
            && self.max_input_words == other.max_input_words
            && self.chunk_size == other.chunk_size
            && self.chunk_overlap == other.chunk_overlap
            && self.compressor_names() == other.compressor_names()
    }
}

impl Eq for ContextCompressor {}

impl fmt::Debug for ContextCompressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContextCompressor")
            .field(
                "compressors",
                &self
                    .compressors
                    .iter()
                    .map(|compressor| compressor.name())
                    .collect::<Vec<_>>(),
            )
            .field("max_output_words", &self.max_output_words)
            .field("max_input_words", &self.max_input_words)
            .field("chunk_size", &self.chunk_size)
            .field("chunk_overlap", &self.chunk_overlap)
            .finish()
    }
}

impl Default for ContextCompressor {
    fn default() -> Self {
        Self {
            compressors: Vec::new(),
            max_output_words: DEFAULT_MAX_OUTPUT_WORDS,
            max_input_words: DEFAULT_MAX_INPUT_WORDS,
            chunk_size: DEFAULT_CHUNK_SIZE,
            chunk_overlap: DEFAULT_CHUNK_OVERLAP,
        }
    }
}

impl ContextCompressor {
    /// Chunking-only constructor kept for existing callers: no
    /// compressors are attached, so [`ContextCompressor::acompress`]
    /// selects nothing. Fails when `chunk_overlap > chunk_size`.
    /// Wiring that runs real compressors uses
    /// [`ContextCompressor::with_compressors`] or
    /// [`build_context_compressor`].
    pub fn new(
        max_output_words: usize,
        max_input_words: usize,
        chunk_size: usize,
        chunk_overlap: usize,
    ) -> Result<Self, CompressError> {
        // Validate through the splitter constructor.
        RecursiveCharacterSplitter::new(chunk_size, chunk_overlap)?;
        Ok(Self {
            compressors: Vec::new(),
            max_output_words,
            max_input_words,
            chunk_size,
            chunk_overlap,
        })
    }

    /// Full pipeline constructor mirroring the Python
    /// `ContextCompressor(compressors, max_output_words,
    /// max_input_words, chunk_size, chunk_overlap)` argument order.
    /// Fails when `chunk_overlap > chunk_size`. An empty compressor
    /// list is accepted here (the degenerate pipeline selects
    /// nothing); [`build_context_compressor`] rejects it the way the
    /// Python `ScrapeClient` constructor does.
    pub fn with_compressors(
        compressors: Vec<Arc<dyn Compressor>>,
        max_output_words: usize,
        max_input_words: usize,
        chunk_size: usize,
        chunk_overlap: usize,
    ) -> Result<Self, CompressError> {
        RecursiveCharacterSplitter::new(chunk_size, chunk_overlap)?;
        Ok(Self {
            compressors,
            max_output_words,
            max_input_words,
            chunk_size,
            chunk_overlap,
        })
    }

    /// Compressors this pipeline runs, in run order.
    pub fn compressors(&self) -> &[Arc<dyn Compressor>] {
        &self.compressors
    }

    /// Names of the configured compressors, in run order.
    pub fn compressor_names(&self) -> Vec<&'static str> {
        self.compressors
            .iter()
            .map(|compressor| compressor.name())
            .collect()
    }

    pub fn max_output_words(&self) -> usize {
        self.max_output_words
    }

    pub fn max_input_words(&self) -> usize {
        self.max_input_words
    }

    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    pub fn chunk_overlap(&self) -> usize {
        self.chunk_overlap
    }

    /// Clamp `context` to the first `max_input_words` words, as in
    /// `ContextCompressor.acompress`.
    pub fn clamp_input(&self, context: &str) -> String {
        clamp_input_words(context, self.max_input_words)
    }

    /// Clamp `context` by words, then split it with the configured
    /// recursive character splitter.
    pub fn chunk_context(&self, context: &str) -> Vec<String> {
        let clamped = self.clamp_input(context);
        // `new` already validated overlap <= size.
        let splitter = RecursiveCharacterSplitter::new(self.chunk_size, self.chunk_overlap)
            .expect("chunk config validated at construction");
        splitter.split_text(&clamped)
    }

    /// Compress `context` for `query`/`title`: clamp and chunk the
    /// input, run every configured compressor concurrently, then
    /// join the chunks the budget selector keeps, in document
    /// order. Mirrors `ContextCompressor.acompress`. The compressor
    /// futures are joined in place with ordered `try_join_all`
    /// (results kept in compressor order like `asyncio.gather`, but
    /// never spawned): dropping this future — run deadline or
    /// disconnect cancellation — or the first compressor error
    /// drops every sibling future, so no provider request outlives
    /// the run. A pipeline with no compressors selects nothing and
    /// returns an empty string; a compressor selection outside the
    /// chunk list is the typed [`CompressError::IndexOutOfRange`]
    /// instead of the Python subset assertion.
    pub async fn acompress(
        &self,
        context: &str,
        title: &str,
        query: &str,
    ) -> Result<String, CompressError> {
        let chunks = self.chunk_context(context);
        if self.compressors.is_empty() {
            return Ok(String::new());
        }
        let futures: Vec<_> = self
            .compressors
            .iter()
            .map(|compressor| compressor.acompress(&chunks, title, query))
            .collect();
        let compressor_results = futures_util::future::try_join_all(futures).await?;
        select::select_chunks(&chunks, &compressor_results, self.max_output_words)
    }
}

/// Convert a signed runtime word budget to `usize`, rejecting
/// negatives as a configuration error for `key`.
fn word_budget(value: i64, key: &'static str) -> Result<usize, CompressError> {
    usize::try_from(value).map_err(|_| {
        CompressError::Service(ServiceError::config_invalid(
            key,
            format!("{value} must not be negative"),
        ))
    })
}

/// Assemble a compression pipeline from runtime settings through
/// `transport`, mirroring the Python `ScrapeClient` constructor:
/// an embedding compressor is included when the embedding model
/// name is non-blank, an LLM compressor is appended when
/// `USE_LLM_COMPRESSOR` is set (using the `FAST_LLM` selection),
/// raw/output word budgets come from `COMPRESS_MAX_*_WORDS`, and
/// chunking keeps the Python defaults. No available compressor is
/// [`CompressError::NoCompressorsAvailable`], and an enabled LLM
/// compressor without a `FAST_LLM` model is a configuration error.
pub fn build_context_compressor(
    runtime: &RuntimeConfig,
    transport: Arc<ModelTransport>,
    fast_llm: Option<String>,
) -> Result<ContextCompressor, CompressError> {
    let mut compressors: Vec<Arc<dyn Compressor>> = Vec::new();
    if !runtime
        .compress_embedding_model
        .trim_matches(chunks::is_python_whitespace)
        .is_empty()
    {
        compressors.push(Arc::new(EmbeddingCompressor::with_transport(
            transport.clone(),
            runtime.compress_similarity_threshold,
            runtime.compress_embedding_model.clone(),
        )));
    }
    if runtime.use_llm_compressor {
        let model = fast_llm.filter(|model| !model.is_empty()).ok_or_else(|| {
            CompressError::Service(ServiceError::config(
                "USE_LLM_COMPRESSOR is set but FAST_LLM is not configured",
            ))
        })?;
        compressors.push(Arc::new(LlmCompressor::new(transport, model)));
    }
    if compressors.is_empty() {
        return Err(CompressError::NoCompressorsAvailable);
    }
    ContextCompressor::with_compressors(
        compressors,
        word_budget(
            runtime.compress_max_output_words,
            "COMPRESS_MAX_OUTPUT_WORDS",
        )?,
        word_budget(runtime.compress_max_input_words, "COMPRESS_MAX_INPUT_WORDS")?,
        DEFAULT_CHUNK_SIZE,
        DEFAULT_CHUNK_OVERLAP,
    )
}

/// [`build_context_compressor`] with a transport built from the
/// model settings (`OPENAI_BASE_URL` / `OPENAI_API_KEY` in `llm`).
pub fn build_context_compressor_from_settings(
    runtime: &RuntimeConfig,
    llm: &LlmConfig,
    fast_llm: Option<String>,
) -> Result<ContextCompressor, CompressError> {
    let transport = Arc::new(ModelTransport::new(TransportConfig::new(
        llm.base_url.clone(),
        llm.api_key.clone(),
    ))?);
    build_context_compressor(runtime, transport, fast_llm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_python_constructor() {
        let cc = ContextCompressor::default();
        assert_eq!(cc.max_output_words(), 4000);
        assert_eq!(cc.max_input_words(), 16000);
        assert_eq!(cc.chunk_size(), 1000);
        assert_eq!(cc.chunk_overlap(), 0);
    }

    #[test]
    fn invalid_overlap_is_rejected() {
        assert_eq!(
            ContextCompressor::new(10, 100, 5, 6),
            Err(CompressError::InvalidChunkConfig {
                chunk_size: 5,
                chunk_overlap: 6,
            })
        );
    }

    #[test]
    fn chunk_context_clamps_by_words_first() {
        let cc = ContextCompressor::new(100, 7, 50, 0).unwrap();
        let long_text = format!("This is a {}with many words.", "word ".repeat(20));
        let chunks = cc.chunk_context(&long_text);
        let words: usize = chunks.iter().map(|c| word_count(c)).sum();
        assert!(words <= 7);
        assert_eq!(chunks.join("\n"), "This is a word word word word");
    }

    #[test]
    fn fn_compressor_satisfies_trait_object() {
        // Compile-time check that the trait is object-safe for the
        // concurrent pipeline; the future itself is not polled here
        // (pipeline tests below poll it for real).
        fn fixed(_chunks: &[String], _title: &str, _query: &str) -> Vec<usize> {
            vec![2, 0]
        }
        let compressor: Box<dyn Compressor> = Box::new(FnCompressor(fixed));
        let _future = compressor.acompress(&[], "", "");
    }

    // -- R53: assembled pipeline -----------------------------------

    use crate::compress::prompt::SegmentExtractor;
    use std::time::Duration;

    fn paragraph(word: &str) -> String {
        format!("This is the {word} paragraph of the sample text.")
    }

    fn sample_context() -> String {
        [
            "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
        ]
        .iter()
        .map(|word| paragraph(word))
        .collect::<Vec<_>>()
        .join("\n\n")
    }

    fn joined(words: &[&str]) -> String {
        words
            .iter()
            .map(|word| paragraph(word))
            .collect::<Vec<_>>()
            .join("\n")
    }

    struct FixedCompressor(Vec<usize>);

    impl Compressor for FixedCompressor {
        fn acompress<'a>(
            &'a self,
            _chunks: &'a [String],
            _title: &'a str,
            _query: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<usize>, CompressError>> + Send + 'a>> {
            let indices = self.0.clone();
            Box::pin(async move { Ok(indices) })
        }
    }

    fn fixed(indices: Vec<usize>) -> Arc<dyn Compressor> {
        Arc::new(FixedCompressor(indices))
    }

    /// Embedding provider that scores chunks containing a marker
    /// word as identical to the query (cosine 1.0) and the rest as
    /// orthogonal (cosine 0.0), so threshold 0.5 selects exactly the
    /// marker chunks in document order.
    struct MarkerProvider {
        markers: Vec<&'static str>,
    }

    #[async_trait::async_trait]
    impl EmbeddingProvider for MarkerProvider {
        async fn embed_query(&self, _text: &str) -> Result<Vec<f64>, CompressError> {
            Ok(vec![1.0, 0.0])
        }

        async fn embed_documents(
            &self,
            documents: &[String],
        ) -> Result<Vec<Vec<f64>>, CompressError> {
            Ok(documents
                .iter()
                .map(|document| {
                    if self.markers.iter().any(|marker| document.contains(marker)) {
                        vec![1.0, 0.0]
                    } else {
                        vec![0.0, 1.0]
                    }
                })
                .collect())
        }
    }

    fn marker_embedding(markers: &[&'static str]) -> Arc<dyn Compressor> {
        Arc::new(EmbeddingCompressor::with_provider(
            Arc::new(MarkerProvider {
                markers: markers.to_vec(),
            }),
            0.5,
            "text-embedding-3-large",
        ))
    }

    struct CannedExtractor(&'static str);

    #[async_trait::async_trait]
    impl SegmentExtractor for CannedExtractor {
        async fn extract(&self, _text: &str, _query: &str) -> Result<String, CompressError> {
            Ok(self.0.to_string())
        }
    }

    fn canned_llm(segments: &'static str) -> Arc<dyn Compressor> {
        Arc::new(LlmCompressor::with_extractor(Arc::new(CannedExtractor(
            segments,
        ))))
    }

    fn pipeline(
        compressors: Vec<Arc<dyn Compressor>>,
        max_output_words: usize,
    ) -> ContextCompressor {
        ContextCompressor::with_compressors(compressors, max_output_words, 1000, 50, 0).unwrap()
    }

    #[tokio::test]
    async fn embedding_only_pipeline_selects_and_joins() {
        let cc = pipeline(vec![marker_embedding(&["first", "third"])], 10000);
        let result = cc
            .acompress(&sample_context(), "Sample Text", "relevant information")
            .await
            .unwrap();
        assert_eq!(result, joined(&["first", "third"]));
    }

    #[tokio::test]
    async fn llm_only_pipeline_returns_document_order() {
        // Relevance order 3,1 still joins in document order.
        let cc = pipeline(vec![canned_llm("3,1")], 10000);
        let result = cc
            .acompress(&sample_context(), "Sample Text", "relevant information")
            .await
            .unwrap();
        assert_eq!(result, joined(&["first", "third"]));
    }

    #[tokio::test]
    async fn combined_pipeline_unions_selections() {
        let cc = pipeline(
            vec![marker_embedding(&["first", "third"]), canned_llm("2,4")],
            10000,
        );
        assert_eq!(cc.compressor_names(), vec!["embedding", "llm"]);
        let result = cc
            .acompress(&sample_context(), "Sample Text", "relevant information")
            .await
            .unwrap();
        assert_eq!(result, joined(&["first", "second", "third", "fourth"]));
    }

    #[tokio::test]
    async fn combined_pipeline_budget_ranks_disagreements() {
        // Python disagreeing-compressors golden: budget 18 keeps
        // chunks 0 and 3 (tied rank sums, stable by index).
        let cc = pipeline(
            vec![
                marker_embedding(&["first", "second", "third"]),
                canned_llm("4,5,6"),
            ],
            18,
        );
        let result = cc
            .acompress(&sample_context(), "Sample Text", "relevant information")
            .await
            .unwrap();
        assert_eq!(result, joined(&["first", "fourth"]));
    }

    #[tokio::test]
    async fn no_compressor_pipeline_selects_nothing() {
        let cc = pipeline(vec![], 10000);
        assert_eq!(cc.acompress(&sample_context(), "T", "Q").await.unwrap(), "");
        let cc = ContextCompressor::new(100, 1000, 50, 0).unwrap();
        assert_eq!(cc.acompress(&sample_context(), "T", "Q").await.unwrap(), "");
        assert!(cc.compressors().is_empty());
    }

    #[tokio::test]
    async fn pipeline_runs_compressors_concurrently() {
        struct BarrierCompressor {
            barrier: Arc<tokio::sync::Barrier>,
            indices: Vec<usize>,
        }

        impl Compressor for BarrierCompressor {
            fn acompress<'a>(
                &'a self,
                _chunks: &'a [String],
                _title: &'a str,
                _query: &'a str,
            ) -> Pin<Box<dyn Future<Output = Result<Vec<usize>, CompressError>> + Send + 'a>>
            {
                let barrier = self.barrier.clone();
                let indices = self.indices.clone();
                Box::pin(async move {
                    barrier.wait().await;
                    Ok(indices)
                })
            }
        }

        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let compressors: Vec<Arc<dyn Compressor>> = vec![
            Arc::new(BarrierCompressor {
                barrier: barrier.clone(),
                indices: vec![0],
            }),
            Arc::new(BarrierCompressor {
                barrier,
                indices: vec![1],
            }),
        ];
        let cc = pipeline(compressors, 10000);
        // A sequential pipeline deadlocks on the barrier and times out.
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            cc.acompress(&sample_context(), "T", "Q"),
        )
        .await
        .expect("compressors must run concurrently")
        .unwrap();
        assert_eq!(result, joined(&["first", "second"]));
    }

    /// Compressor that never completes; its in-flight future (and
    /// the guard inside it) is dropped only if the pipeline drops
    /// the sibling future instead of detaching it.
    struct PendingCompressor {
        dropped: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Compressor for PendingCompressor {
        fn acompress<'a>(
            &'a self,
            _chunks: &'a [String],
            _title: &'a str,
            _query: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<usize>, CompressError>> + Send + 'a>> {
            struct DropFlag(Arc<std::sync::atomic::AtomicBool>);

            impl Drop for DropFlag {
                fn drop(&mut self) {
                    self.0.store(true, std::sync::atomic::Ordering::SeqCst);
                }
            }

            let dropped = self.dropped.clone();
            Box::pin(async move {
                let _guard = DropFlag(dropped);
                std::future::pending::<()>().await;
                Ok(Vec::new())
            })
        }
    }

    struct FailingCompressor;

    impl Compressor for FailingCompressor {
        fn acompress<'a>(
            &'a self,
            _chunks: &'a [String],
            _title: &'a str,
            _query: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<usize>, CompressError>> + Send + 'a>> {
            Box::pin(async move {
                Err(CompressError::InvalidSegment {
                    token: "boom".to_string(),
                })
            })
        }
    }

    #[tokio::test]
    async fn pipeline_cancellation_drops_pending_siblings() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let dropped = Arc::new(AtomicBool::new(false));
        let cc = pipeline(
            vec![
                Arc::new(PendingCompressor {
                    dropped: dropped.clone(),
                }),
                fixed(vec![0]),
            ],
            10000,
        );
        // Deadline/disconnect cancellation drops the whole
        // acompress future; the pending sibling must be dropped
        // with it, not detached onto its own task.
        let result = tokio::time::timeout(
            Duration::from_millis(100),
            cc.acompress(&sample_context(), "T", "Q"),
        )
        .await;
        assert!(result.is_err(), "pending pipeline must time out");
        assert!(
            dropped.load(Ordering::SeqCst),
            "pending sibling future must be dropped on cancellation"
        );
    }

    #[tokio::test]
    async fn pipeline_first_error_drops_pending_siblings() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let dropped = Arc::new(AtomicBool::new(false));
        let cc = pipeline(
            vec![
                Arc::new(PendingCompressor {
                    dropped: dropped.clone(),
                }),
                Arc::new(FailingCompressor),
            ],
            10000,
        );
        let error = tokio::time::timeout(
            Duration::from_secs(5),
            cc.acompress(&sample_context(), "T", "Q"),
        )
        .await
        .expect("first error must return promptly, not hang")
        .unwrap_err();
        assert_eq!(
            error,
            CompressError::InvalidSegment {
                token: "boom".to_string()
            }
        );
        assert!(
            dropped.load(Ordering::SeqCst),
            "pending sibling future must be dropped on first error"
        );
    }

    #[tokio::test]
    async fn pipeline_rejects_out_of_range_selection_typed() {
        let cc = pipeline(vec![fixed(vec![99])], 10000);
        let error = cc.acompress(&sample_context(), "T", "Q").await.unwrap_err();
        assert_eq!(
            error,
            CompressError::IndexOutOfRange {
                index: 99,
                num_chunks: 8,
            }
        );
    }

    #[tokio::test]
    async fn pipeline_clamps_input_and_handles_empty() {
        let cc = ContextCompressor::with_compressors(vec![fixed(vec![0])], 100, 7, 50, 0).unwrap();
        let long_text = format!("This is a {}with many words.", "word ".repeat(20));
        let result = cc.acompress(&long_text, "Long Text", "Q").await.unwrap();
        assert!(result.split_whitespace().count() <= 7, "{result:?}");

        let cc = pipeline(vec![marker_embedding(&["first"])], 10000);
        assert_eq!(cc.acompress("", "Empty", "Q").await.unwrap(), "");
    }

    fn dummy_transport() -> Arc<ModelTransport> {
        Arc::new(ModelTransport::from_parts("http://127.0.0.1:9", "test-key").unwrap())
    }

    #[test]
    fn factory_covers_embedding_llm_combined_and_none() {
        // Embedding-only: Python defaults (model set, LLM off).
        let runtime = RuntimeConfig::default();
        let cc = build_context_compressor(&runtime, dummy_transport(), None).unwrap();
        assert_eq!(cc.compressor_names(), vec!["embedding"]);
        assert_eq!(cc.max_output_words(), 6500);
        assert_eq!(cc.max_input_words(), 32000);
        assert_eq!(cc.chunk_size(), DEFAULT_CHUNK_SIZE);

        // LLM-only: blank embedding model (Python strip check).
        let runtime = RuntimeConfig {
            compress_embedding_model: "   ".to_string(),
            use_llm_compressor: true,
            ..Default::default()
        };
        let cc =
            build_context_compressor(&runtime, dummy_transport(), Some("fast-model".to_string()))
                .unwrap();
        assert_eq!(cc.compressor_names(), vec!["llm"]);

        // Combined keeps Python order: embedding first, LLM appended.
        let runtime = RuntimeConfig {
            use_llm_compressor: true,
            ..Default::default()
        };
        let cc =
            build_context_compressor(&runtime, dummy_transport(), Some("fast-model".to_string()))
                .unwrap();
        assert_eq!(cc.compressor_names(), vec!["embedding", "llm"]);

        // No compressor: the Python ScrapeClient ValueError, typed.
        let runtime = RuntimeConfig {
            compress_embedding_model: String::new(),
            ..Default::default()
        };
        let error = build_context_compressor(&runtime, dummy_transport(), None).unwrap_err();
        assert_eq!(error, CompressError::NoCompressorsAvailable);
        assert_eq!(
            error.to_string(),
            "No compressors available. Please check your configuration."
        );
        assert_eq!(ServiceError::from(error).kind(), "config");
    }

    #[test]
    fn factory_requires_fast_llm_and_non_negative_budgets() {
        let runtime = RuntimeConfig {
            use_llm_compressor: true,
            ..Default::default()
        };
        let error = build_context_compressor(&runtime, dummy_transport(), None).unwrap_err();
        assert!(matches!(
            &error,
            CompressError::Service(ServiceError::Config { .. })
        ));
        assert!(error.to_string().contains("FAST_LLM"), "{error}");
        let error =
            build_context_compressor(&runtime, dummy_transport(), Some(String::new())).unwrap_err();
        assert!(error.to_string().contains("FAST_LLM"), "{error}");

        let runtime = RuntimeConfig {
            compress_max_output_words: -1,
            ..Default::default()
        };
        let error = build_context_compressor(&runtime, dummy_transport(), None).unwrap_err();
        assert!(
            matches!(&error, CompressError::Service(ServiceError::Config { key: Some(key), .. }) if key == "COMPRESS_MAX_OUTPUT_WORDS")
        );
    }

    #[test]
    fn factory_from_settings_uses_llm_config_transport() {
        let runtime = RuntimeConfig::default();
        let llm = LlmConfig::default();
        let cc = build_context_compressor_from_settings(&runtime, &llm, None).unwrap();
        assert_eq!(cc.compressor_names(), vec!["embedding"]);
    }
}
