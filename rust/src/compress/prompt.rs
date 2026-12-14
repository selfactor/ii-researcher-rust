//! LLM compression prompt and segment extraction (R51).
//!
//! Ports `extract_relevant_segments` from
//! `ii_researcher/tool_clients/compressor/compressor_client.py`: a
//! single user message carrying the numbered-passage instructions
//! with the passage text and query interpolated verbatim, sent to
//! the `FAST_LLM` model at temperature 0.0 with a JSON-object
//! response format. The first choice's content is parsed as JSON
//! and its `segment_list` string returned. Content that is not
//! valid JSON yields an empty string, matching the Python handler
//! that logs the decode error and returns `""`; a missing choice, a
//! missing or non-string `segment_list`, or a transport failure is
//! surfaced through the typed error instead of the Python
//! `IndexError`/`KeyError`/`AttributeError`.
//!
//! Python builds a dedicated client per call with a 30 second
//! timeout and two retries. The Rust port sends through the shared
//! [`ModelTransport`], whose configured timeout (600s SDK default)
//! and retry policy (two retries by default, matching the SDK)
//! apply instead; selection of the model stays call-time through
//! the `FAST_LLM` value handed to the extractor.

use std::sync::Arc;

use serde_json::{json, Value};

use super::chunks::is_python_whitespace;
use super::CompressError;
use crate::error::ServiceError;
use crate::model::transport::ModelTransport;

/// Environment key holding the fast compressor model (`FAST_LLM`).
pub const FAST_LLM_ENV_KEY: &str = "FAST_LLM";

/// Context attached to decode failures from this module.
pub const CONTEXT: &str = "llm segment extraction";

/// A numbered passage plus the query it is judged against, mirroring
/// the Python `Passage` TypedDict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Passage<'a> {
    /// Numbered passage text, for example `"<#1#> chunk one ..."`.
    pub text: &'a str,
    /// Query the segments are scored against.
    pub query: &'a str,
}

impl<'a> Passage<'a> {
    /// Build a passage from its text and query.
    pub fn new(text: &'a str, query: &'a str) -> Self {
        Passage { text, query }
    }
}

/// Render the compressor prompt for `text` and `query`, byte for
/// byte as the Python f-string renders it (including the
/// four-space indents and whitespace-only lines).
pub fn build_prompt(text: &str, query: &str) -> String {
    let mut prompt = String::with_capacity(text.len() + query.len() + 1024);
    prompt.push_str(
        "You are an AI assistant specialized in analyzing text passages and extracting relevant segment numbers based on queries.\n    \
         Given a PASSAGE containing segments numbered as <#1#>, <#2#>, <#3#>, etc., and a QUERY,\n    \
         your task is to extract ONLY the segment numbers from the PASSAGE that are RELEVANT to the QUERY or USEFUL for the process of compressing the text.\n    \
         Guidelines:\n    \
         1. Analyze each segment carefully for relevance to the query\n    \
         2. Include only segments that directly answer or relate to the query, or are USEFUL for the process of compressing the text\n    \
         3. Present the segments in a comma-separated format, using ranges when appropriate\n    \
         4. Use hyphens to indicate ranges (e.g. \"1-3\" for segments 1, 2, and 3)\n    \
         5. Sort the segments by decreasing relevance\n    \
         6. If no segments are relevant, return an empty string\n    \
         7. If the passage contains code, return the full code section to the end of the code block\n    \
         8. Note that redundant are preferred over wrong ignoring\n\n    \
         PASSAGE:\n    ",
    );
    prompt.push_str(text);
    prompt.push_str(
        "\n    \n    \
         QUERY:\n    ",
    );
    prompt.push_str(query);
    prompt.push_str(
        "\n    \n    \
         Respond with just a comma-separated list of segment numbers or ranges (e.g. \"1,3,5-7\").\n        \
         {\n        \
         \"segment_list\": \"1,3,5-7\"\n    \
         }\n    ",
    );
    prompt
}

/// Render the prompt for a [`Passage`].
pub fn build_prompt_for_passage(passage: &Passage<'_>) -> String {
    build_prompt(passage.text, passage.query)
}

/// Build the chat-completions body for one extraction request: the
/// `FAST_LLM` model, temperature 0.0, JSON-object response format,
/// and the single user message carrying the rendered prompt.
pub fn segment_request_body(model: &str, prompt: &str) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    })
}

fn malformed(detail: impl Into<String>) -> CompressError {
    CompressError::Service(ServiceError::malformed_response(CONTEXT, detail))
}

/// Decode the first choice of a chat-completions response into its
/// `segment_list` string.
///
/// Invalid JSON content yields `Ok("")`, mirroring the Python
/// `JSONDecodeError` handler. A response with no choices, a first
/// choice without text content, or a JSON value without a string
/// `segment_list` field is a typed malformed-response error.
pub fn decode_segment_list(response: &Value) -> Result<String, CompressError> {
    let choice = response
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| malformed("response has no choices"))?;
    let content = choice
        .get("message")
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str)
        .ok_or_else(|| malformed("first choice message content is missing or not text"))?;
    let trimmed = content.trim_matches(is_python_whitespace);
    let parsed: Value = match serde_json::from_str(trimmed) {
        Ok(parsed) => parsed,
        Err(_) => return Ok(String::new()),
    };
    match parsed.get("segment_list") {
        Some(Value::String(segment_list)) => Ok(segment_list.clone()),
        Some(_) => Err(malformed("segment_list is not a string")),
        None => Err(malformed("response JSON has no segment_list field")),
    }
}

/// Extract the relevant segment list for `passage` through
/// `transport` using `model` (the `FAST_LLM` selection).
pub async fn extract_relevant_segments(
    transport: &ModelTransport,
    model: &str,
    passage: &Passage<'_>,
) -> Result<String, CompressError> {
    let prompt = build_prompt_for_passage(passage);
    let body = segment_request_body(model, &prompt);
    let response = transport.post_chat_completions(&body).await?;
    decode_segment_list(&response)
}

/// Read the `FAST_LLM` model through `lookup` (`None` when unset,
/// exactly like `os.environ.get`). A set-but-empty value is returned
/// as `Some("")` so callers can reject it as configuration.
pub fn resolve_fast_llm_from_lookup<F: Fn(&str) -> Option<String>>(lookup: F) -> Option<String> {
    lookup(FAST_LLM_ENV_KEY)
}

/// Read the `FAST_LLM` model from the process environment.
pub fn resolve_fast_llm() -> Option<String> {
    resolve_fast_llm_from_lookup(|key| std::env::var(key).ok())
}

/// Source of segment lists for the LLM compressor: the seam between
/// [`LlmCompressor`](super::llm::LlmCompressor) and the model call,
/// so tests can substitute a stub extractor for the HTTP transport.
#[async_trait::async_trait]
pub trait SegmentExtractor: Send + Sync {
    /// Return the raw segment list (for example `"1,3,5-7"`) judged
    /// relevant to `query` in the numbered passage `text`.
    async fn extract(&self, text: &str, query: &str) -> Result<String, CompressError>;
}

/// [`SegmentExtractor`] backed by the shared model transport and an
/// explicit `FAST_LLM` model name.
pub struct TransportSegmentExtractor {
    transport: Arc<ModelTransport>,
    model: String,
}

impl TransportSegmentExtractor {
    /// Build an extractor sending through `transport` to `model`.
    pub fn new(transport: Arc<ModelTransport>, model: impl Into<String>) -> Self {
        TransportSegmentExtractor {
            transport,
            model: model.into(),
        }
    }

    /// The `FAST_LLM` model this extractor sends to.
    pub fn model(&self) -> &str {
        &self.model
    }
}

#[async_trait::async_trait]
impl SegmentExtractor for TransportSegmentExtractor {
    async fn extract(&self, text: &str, query: &str) -> Result<String, CompressError> {
        let passage = Passage::new(text, query);
        extract_relevant_segments(&self.transport, &self.model, &passage).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::transport::test_support::{http_response, serve_once};
    use serde_json::json;
    use std::time::Duration;

    fn completion(content: Value) -> Value {
        json!({
            "choices": [{
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }]
        })
    }

    #[test]
    fn prompt_matches_python_template_exactly() {
        let prompt = build_prompt("PASSAGE_TEXT", "QUERY_TEXT");
        let expected = concat!(
            "You are an AI assistant specialized in analyzing text passages and extracting relevant segment numbers based on queries.\n",
            "    Given a PASSAGE containing segments numbered as <#1#>, <#2#>, <#3#>, etc., and a QUERY,\n",
            "    your task is to extract ONLY the segment numbers from the PASSAGE that are RELEVANT to the QUERY or USEFUL for the process of compressing the text.\n",
            "    Guidelines:\n",
            "    1. Analyze each segment carefully for relevance to the query\n",
            "    2. Include only segments that directly answer or relate to the query, or are USEFUL for the process of compressing the text\n",
            "    3. Present the segments in a comma-separated format, using ranges when appropriate\n",
            "    4. Use hyphens to indicate ranges (e.g. \"1-3\" for segments 1, 2, and 3)\n",
            "    5. Sort the segments by decreasing relevance\n",
            "    6. If no segments are relevant, return an empty string\n",
            "    7. If the passage contains code, return the full code section to the end of the code block\n",
            "    8. Note that redundant are preferred over wrong ignoring\n",
            "\n",
            "    PASSAGE:\n",
            "    PASSAGE_TEXT\n",
            "    \n",
            "    QUERY:\n",
            "    QUERY_TEXT\n",
            "    \n",
            "    Respond with just a comma-separated list of segment numbers or ranges (e.g. \"1,3,5-7\").\n",
            "        {\n",
            "        \"segment_list\": \"1,3,5-7\"\n",
            "    }\n",
            "    ",
        );
        assert_eq!(prompt, expected);
        assert_eq!(
            build_prompt_for_passage(&Passage::new("PASSAGE_TEXT", "QUERY_TEXT")),
            expected
        );
    }

    #[test]
    fn decode_returns_first_choice_segment_list() {
        let response = json!({
            "choices": [
                {"message": {"content": "  {\"segment_list\": \"2-3\"}  "}},
                {"message": {"content": "{\"segment_list\": \"9\"}"}}
            ]
        });
        assert_eq!(decode_segment_list(&response).unwrap(), "2-3");
        let empty = completion(json!("{\"segment_list\": \"\"}"));
        assert_eq!(decode_segment_list(&empty).unwrap(), "");
    }

    #[test]
    fn decode_invalid_json_is_empty_like_python() {
        let response = completion(json!("Invalid JSON"));
        assert_eq!(decode_segment_list(&response).unwrap(), "");
    }

    #[test]
    fn decode_missing_or_typed_fields_are_malformed() {
        for response in [
            json!({"choices": []}),
            json!({}),
            completion(Value::Null),
            completion(json!("{\"other\": \"1\"}")),
            completion(json!("{\"segment_list\": 3}")),
            json!({"choices": [{"message": {"content": 7}}]}),
        ] {
            let error = decode_segment_list(&response).unwrap_err();
            assert!(
                matches!(
                    &error,
                    CompressError::Service(ServiceError::MalformedResponse { .. })
                ),
                "{error:?} for {response}"
            );
        }
    }

    #[test]
    fn fast_llm_resolution_mirrors_environ_get() {
        assert_eq!(resolve_fast_llm_from_lookup(|_| None), None);
        assert_eq!(
            resolve_fast_llm_from_lookup(|key| {
                assert_eq!(key, "FAST_LLM");
                Some("gemini-lite".to_string())
            }),
            Some("gemini-lite".to_string())
        );
        assert_eq!(
            resolve_fast_llm_from_lookup(|_| Some(String::new())),
            Some(String::new())
        );
    }

    #[tokio::test]
    async fn stub_receives_fast_llm_request_and_returns_first_choice() {
        let content = json!({"segment_list": "2-3"}).to_string();
        let body = completion(json!(content)).to_string();
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let transport =
            ModelTransport::from_parts(format!("http://{addr}/v1"), "test-key").unwrap();
        let passage = Passage::new(
            "<#1#>This is the first segment.<#2#>This is the second segment.",
            "Tell me about the second segment",
        );
        let result = extract_relevant_segments(&transport, "gpt-3.5-turbo", &passage)
            .await
            .unwrap();
        assert_eq!(result, "2-3");

        let captured = captured.await.unwrap();
        assert_eq!(captured.path, "/v1/chat/completions");
        assert_eq!(captured.header("authorization"), Some("Bearer test-key"));
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("gpt-3.5-turbo"));
        assert_eq!(sent["temperature"], json!(0.0));
        assert_eq!(sent["response_format"], json!({"type": "json_object"}));
        assert_eq!(sent["messages"][0]["role"], json!("user"));
        let prompt = sent["messages"][0]["content"].as_str().unwrap();
        assert!(prompt.contains("PASSAGE:"));
        assert!(prompt.contains(passage.text));
        assert!(prompt.contains("QUERY:"));
        assert!(prompt.contains(passage.query));
        assert!(prompt.contains("<#1#>"));
        assert!(prompt.contains("segment_list"));
    }

    #[tokio::test]
    async fn extractor_trait_sends_through_transport() {
        let content = json!({"segment_list": "1,3"}).to_string();
        let body = completion(json!(content)).to_string();
        let (addr, captured) = serve_once(http_response(200, &body), Duration::ZERO).await;
        let transport =
            Arc::new(ModelTransport::from_parts(format!("http://{addr}"), "test-key").unwrap());
        let extractor = TransportSegmentExtractor::new(transport, "fast-model");
        assert_eq!(extractor.model(), "fast-model");
        let result = extractor.extract("<#1#> a <#2#> b", "query").await.unwrap();
        assert_eq!(result, "1,3");
        let captured = captured.await.unwrap();
        let sent: Value = serde_json::from_str(&captured.body).unwrap();
        assert_eq!(sent["model"], json!("fast-model"));
    }
}
