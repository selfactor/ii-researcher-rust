//! HTTP query boundary for `GET /search` (R77).
//!
//! Port of `stream_search` in `api.py`:
//!
//! * `question` defaults to `""`; an absent or empty question is a
//!   JSON error body `{"error": "Question is required"}` (HTTP 200,
//!   as FastAPI returns the dict), not an SSE stream.
//! * `max_steps` defaults to `"10"` and is parsed with Python
//!   `int()` semantics *before* the question check, matching the
//!   baseline order: a malformed value surfaces the Python message
//!   `invalid literal for int() with base 10: '<raw>'` as the same
//!   JSON error shape. The parsed value is a compatibility
//!   parameter only — the Python handler forwards it to
//!   `stream_generator`, which never reads it, so the run loop is
//!   unaffected. `is_reasoning` (sent by the Next.js frontend) is
//!   likewise accepted and ignored, exactly as in Python.
//! * A valid request returns an SSE stream
//!   (`text/event-stream`) produced by
//!   [`crate::http::sse::spawn_research_stream`]. The run deadline
//!   comes from the injected [`RunService`] (R73:
//!   `SEARCH_PROCESS_TIMEOUT` unless the request overrides it).
//!
//! Repeated query keys keep the *last* value, matching
//! Starlette's `QueryParams` (an `ImmutableMultiDict` backed by
//! `{k: v for k, v in items}`, so `get` sees the last pair) —
//! including for `question` and `max_steps`.

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, Uri};
use axum::response::Response;
use axum::Json;
use serde_json::json;

use crate::config::runtime::parse_python_int;
use crate::error::{Result, ServiceError};
use crate::reasoning::agent::RunService;

/// Default `max_steps` raw value in the Python handler
/// (`request.query_params.get("max_steps", "10")`).
pub const DEFAULT_MAX_STEPS_RAW: &str = "10";
/// Default `max_steps` when the parameter is absent.
pub const DEFAULT_MAX_STEPS: i64 = 10;
/// Error message for an absent or empty `question`, verbatim from
/// `api.py`.
pub const QUESTION_REQUIRED: &str = "Question is required";

/// A validated `GET /search` query.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchQuery {
    /// The research question (non-empty).
    pub question: String,
    /// Compatibility parameter: parsed like Python `int()`, then
    /// unused by the run, as in the baseline.
    pub max_steps: i64,
    /// Compatibility parameter sent by the frontend
    /// (`is_reasoning=true|false`); accepted verbatim and ignored,
    /// as in `api.py`, which never reads it.
    pub is_reasoning: Option<String>,
}

impl SearchQuery {
    /// Parse from decoded `(key, value)` pairs. The last value of
    /// a repeated key wins (Starlette `ImmutableMultiDict.get`).
    /// `max_steps` is validated before the question, matching
    /// `api.py` evaluation order.
    pub fn parse(params: &[(String, String)]) -> Result<SearchQuery> {
        let last = |key: &str| {
            params
                .iter()
                .rev()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_str())
        };

        let max_steps_raw = last("max_steps").unwrap_or(DEFAULT_MAX_STEPS_RAW);
        let max_steps = parse_python_int("max_steps", max_steps_raw).map_err(|_| {
            ServiceError::input(format!(
                "invalid literal for int() with base 10: {}",
                python_repr(max_steps_raw)
            ))
        })?;

        let question = last("question").unwrap_or("");
        if question.is_empty() {
            return Err(ServiceError::input(QUESTION_REQUIRED));
        }

        Ok(SearchQuery {
            question: question.to_string(),
            max_steps,
            is_reasoning: last("is_reasoning").map(str::to_string),
        })
    }

    /// Parse from a raw URL query string (percent-decoded,
    /// `+` binds to a space), as Starlette exposes it.
    pub fn parse_query_str(query: &str) -> Result<SearchQuery> {
        let params: Vec<(String, String)> = url::form_urlencoded::parse(query.as_bytes())
            .map(|(key, value)| (key.into_owned(), value.into_owned()))
            .collect();
        SearchQuery::parse(&params)
    }
}

/// Render `raw` the way Python's `repr()` does inside the `int()`
/// error message: single-quoted, with backslash escapes for
/// backslash, single quote, and common control characters.
fn python_repr(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('\'');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out.push('\'');
    out
}

/// The Python handler's JSON error shape: `{"error": <message>}`
/// with HTTP 200 (FastAPI serializes the returned dict).
fn json_error_response(message: &str) -> Response {
    Json(json!({ "error": message })).into_response()
}

use axum::response::IntoResponse;

/// `GET /search` handler (Python `stream_search`).
pub async fn stream_search(State(service): State<RunService>, uri: Uri) -> Response {
    let query = uri.query().unwrap_or("");
    let parsed = SearchQuery::parse_query_str(query);
    let query = match parsed {
        Ok(query) => query,
        Err(error) => return json_error_response(&error.public_message()),
    };
    let stream = crate::http::sse::spawn_research_stream(service, query.question);
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-cache"),
    );
    let mut response = Response::new(Body::from_stream(stream));
    response.headers_mut().extend(headers);
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
        items
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn valid_question_uses_defaults() {
        let query = SearchQuery::parse(&pairs(&[("question", "what is rust?")])).unwrap();
        assert_eq!(query.question, "what is rust?");
        assert_eq!(query.max_steps, DEFAULT_MAX_STEPS);
        assert_eq!(query.is_reasoning, None);
    }

    #[test]
    fn absent_or_empty_question_is_the_python_error() {
        for params in [pairs(&[]), pairs(&[("question", "")])] {
            let error = SearchQuery::parse(&params).unwrap_err();
            assert_eq!(error.public_message(), QUESTION_REQUIRED);
            assert_eq!(error.kind(), "input");
        }
    }

    #[test]
    fn malformed_max_steps_matches_python_int_error() {
        let error =
            SearchQuery::parse(&pairs(&[("question", "q"), ("max_steps", "abc")])).unwrap_err();
        assert_eq!(
            error.public_message(),
            "invalid literal for int() with base 10: 'abc'"
        );
        for bad in ["1.5", "", "10x", "1__0"] {
            assert!(
                SearchQuery::parse(&pairs(&[("question", "q"), ("max_steps", bad)])).is_err(),
                "max_steps={bad:?} must be rejected"
            );
        }
    }

    #[test]
    fn max_steps_is_validated_before_question() {
        // api.py parses int(max_steps) before the emptiness check.
        let error = SearchQuery::parse(&pairs(&[("max_steps", "nope")])).unwrap_err();
        assert_eq!(
            error.public_message(),
            "invalid literal for int() with base 10: 'nope'"
        );
    }

    #[test]
    fn python_int_spellings_parse() {
        for (raw, expected) in [("10", 10), (" 7 ", 7), ("+3", 3), ("-5", -5), ("1_0", 10)] {
            let query =
                SearchQuery::parse(&pairs(&[("question", "q"), ("max_steps", raw)])).unwrap();
            assert_eq!(query.max_steps, expected, "max_steps={raw:?}");
        }
    }

    #[test]
    fn compatibility_parameters_are_accepted() {
        let query = SearchQuery::parse(&pairs(&[
            ("question", "q"),
            ("max_steps", "20"),
            ("is_reasoning", "true"),
            ("unknown", "ignored"),
        ]))
        .unwrap();
        assert_eq!(query.max_steps, 20);
        assert_eq!(query.is_reasoning.as_deref(), Some("true"));
    }

    #[test]
    fn last_repeated_key_wins() {
        // Starlette ImmutableMultiDict._dict = {k: v for k, v in items}: last wins.
        let query = SearchQuery::parse(&pairs(&[
            ("question", "first"),
            ("question", "second"),
            ("max_steps", "bad"),
            ("max_steps", "3"),
            ("is_reasoning", "false"),
            ("is_reasoning", "true"),
        ]))
        .unwrap();
        assert_eq!(query.question, "second");
        assert_eq!(query.max_steps, 3);
        assert_eq!(query.is_reasoning.as_deref(), Some("true"));
    }

    #[test]
    fn last_repeated_key_errors_when_last_is_bad() {
        // Last question empty / last max_steps malformed both surface.
        let error =
            SearchQuery::parse(&pairs(&[("question", "first"), ("question", "")])).unwrap_err();
        assert_eq!(error.public_message(), QUESTION_REQUIRED);
        let error = SearchQuery::parse(&pairs(&[
            ("question", "q"),
            ("max_steps", "3"),
            ("max_steps", "bad"),
        ]))
        .unwrap_err();
        assert_eq!(
            error.public_message(),
            "invalid literal for int() with base 10: 'bad'"
        );
        // Same through the raw query string the handler receives.
        let query = SearchQuery::parse_query_str(
            "question=first&question=second&max_steps=bad&max_steps=7",
        )
        .unwrap();
        assert_eq!(query.question, "second");
        assert_eq!(query.max_steps, 7);
    }

    #[test]
    fn query_string_decoding_matches_frontend() {
        let query =
            SearchQuery::parse_query_str("question=what+is%20rust%3F&is_reasoning=true").unwrap();
        assert_eq!(query.question, "what is rust?");
        assert_eq!(query.is_reasoning.as_deref(), Some("true"));
        assert_eq!(
            SearchQuery::parse_query_str("is_reasoning=true")
                .unwrap_err()
                .public_message(),
            QUESTION_REQUIRED
        );
    }

    #[test]
    fn whitespace_question_is_not_empty() {
        // Python truthiness: " " is a non-empty string.
        let query = SearchQuery::parse(&pairs(&[("question", " ")])).unwrap();
        assert_eq!(query.question, " ");
    }
}
