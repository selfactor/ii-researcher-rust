//! Typed service errors shared by every surface of the port.
//!
//! The Python baseline surfaces failures as bare strings (`str(e)` in
//! `api.py`, `{"error": ...}` JSON bodies, and raised `ValueError` /
//! `TimeoutError` / `CancelledError` inside the agent). This module gives
//! those failures a typed Rust form while preserving the public shape:
//! the serialized error always carries an `error` message string, and
//! credentials are redacted from every message before it can be shown.
//!
//! Downstream modules should construct errors through the associated
//! constructors (or pass any upstream-provided text through
//! [`redact_credentials`] first) so secrets never reach a public surface.

use std::fmt;
use std::io;

use serde::ser::{SerializeMap, Serializer};
use serde::Serialize;

/// Result alias using [`ServiceError`].
pub type Result<T> = std::result::Result<T, ServiceError>;

/// Marker substituted for credential material in public messages.
pub const REDACTED: &str = "[REDACTED]";

/// Typed service error.
///
/// Variants mirror the failure categories named in the port contract:
/// configuration, invalid input, upstream provider failure, timeout,
/// cancellation, and malformed upstream responses. Messages stored in
/// each variant are already redacted; [`ServiceError::public_message`]
/// and the `Serialize` implementation redact again defensively.
#[derive(Debug, Clone, PartialEq)]
pub enum ServiceError {
    /// Invalid or missing configuration (environment keys, override
    /// values, unavailable compressor wiring).
    Config {
        /// Configuration key that failed, when attributable to one key.
        key: Option<String>,
        /// Redacted human-readable detail.
        message: String,
    },
    /// Caller-supplied input failed validation (for example a missing
    /// question or a non-numeric `max_steps`).
    Input {
        /// Redacted human-readable detail.
        message: String,
    },
    /// An upstream provider or transport failed.
    Upstream {
        /// Provider or service name, when known.
        provider: Option<String>,
        /// HTTP status code, when the failure came from an HTTP response.
        status: Option<u16>,
        /// Redacted human-readable detail.
        message: String,
    },
    /// An operation exceeded its allotted time.
    Timeout {
        /// Operation that timed out, for example `"search"` or `"scrape"`.
        operation: String,
        /// Redacted human-readable detail.
        message: String,
    },
    /// The operation was cancelled (client disconnect or shutdown).
    Cancelled {
        /// Redacted human-readable detail.
        message: String,
    },
    /// An upstream response could not be decoded or had an unexpected
    /// shape.
    MalformedResponse {
        /// What was being decoded, for example `"model completion"`.
        context: String,
        /// Redacted human-readable detail.
        message: String,
    },
}

impl ServiceError {
    /// Configuration error attributed to `key`.
    pub fn config_invalid(key: impl Into<String>, detail: impl Into<String>) -> Self {
        let key = redact_credentials(&key.into());
        let detail = redact_credentials(&detail.into());
        ServiceError::Config {
            key: Some(key.clone()),
            message: format!("invalid configuration for {key}: {detail}"),
        }
    }

    /// Configuration error without a single attributable key.
    pub fn config(message: impl Into<String>) -> Self {
        ServiceError::Config {
            key: None,
            message: redact_credentials(&message.into()),
        }
    }

    /// Invalid caller input.
    pub fn input(message: impl Into<String>) -> Self {
        ServiceError::Input {
            message: redact_credentials(&message.into()),
        }
    }

    /// Upstream provider failure.
    pub fn upstream(
        provider: Option<String>,
        status: Option<u16>,
        message: impl Into<String>,
    ) -> Self {
        ServiceError::Upstream {
            provider: provider.map(|p| redact_credentials(&p)),
            status,
            message: redact_credentials(&message.into()),
        }
    }

    /// Timeout of `operation` after `timeout_secs` seconds.
    pub fn timeout(operation: impl Into<String>, timeout_secs: u64) -> Self {
        let operation = redact_credentials(&operation.into());
        ServiceError::Timeout {
            message: format!("{operation} timed out after {timeout_secs}s"),
            operation,
        }
    }

    /// Timeout with a caller-provided detail message.
    pub fn timeout_with_message(operation: impl Into<String>, message: impl Into<String>) -> Self {
        ServiceError::Timeout {
            operation: redact_credentials(&operation.into()),
            message: redact_credentials(&message.into()),
        }
    }

    /// Cancellation of the current operation.
    pub fn cancelled() -> Self {
        ServiceError::Cancelled {
            message: "operation cancelled".to_string(),
        }
    }

    /// Malformed upstream response while decoding `context`.
    pub fn malformed_response(context: impl Into<String>, detail: impl Into<String>) -> Self {
        ServiceError::MalformedResponse {
            context: redact_credentials(&context.into()),
            message: redact_credentials(&detail.into()),
        }
    }

    /// Stable machine-readable category name.
    pub fn kind(&self) -> &'static str {
        match self {
            ServiceError::Config { .. } => "config",
            ServiceError::Input { .. } => "input",
            ServiceError::Upstream { .. } => "upstream",
            ServiceError::Timeout { .. } => "timeout",
            ServiceError::Cancelled { .. } => "cancelled",
            ServiceError::MalformedResponse { .. } => "malformed_response",
        }
    }

    /// Redacted message safe to show to API callers and end users.
    pub fn public_message(&self) -> String {
        let raw = match self {
            ServiceError::Config { message, .. }
            | ServiceError::Input { message }
            | ServiceError::Upstream { message, .. }
            | ServiceError::Timeout { message, .. }
            | ServiceError::Cancelled { message }
            | ServiceError::MalformedResponse { message, .. } => message,
        };
        redact_credentials(raw)
    }

    /// JSON value for the public error body.
    ///
    /// Always contains `error` (the redacted message, matching the
    /// Python `{"error": str(e)}` shape) and `kind`. Attribution fields
    /// (`key`, `status`, `provider`, `operation`, `context`) appear
    /// only when the variant carries them, and are redacted again here
    /// so metadata supplied through a directly constructed variant
    /// cannot leak credentials either.
    pub fn to_public_json(&self) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        map.insert(
            "error".to_string(),
            serde_json::Value::String(self.public_message()),
        );
        map.insert(
            "kind".to_string(),
            serde_json::Value::String(self.kind().to_string()),
        );
        match self {
            ServiceError::Config { key: Some(key), .. } => {
                map.insert(
                    "key".to_string(),
                    serde_json::Value::String(redact_credentials(key)),
                );
            }
            ServiceError::Upstream {
                provider: Some(provider),
                ..
            } => {
                map.insert(
                    "provider".to_string(),
                    serde_json::Value::String(redact_credentials(provider)),
                );
            }
            ServiceError::Timeout { operation, .. } => {
                map.insert(
                    "operation".to_string(),
                    serde_json::Value::String(redact_credentials(operation)),
                );
            }
            ServiceError::MalformedResponse { context, .. } => {
                map.insert(
                    "context".to_string(),
                    serde_json::Value::String(redact_credentials(context)),
                );
            }
            _ => {}
        }
        if let ServiceError::Upstream {
            status: Some(status),
            ..
        } = self
        {
            map.insert("status".to_string(), serde_json::Value::from(*status));
        }
        serde_json::Value::Object(map)
    }

    /// Whether this error represents cancellation.
    pub fn is_cancelled(&self) -> bool {
        matches!(self, ServiceError::Cancelled { .. })
    }

    /// Whether this error represents a timeout.
    pub fn is_timeout(&self) -> bool {
        matches!(self, ServiceError::Timeout { .. })
    }
}

impl fmt::Display for ServiceError {
    /// The redacted public message, matching Python's `str(e)` shape.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.public_message())
    }
}

impl std::error::Error for ServiceError {}

impl From<io::Error> for ServiceError {
    /// Local I/O failures (files, pipes) surface as upstream errors with
    /// no provider attribution.
    fn from(err: io::Error) -> Self {
        ServiceError::Upstream {
            provider: None,
            status: None,
            message: redact_credentials(&err.to_string()),
        }
    }
}

impl Serialize for ServiceError {
    /// Serializes to the same object as [`ServiceError::to_public_json`],
    /// so credentials cannot leak through `serde_json::to_string`.
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let value = self.to_public_json();
        let obj = value.as_object().expect("public error is an object");
        let mut map = serializer.serialize_map(Some(obj.len()))?;
        for (k, v) in obj {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// Redact credential material from `text`, replacing it with
/// [`REDACTED`].
///
/// Covers bearer tokens, `key=value` / `key: value` pairs for common
/// credential names (`api_key`, `password`, `token`, `authorization`,
/// and friends) — including JSON-style quoted keys and quoted values
/// with backslash escapes — OpenAI-style `sk-...` keys, and complete
/// URL userinfo segments. Matching is ASCII case-insensitive for key
/// names. Ordinary prose without those shapes is returned unchanged.
pub fn redact_credentials(text: &str) -> String {
    let mut current = text.to_string();
    current = redact_bearer_tokens(&current);
    current = redact_sk_keys(&current);
    current = redact_url_userinfo(&current);
    current = redact_key_value_pairs(&current);
    current
}

/// Credential key names (lowercase) whose values are redacted.
const SENSITIVE_KEYS: &[&str] = &[
    "api_key",
    "apikey",
    "api-key",
    "api_secret",
    "apisecret",
    "api-secret",
    "access_key",
    "secret_key",
    "private_key",
    "password",
    "passwd",
    "secret",
    "token",
    "authorization",
    "credential",
    "credentials",
];

fn redact_bearer_tokens(text: &str) -> String {
    let bytes = text.as_bytes();
    let lower = bytes.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut copied = 0;
    while i + 6 <= bytes.len() {
        if &lower[i..i + 6] == b"bearer"
            && (i == 0 || !is_word_byte(bytes[i - 1]))
            && i + 6 < bytes.len()
            && bytes[i + 6] == b' '
        {
            let val_start = i + 7;
            let mut val_end = val_start;
            while val_end < bytes.len() && !bytes[val_end].is_ascii_whitespace() {
                val_end += 1;
            }
            if val_end > val_start {
                out.push_str(&text[copied..i + 7]);
                out.push_str(REDACTED);
                copied = val_end;
                i = val_end;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[copied..]);
    out
}

fn redact_sk_keys(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut copied = 0;
    while i + 3 <= bytes.len() {
        if &bytes[i..i + 3] == b"sk-" && (i == 0 || !is_word_byte(bytes[i - 1])) {
            let tok_start = i + 3;
            let mut tok_end = tok_start;
            while tok_end < bytes.len()
                && (bytes[tok_end].is_ascii_alphanumeric()
                    || bytes[tok_end] == b'-'
                    || bytes[tok_end] == b'_')
            {
                tok_end += 1;
            }
            if tok_end - tok_start >= 8 {
                out.push_str(&text[copied..i]);
                out.push_str(REDACTED);
                copied = tok_end;
                i = tok_end;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[copied..]);
    out
}

fn redact_url_userinfo(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut copied = 0;
    while i + 3 <= bytes.len() {
        if &bytes[i..i + 3] == b"://" {
            let mut j = i + 3;
            // Userinfo runs until '@' with no '/', '?', '#' or space before it.
            let mut at: Option<usize> = None;
            while j < bytes.len() {
                match bytes[j] {
                    b'@' => {
                        at = Some(j);
                        break;
                    }
                    b'/' | b'?' | b'#' | b' ' | b'"' | b'\'' => break,
                    _ => j += 1,
                }
            }
            if let Some(at) = at {
                // Redact the whole userinfo segment: a bare token used
                // as the username (`https://TOKEN@host`) is just as
                // sensitive as a `user:password` pair.
                if at > i + 3 {
                    out.push_str(&text[copied..i + 3]);
                    out.push_str(REDACTED);
                    copied = at;
                    i = at;
                    continue;
                }
            }
            i += 3;
            continue;
        }
        i += 1;
    }
    out.push_str(&text[copied..]);
    out
}

fn redact_key_value_pairs(text: &str) -> String {
    let bytes = text.as_bytes();
    let lower = bytes.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut copied = 0;
    while i < bytes.len() {
        let mut matched: Option<usize> = None; // end index of value
        for key in SENSITIVE_KEYS {
            let klen = key.len();
            if i + klen <= bytes.len()
                && &lower[i..i + klen] == key.as_bytes()
                && (i == 0 || !is_word_byte(bytes[i - 1]))
            {
                let mut j = i + klen;
                while j < bytes.len() && bytes[j] == b' ' {
                    j += 1;
                }
                // JSON-style quoted keys: allow the closing quote of
                // `"api_key"` before the separator.
                if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    j += 1;
                    while j < bytes.len() && bytes[j] == b' ' {
                        j += 1;
                    }
                }
                if j < bytes.len() && (bytes[j] == b'=' || bytes[j] == b':') {
                    j += 1;
                    while j < bytes.len() && bytes[j] == b' ' {
                        j += 1;
                    }
                    if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                        // Quoted value: redact contents, keep the quotes.
                        // Backslash escapes (as in JSON strings) do not
                        // end the value.
                        let q = bytes[j];
                        let vs = j + 1;
                        let mut ve = vs;
                        while ve < bytes.len() {
                            if bytes[ve] == b'\\' {
                                ve += 2;
                                continue;
                            }
                            if bytes[ve] == q {
                                break;
                            }
                            ve += 1;
                        }
                        if ve > bytes.len() {
                            ve = bytes.len();
                        }
                        if ve > vs {
                            out.push_str(&text[copied..vs]);
                            out.push_str(REDACTED);
                            copied = ve;
                            i = ve;
                            matched = Some(ve);
                        }
                        break;
                    }
                    let vs = j;
                    let mut ve = vs;
                    while ve < bytes.len()
                        && !bytes[ve].is_ascii_whitespace()
                        && bytes[ve] != b','
                        && bytes[ve] != b';'
                        && bytes[ve] != b'"'
                        && bytes[ve] != b'\''
                        && bytes[ve] != b'}'
                        && bytes[ve] != b']'
                    {
                        ve += 1;
                    }
                    if ve > vs {
                        out.push_str(&text[copied..vs]);
                        out.push_str(REDACTED);
                        copied = ve;
                        i = ve;
                        matched = Some(ve);
                    }
                    break;
                }
            }
        }
        if matched.is_none() {
            i += 1;
        }
    }
    out.push_str(&text[copied..]);
    out
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_are_stable() {
        assert_eq!(ServiceError::config("x").kind(), "config");
        assert_eq!(ServiceError::config_invalid("K", "bad").kind(), "config");
        assert_eq!(ServiceError::input("x").kind(), "input");
        assert_eq!(ServiceError::upstream(None, None, "x").kind(), "upstream");
        assert_eq!(ServiceError::timeout("search", 20).kind(), "timeout");
        assert_eq!(ServiceError::cancelled().kind(), "cancelled");
        assert_eq!(
            ServiceError::malformed_response("model completion", "x").kind(),
            "malformed_response"
        );
    }

    #[test]
    fn timeout_and_cancelled_helpers() {
        assert!(ServiceError::timeout("scrape", 30).is_timeout());
        assert!(ServiceError::cancelled().is_cancelled());
        assert!(!ServiceError::input("x").is_timeout());
        assert!(!ServiceError::input("x").is_cancelled());
        assert_eq!(
            ServiceError::timeout("search", 20).public_message(),
            "search timed out after 20s"
        );
    }

    #[test]
    fn public_json_matches_python_error_shape() {
        let err = ServiceError::input("Question is required");
        let value = err.to_public_json();
        assert_eq!(value["error"], "Question is required");
        assert_eq!(value["kind"], "input");
        // Serialized form must carry the same redacted public body.
        let serialized = serde_json::to_string(&err).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&serialized).unwrap();
        assert_eq!(parsed, value);
    }

    #[test]
    fn serialized_error_redacts_credentials() {
        let err = ServiceError::upstream(
            Some("serpapi".to_string()),
            Some(401),
            "request failed api_key=SECRETKEY1 Authorization: Bearer BEARERTOK1 \
             password: PASSWD99 https://user:URLPASS77@example.test/path token=TOKEXT55",
        );
        let serialized = serde_json::to_string(&err).unwrap();
        for secret in [
            "SECRETKEY1",
            "BEARERTOK1",
            "PASSWD99",
            "URLPASS77",
            "TOKEXT55",
        ] {
            assert!(
                !serialized.contains(secret),
                "serialized error leaked {secret}: {serialized}"
            );
            assert!(!err.public_message().contains(secret));
            assert!(!err.to_string().contains(secret));
        }
        assert!(serialized.contains(REDACTED));
        assert_eq!(err.to_public_json()["status"], 401);
        assert_eq!(err.to_public_json()["provider"], "serpapi");
    }

    #[test]
    fn redacts_sk_style_keys_but_keeps_prose() {
        let redacted = redact_credentials("key is sk-abcdefgh12345678 ok");
        assert!(!redacted.contains("abcdefgh12345678"));
        assert!(redacted.contains(REDACTED));
        // Ordinary hyphenated prose is not credential material.
        assert_eq!(
            redact_credentials("a task-oriented approach"),
            "a task-oriented approach"
        );
        assert_eq!(
            redact_credentials("nothing sensitive here"),
            "nothing sensitive here"
        );
    }

    #[test]
    fn config_error_names_the_key_without_leaking_values() {
        let err = ServiceError::config_invalid("OPENAI_API_KEY", "bad value api_key=SECRETKEY1");
        let message = err.public_message();
        assert!(message.contains("OPENAI_API_KEY"));
        assert!(!message.contains("SECRETKEY1"));
        assert_eq!(err.to_public_json()["key"], "OPENAI_API_KEY");
    }

    #[test]
    fn io_errors_map_to_upstream() {
        let err: ServiceError = io::Error::new(io::ErrorKind::NotFound, "missing file").into();
        assert_eq!(err.kind(), "upstream");
        assert!(err.public_message().contains("missing file"));
    }

    #[test]
    fn json_quoted_key_value_secrets_are_redacted() {
        let secrets = [
            format!("SECRET{}", "JSON1"),
            format!("TOK{}", "JSON22"),
            format!("PASS{}", "QUOT1"),
        ];
        let raw = format!(
            "{{\"api_key\": \"{}\", \"token\": \"{}\"}} {{'password': '{}'}}",
            secrets[0], secrets[1], secrets[2]
        );
        let err = ServiceError::input(raw);
        let serialized = serde_json::to_string(&err).unwrap();
        for secret in &secrets {
            assert!(
                !serialized.contains(secret.as_str()),
                "serialized error leaked {secret}: {serialized}"
            );
        }
        assert!(serialized.contains(REDACTED));
    }

    #[test]
    fn escaped_quoted_json_value_secrets_are_redacted() {
        let secret = format!("SECRET{}", "ESC1");
        let raw = format!(r#"{{"token": "a\"{secret}\"b", "ok": 1}}"#);
        let redacted = redact_credentials(&raw);
        assert!(
            !redacted.contains(&secret),
            "escaped-quoted secret leaked: {redacted}"
        );
        assert!(redacted.contains(REDACTED));
        assert!(redacted.contains(r#""ok": 1"#));
    }

    #[test]
    fn username_only_url_userinfo_is_redacted() {
        let token = format!("TOK{}", "USER99");
        let raw = format!("fetch failed for https://{token}@example.test/path?q=1");
        let redacted = redact_credentials(&raw);
        assert!(
            !redacted.contains(&token),
            "url userinfo token leaked: {redacted}"
        );
        assert!(redacted.contains(&format!("https://{REDACTED}@example.test/path")));
    }

    #[test]
    fn metadata_fields_are_redacted_in_public_json() {
        let secrets = [
            format!("META{}", "SEC1"),
            format!("META{}", "SEC2"),
            format!("META{}", "SEC3"),
            format!("META{}", "SEC4"),
            format!("META{}", "SEC5"),
        ];
        let errors = [
            ServiceError::config_invalid(format!("api_key={}", secrets[0]), "detail"),
            ServiceError::upstream(
                Some(format!("provider token={}", secrets[1])),
                None,
                "message",
            ),
            ServiceError::timeout(format!("op password={}", secrets[2]), 5),
            ServiceError::malformed_response(format!("ctx secret={}", secrets[3]), "detail"),
            // Directly constructed variant: to_public_json must still
            // redact raw metadata.
            ServiceError::Upstream {
                provider: Some(format!("token={}", secrets[4])),
                status: None,
                message: "direct".to_string(),
            },
        ];
        for (err, secret) in errors.iter().zip(secrets.iter()) {
            let serialized = serde_json::to_string(err).unwrap();
            assert!(
                !serialized.contains(secret.as_str()),
                "metadata leaked {secret}: {serialized}"
            );
            assert!(!err.public_message().contains(secret.as_str()));
        }
    }
}
