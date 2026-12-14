//! Reasoning and report settings.
//!
//! Port of `LLMConfig`, `ToolConfig`, and `ReportConfig` from
//! `ii_researcher/reasoning/config.py`, plus the per-run override
//! behavior behind `get_config` / `get_report_config` /
//! `update_config`.
//!
//! Python keeps one mutable singleton (`CONFIG`) that
//! `update_config` mutates in place, so overrides leak into later
//! runs. The Rust port deliberately differs: configs are owned values
//! and [`AgentConfig::with_overrides`] returns a new config for one
//! run, leaving the baseline untouched. A second run built from the
//! same baseline therefore sees only its own overrides.
//!
//! Constructors:
//! - `Default` — pure Python defaults, no environment access.
//! - `from_env()` / `from_lookup(...)` — environment-aware, matching
//!   Python's `Field(default_factory=...)` reads of `R_MODEL`,
//!   `R_TEMPERATURE`, `R_PRESENCE_PENALTY`, `R_REPORT_MODEL`,
//!   `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `SEARCH_PROVIDER`.
//!   Malformed numeric values yield a typed config error instead of
//!   Python's import-time `ValueError`.
//! - `with_overrides(...)` — per-run overrides (see below).

use serde_json::{Map, Value};

use crate::config::runtime::parse_python_float;
use crate::error::{Result, ServiceError};
use crate::reasoning::prompts;

/// Tool caps and provider selection (`ToolConfig` in Python).
#[derive(Debug, Clone, PartialEq)]
pub struct ToolConfig {
    /// Maximum search results per query (default `4`).
    pub max_search_results: i64,
    /// Maximum search queries per tool call (default `2`).
    pub max_search_queries: i64,
    /// Maximum URLs per page-visit call (default `3`).
    pub max_urls_to_visit: i64,
    /// Search provider name (`SEARCH_PROVIDER`, default `"serpapi"`).
    pub search_provider: String,
}

impl Default for ToolConfig {
    fn default() -> Self {
        ToolConfig {
            max_search_results: 4,
            max_search_queries: 2,
            max_urls_to_visit: 3,
            search_provider: "serpapi".to_string(),
        }
    }
}

impl ToolConfig {
    /// Read environment-backed fields through `lookup`.
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(lookup: F) -> Result<Self> {
        let mut config = ToolConfig::default();
        if let Some(provider) = lookup("SEARCH_PROVIDER") {
            config.search_provider = provider;
        }
        Ok(config)
    }

    /// Read environment-backed fields from the process environment.
    pub fn from_env() -> Result<Self> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Copy with recognized subkeys from `overrides` applied; unknown
    /// subkeys are ignored and wrongly typed values are config errors.
    pub fn with_overrides(&self, overrides: &Value) -> Result<Self> {
        let mut config = self.clone();
        for (key, value) in override_object("tool", overrides)? {
            match key.as_str() {
                "max_search_results" => {
                    config.max_search_results = override_int(key, value)?;
                }
                "max_search_queries" => {
                    config.max_search_queries = override_int(key, value)?;
                }
                "max_urls_to_visit" => {
                    config.max_urls_to_visit = override_int(key, value)?;
                }
                "search_provider" => {
                    config.search_provider = override_string(key, value)?;
                }
                _ => {}
            }
        }
        Ok(config)
    }
}

/// Model client settings (`LLMConfig` in Python).
#[derive(Debug, Clone, PartialEq)]
pub struct LlmConfig {
    /// Reasoning model (`R_MODEL`, default `"r1"`).
    pub model: String,
    /// Sampling temperature (`R_TEMPERATURE`, default `0.2`).
    pub temperature: f64,
    /// Nucleus sampling bound (default `0.95`).
    pub top_p: f64,
    /// Presence penalty (`R_PRESENCE_PENALTY`, default `0`).
    pub presence_penalty: f64,
    /// Stop sequences (default `["<end_code>"]`).
    pub stop_sequence: Vec<String>,
    /// API key (`OPENAI_API_KEY`, default `"empty"`).
    pub api_key: String,
    /// API base URL (`OPENAI_BASE_URL`, default
    /// `"http://localhost:4000"`).
    pub base_url: String,
    /// Report model (`R_REPORT_MODEL`, default `"gpt-4o"`).
    pub report_model: String,
}

impl Default for LlmConfig {
    fn default() -> Self {
        LlmConfig {
            model: "r1".to_string(),
            temperature: 0.2,
            top_p: 0.95,
            presence_penalty: 0.0,
            stop_sequence: prompts::DEFAULT_STOP_SEQUENCE
                .iter()
                .map(|s| s.to_string())
                .collect(),
            api_key: "empty".to_string(),
            base_url: "http://localhost:4000".to_string(),
            report_model: "gpt-4o".to_string(),
        }
    }
}

impl LlmConfig {
    /// Read environment-backed fields through `lookup`.
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(lookup: F) -> Result<Self> {
        let mut config = LlmConfig::default();
        if let Some(model) = lookup("R_MODEL") {
            config.model = model;
        }
        if let Some(raw) = lookup("R_TEMPERATURE") {
            config.temperature = parse_python_float("R_TEMPERATURE", &raw)?;
        }
        if let Some(raw) = lookup("R_PRESENCE_PENALTY") {
            config.presence_penalty = parse_python_float("R_PRESENCE_PENALTY", &raw)?;
        }
        if let Some(key) = lookup("OPENAI_API_KEY") {
            config.api_key = key;
        }
        if let Some(url) = lookup("OPENAI_BASE_URL") {
            config.base_url = url;
        }
        if let Some(model) = lookup("R_REPORT_MODEL") {
            config.report_model = model;
        }
        Ok(config)
    }

    /// Read environment-backed fields from the process environment.
    pub fn from_env() -> Result<Self> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Effective stop sequence for a stream.
    ///
    /// Without trace turns this is the configured sequence, unchanged.
    /// With turns it additionally stops on the closing think tag,
    /// matching Python's `get_effective_stop_sequence`: Python unions
    /// two sets, so duplicates inside the configured sequence itself
    /// (for example from an override like `["x", "x", "</think>"]`)
    /// collapse. The Rust port preserves first-occurrence order while
    /// deduplicating, so results are stable and duplicate-free.
    pub fn get_effective_stop_sequence(&self, trace_has_turns: bool) -> Vec<String> {
        if !trace_has_turns {
            return self.stop_sequence.clone();
        }
        let mut effective: Vec<String> = Vec::new();
        for entry in &self.stop_sequence {
            if !effective.contains(entry) {
                effective.push(entry.clone());
            }
        }
        if !effective.iter().any(|s| s == prompts::THINK_TAG_CLOSE) {
            effective.push(prompts::THINK_TAG_CLOSE.to_string());
        }
        effective
    }

    /// Copy with recognized subkeys from `overrides` applied; unknown
    /// subkeys are ignored and wrongly typed values are config errors.
    pub fn with_overrides(&self, overrides: &Value) -> Result<Self> {
        let mut config = self.clone();
        for (key, value) in override_object("llm", overrides)? {
            match key.as_str() {
                "model" => config.model = override_string(key, value)?,
                "temperature" => config.temperature = override_float(key, value)?,
                "top_p" => config.top_p = override_float(key, value)?,
                "presence_penalty" => {
                    config.presence_penalty = override_float(key, value)?;
                }
                "stop_sequence" => {
                    config.stop_sequence = override_string_list(key, value)?;
                }
                "api_key" => config.api_key = override_string(key, value)?,
                "base_url" => config.base_url = override_string(key, value)?,
                "report_model" => config.report_model = override_string(key, value)?,
                _ => {}
            }
        }
        Ok(config)
    }
}

/// Agent configuration (`AgentConfig` in Python): tool caps, model
/// settings, and the prompt templates.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentConfig {
    /// Tool configuration.
    pub tool: ToolConfig,
    /// Model client configuration.
    pub llm: LlmConfig,
    /// System prompt template (`{available_tools}` / `{current_date}`
    /// placeholders).
    pub system_prompt: String,
    /// Instructions template (same placeholders).
    pub instructions: String,
    /// Duplicate-query message template (`{query}` placeholder).
    pub duplicate_query_template: String,
    /// Duplicate-URL message template (`{url}` placeholder).
    pub duplicate_url_template: String,
}

impl Default for AgentConfig {
    fn default() -> Self {
        AgentConfig {
            tool: ToolConfig::default(),
            llm: LlmConfig::default(),
            system_prompt: prompts::SYSTEM_PROMPT_TEMPLATE.to_string(),
            instructions: prompts::INSTRUCTIONS_TEMPLATE.to_string(),
            duplicate_query_template: prompts::DUPLICATE_QUERY_TEMPLATE.to_string(),
            duplicate_url_template: prompts::DUPLICATE_URL_TEMPLATE.to_string(),
        }
    }
}

impl AgentConfig {
    /// Read environment-backed fields through `lookup`.
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(lookup: F) -> Result<Self> {
        Ok(AgentConfig {
            tool: ToolConfig::from_lookup(&lookup)?,
            llm: LlmConfig::from_lookup(&lookup)?,
            ..AgentConfig::default()
        })
    }

    /// Read environment-backed fields from the process environment.
    pub fn from_env() -> Result<Self> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Environment-backed config with per-run `overrides` applied.
    pub fn from_env_with_overrides(overrides: &Value) -> Result<Self> {
        Self::from_env()?.with_overrides(overrides)
    }

    /// Copy with recognized top-level override keys applied.
    ///
    /// Recognized keys are `tool` and `llm` (objects whose recognized
    /// subkeys are applied via their own `with_overrides`), plus the
    /// string fields `system_prompt`, `instructions`,
    /// `duplicate_query_template`, and `duplicate_url_template`.
    /// Unknown keys are silently ignored, preserving baseline values,
    /// mirroring Python's `hasattr` guard in `update_config`.
    /// Wrongly typed values for recognized keys are config errors.
    /// `self` is never mutated, so runs stay isolated.
    pub fn with_overrides(&self, overrides: &Value) -> Result<Self> {
        let mut config = self.clone();
        for (key, value) in override_object("overrides", overrides)? {
            match key.as_str() {
                "tool" => {
                    config.tool = config.tool.with_overrides(value)?;
                }
                "llm" => {
                    config.llm = config.llm.with_overrides(value)?;
                }
                "system_prompt" => {
                    config.system_prompt = override_string(key, value)?;
                }
                "instructions" => {
                    config.instructions = override_string(key, value)?;
                }
                "duplicate_query_template" => {
                    config.duplicate_query_template = override_string(key, value)?;
                }
                "duplicate_url_template" => {
                    config.duplicate_url_template = override_string(key, value)?;
                }
                _ => {}
            }
        }
        Ok(config)
    }

    /// Render this config's system prompt template.
    pub fn render_system_prompt(&self, available_tools: &str, current_date: &str) -> String {
        prompts::render_prompt_template(&self.system_prompt, available_tools, current_date)
    }

    /// Render this config's instructions template.
    pub fn render_instructions(&self, available_tools: &str, current_date: &str) -> String {
        prompts::render_prompt_template(&self.instructions, available_tools, current_date)
    }
}

/// Report configuration (`ReportConfig` in Python): the model settings
/// used for report writing. Message builders live with the report
/// prompt modules, not here.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReportConfig {
    /// Model client configuration for report generation.
    pub llm: LlmConfig,
}

impl ReportConfig {
    /// Read environment-backed fields through `lookup`.
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(lookup: F) -> Result<Self> {
        Ok(ReportConfig {
            llm: LlmConfig::from_lookup(lookup)?,
        })
    }

    /// Read environment-backed fields from the process environment.
    pub fn from_env() -> Result<Self> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Environment-backed config with per-run `overrides` applied.
    pub fn from_env_with_overrides(overrides: &Value) -> Result<Self> {
        Self::from_env()?.with_overrides(overrides)
    }

    /// Copy with the recognized `llm` object override applied.
    /// Unknown keys are ignored; `self` is never mutated.
    pub fn with_overrides(&self, overrides: &Value) -> Result<Self> {
        let mut config = self.clone();
        for (key, value) in override_object("overrides", overrides)? {
            if key == "llm" {
                config.llm = config.llm.with_overrides(value)?;
            }
        }
        Ok(config)
    }
}

fn override_string(key: &str, value: &Value) -> Result<String> {
    value.as_str().map(|s| s.to_string()).ok_or_else(|| {
        ServiceError::config_invalid(key, format!("expected a string, got {}", json_kind(value)))
    })
}

fn override_int(key: &str, value: &Value) -> Result<i64> {
    value.as_i64().ok_or_else(|| {
        ServiceError::config_invalid(
            key,
            format!("expected an integer, got {}", json_kind(value)),
        )
    })
}

fn override_float(key: &str, value: &Value) -> Result<f64> {
    value.as_f64().ok_or_else(|| {
        ServiceError::config_invalid(key, format!("expected a number, got {}", json_kind(value)))
    })
}

fn override_string_list(key: &str, value: &Value) -> Result<Vec<String>> {
    let items = value.as_array().ok_or_else(|| {
        ServiceError::config_invalid(
            key,
            format!("expected an array of strings, got {}", json_kind(value)),
        )
    })?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(override_string(key, item)?);
    }
    Ok(out)
}

fn override_object<'a>(key: &str, value: &'a Value) -> Result<&'a Map<String, Value>> {
    value.as_object().ok_or_else(|| {
        ServiceError::config_invalid(key, format!("expected an object, got {}", json_kind(value)))
    })
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn lookup_from(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |key| map.get(key).cloned()
    }

    #[test]
    fn llm_defaults_pin_python_values() {
        let cfg = LlmConfig::default();
        assert_eq!(cfg.model, "r1");
        assert_eq!(cfg.temperature, 0.2);
        assert_eq!(cfg.top_p, 0.95);
        assert_eq!(cfg.presence_penalty, 0.0);
        assert_eq!(cfg.stop_sequence, vec!["<end_code>".to_string()]);
        assert_eq!(cfg.api_key, "empty");
        assert_eq!(cfg.base_url, "http://localhost:4000");
        assert_eq!(cfg.report_model, "gpt-4o");
        // Unset-environment construction agrees with pure defaults.
        let unset = LlmConfig::from_lookup(|_| None).unwrap();
        assert_eq!(unset, cfg);
    }

    #[test]
    fn llm_env_values_apply() {
        let cfg = LlmConfig::from_lookup(lookup_from(&[
            ("R_MODEL", "test-model"),
            ("R_TEMPERATURE", "0.5"),
            ("R_PRESENCE_PENALTY", "0.25"),
            ("OPENAI_API_KEY", "test-key"),
            ("OPENAI_BASE_URL", "http://localhost:9999"),
            ("R_REPORT_MODEL", "gpt-4o-mini"),
        ]))
        .unwrap();
        assert_eq!(cfg.model, "test-model");
        assert_eq!(cfg.temperature, 0.5);
        assert_eq!(cfg.presence_penalty, 0.25);
        assert_eq!(cfg.api_key, "test-key");
        assert_eq!(cfg.base_url, "http://localhost:9999");
        assert_eq!(cfg.report_model, "gpt-4o-mini");
        assert_eq!(cfg.top_p, 0.95);
    }

    #[test]
    fn llm_env_invalid_number_is_config_error() {
        let err = LlmConfig::from_lookup(lookup_from(&[("R_TEMPERATURE", "hot")])).unwrap_err();
        assert_eq!(err.kind(), "config");
        assert_eq!(err.to_public_json()["key"], "R_TEMPERATURE");
    }

    #[test]
    fn effective_stop_set_adds_closing_think_tag_only_with_turns() {
        let cfg = LlmConfig::default();
        assert_eq!(
            cfg.get_effective_stop_sequence(false),
            vec!["<end_code>".to_string()]
        );
        let with_turns = cfg.get_effective_stop_sequence(true);
        assert!(with_turns.iter().any(|s| s == "</think>"));
        assert!(with_turns.iter().any(|s| s == "<end_code>"));
        let mut deduped = with_turns.clone();
        deduped.sort();
        deduped.dedup();
        assert_eq!(deduped.len(), with_turns.len());
        // Already containing the think tag stays duplicate-free.
        let mut custom = cfg.clone();
        custom.stop_sequence = vec!["</think>".to_string(), "<end_code>".to_string()];
        assert_eq!(custom.get_effective_stop_sequence(true).len(), 2);
    }

    #[test]
    fn effective_stop_dedupes_configured_duplicates_with_turns() {
        let mut cfg = LlmConfig {
            stop_sequence: vec!["x".to_string(), "x".to_string(), "</think>".to_string()],
            ..Default::default()
        };
        // Python set union collapses the duplicate "x" too.
        assert_eq!(
            cfg.get_effective_stop_sequence(true),
            vec!["x".to_string(), "</think>".to_string()]
        );
        // Without turns the configured sequence is returned unchanged.
        assert_eq!(cfg.get_effective_stop_sequence(false).len(), 3);
        // Duplicates without the think tag: deduped, tag appended once.
        cfg.stop_sequence = vec!["x".to_string(), "x".to_string()];
        assert_eq!(
            cfg.get_effective_stop_sequence(true),
            vec!["x".to_string(), "</think>".to_string()]
        );
    }

    #[test]
    fn tool_defaults_and_provider_env() {
        let cfg = ToolConfig::default();
        assert_eq!(cfg.max_search_results, 4);
        assert_eq!(cfg.max_search_queries, 2);
        assert_eq!(cfg.max_urls_to_visit, 3);
        assert_eq!(cfg.search_provider, "serpapi");
        let env_cfg =
            ToolConfig::from_lookup(lookup_from(&[("SEARCH_PROVIDER", "tavily")])).unwrap();
        assert_eq!(env_cfg.search_provider, "tavily");
    }

    #[test]
    fn agent_defaults_carry_prompt_templates() {
        let cfg = AgentConfig::default();
        assert!(cfg.system_prompt.contains("II Researcher"));
        assert!(cfg.system_prompt.contains("{available_tools}"));
        assert!(cfg.system_prompt.contains("{current_date}"));
        assert!(cfg.instructions.contains("<instructions>"));
        assert_eq!(
            cfg.duplicate_query_template,
            prompts::DUPLICATE_QUERY_TEMPLATE
        );
        assert_eq!(cfg.duplicate_url_template, prompts::DUPLICATE_URL_TEMPLATE);
        let rendered = cfg.render_system_prompt("TOOLS", "DATE");
        assert!(rendered.contains("TOOLS") && rendered.contains("DATE"));
        assert!(!rendered.contains("{available_tools}"));
    }

    #[test]
    fn recognized_override_affects_only_its_run() {
        let baseline = AgentConfig::default();
        let run_one = baseline
            .with_overrides(&json!({
                "system_prompt": "Test prompt",
                "llm": {"model": "other-model", "temperature": 0.9},
                "tool": {"max_search_results": 9}
            }))
            .unwrap();
        assert_eq!(run_one.system_prompt, "Test prompt");
        assert_eq!(run_one.llm.model, "other-model");
        assert_eq!(run_one.llm.temperature, 0.9);
        assert_eq!(run_one.tool.max_search_results, 9);
        // Baseline untouched: a second run sees only its own overrides.
        assert_eq!(baseline.system_prompt, prompts::SYSTEM_PROMPT_TEMPLATE);
        assert_eq!(baseline.llm.model, "r1");
        let run_two = baseline.with_overrides(&json!({})).unwrap();
        assert_eq!(run_two, baseline);
    }

    #[test]
    fn unknown_override_keys_preserve_baseline() {
        let baseline = AgentConfig::default();
        let run = baseline
            .with_overrides(&json!({
                "nope": 123,
                "model": "top-level-model-is-not-an-agent-key",
                "llm": {"unknown_llm_key": true},
                "tool": {"unknown_tool_key": "x"}
            }))
            .unwrap();
        assert_eq!(run, baseline);
    }

    #[test]
    fn wrongly_typed_overrides_are_config_errors() {
        let baseline = AgentConfig::default();
        let err = baseline
            .with_overrides(&json!({"llm": {"temperature": "hot"}}))
            .unwrap_err();
        assert_eq!(err.kind(), "config");
        assert!(baseline
            .with_overrides(&json!({"tool": {"max_search_results": "four"}}))
            .is_err());
        assert!(baseline
            .with_overrides(&json!({"llm": {"stop_sequence": [1, 2]}}))
            .is_err());
        assert!(baseline
            .with_overrides(&json!({"llm": "not-an-object"}))
            .is_err());
        assert!(baseline
            .with_overrides(&json!({"system_prompt": 42}))
            .is_err());
    }

    #[test]
    fn report_config_overrides_are_per_run() {
        let baseline = ReportConfig::default();
        let run = baseline
            .with_overrides(&json!({"llm": {"report_model": "gpt-4o-mini"}, "bogus": 1}))
            .unwrap();
        assert_eq!(run.llm.report_model, "gpt-4o-mini");
        assert_eq!(baseline.llm.report_model, "gpt-4o");
    }

    #[test]
    fn from_env_with_overrides_combines_sources() {
        let cfg = AgentConfig::from_lookup(|_| None)
            .unwrap()
            .with_overrides(&json!({"llm": {"stop_sequence": ["<end_code>", "</think>"]}}))
            .unwrap();
        assert_eq!(cfg.llm.stop_sequence, vec!["<end_code>", "</think>"]);
        assert_eq!(cfg.llm.get_effective_stop_sequence(true).len(), 2);
    }
}
