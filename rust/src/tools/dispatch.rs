//! Dispatch or stream one tool action (R57).
//!
//! Port of `ReasoningAgent.execute_action` in
//! `ii_researcher/reasoning/agent.py` and the default
//! `BaseTool.execute_stream` in
//! `ii_researcher/reasoning/tools/base.py` (the trait default in
//! [`crate::tools::registry::Tool`] carries the event emission;
//! [`execute_stream`] here re-exposes it for one looked-up tool).
//!
//! Behavior mirrors Python exactly:
//!
//! * An unregistered tool name returns
//!   `("Error: Tool '<name>' not found.", None)` — before any
//!   question injection and without emitting an event.
//! * For a known tool, the agent's current question is injected
//!   into the action arguments (`arguments["question"]`),
//!   overwriting any value the model supplied and mutating the
//!   caller's action, as in Python.
//! * With a stream callback, the tool event
//!   `("tool", {"name": ..., "arguments": {...}})` (arguments
//!   already carrying the injected question) is emitted before
//!   execution; without one the tool executes directly.
//! * Success returns `(result, Some(tool.suffix))`.
//! * A tool failure returns
//!   `("Error executing <name>: <message>", None)` after any
//!   already-emitted event. Python catches `ValueError`,
//!   `KeyError`, and `RuntimeError` here and lets other
//!   exceptions propagate; Rust tools report failures as typed
//!   [`ServiceError`]s, and all of them take the caught path —
//!   there is no separate propagating category.
//!
//! The action type is abstracted behind [`DispatchAction`] so
//! dispatch does not depend on the parsed-action representation
//! (R14); [`ActionCall`] is the standalone form. The agent
//! supplies its run [`AgentConfig`] and [`ToolHistory`], which
//! Python tools read from globals / receive as a parameter.

use crate::config::settings::AgentConfig;
use crate::error::ServiceError;
use crate::reasoning::literals::LiteralValue;

use super::history::ToolHistory;
use super::registry::{Tool, ToolArguments, ToolRegistry, ToolStreamEvent};

/// A tool action to dispatch: a tool name plus its arguments.
///
/// Mirrors Python's `Action` (`name` + `arguments` dict) for
/// dispatch purposes.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionCall {
    /// Name of the tool to call.
    pub name: String,
    /// Ordered call arguments.
    pub arguments: ToolArguments,
}

impl ActionCall {
    /// An action call with no arguments yet.
    pub fn new(name: impl Into<String>) -> ActionCall {
        ActionCall {
            name: name.into(),
            arguments: ToolArguments::new(),
        }
    }

    /// An action call from ordered argument pairs.
    pub fn with_arguments<I, S>(name: impl Into<String>, pairs: I) -> ActionCall
    where
        I: IntoIterator<Item = (S, LiteralValue)>,
        S: Into<String>,
    {
        ActionCall {
            name: name.into(),
            arguments: ToolArguments::from_pairs(pairs),
        }
    }
}

/// Anything dispatch can execute: a named call with mutable
/// arguments (dispatch injects the current question into them).
///
/// Arguments are exposed as ordered `(key, value)` pairs — the
/// shape both [`ActionCall`] and the parsed
/// [`crate::reasoning::action::Action`] carry.
pub trait DispatchAction {
    /// Tool name being called.
    fn name(&self) -> &str;
    /// The call arguments in order.
    fn argument_pairs(&self) -> &[(String, LiteralValue)];
    /// The call arguments mutably, for question injection.
    fn argument_pairs_mut(&mut self) -> &mut Vec<(String, LiteralValue)>;

    /// Set one argument with Python dict-assignment semantics:
    /// an existing key keeps its position, a new key is appended.
    fn set_argument(&mut self, key: &str, value: LiteralValue) {
        let pairs = self.argument_pairs_mut();
        match pairs.iter_mut().find(|(k, _)| k == key) {
            Some((_, existing)) => *existing = value,
            None => pairs.push((key.to_string(), value)),
        }
    }
}

impl DispatchAction for ActionCall {
    fn name(&self) -> &str {
        &self.name
    }

    fn argument_pairs(&self) -> &[(String, LiteralValue)] {
        self.arguments.as_pairs()
    }

    fn argument_pairs_mut(&mut self) -> &mut Vec<(String, LiteralValue)> {
        self.arguments.as_pairs_mut()
    }
}

/// The parsed model action (`reasoning::action::Action`, R14)
/// dispatches through the same path, mutating its argument list
/// on question injection exactly as Python mutates
/// `action.arguments`.
impl DispatchAction for crate::reasoning::action::Action {
    fn name(&self) -> &str {
        &self.name
    }

    fn argument_pairs(&self) -> &[(String, LiteralValue)] {
        &self.arguments
    }

    fn argument_pairs_mut(&mut self) -> &mut Vec<(String, LiteralValue)> {
        &mut self.arguments
    }
}

/// Message for an unknown tool, exactly as Python formats it:
/// `Error: Tool '<name>' not found.`
pub fn unknown_tool_message(name: &str) -> String {
    format!("Error: Tool '{name}' not found.")
}

/// Message for a failed tool execution, exactly as Python
/// formats it: `Error executing <name>: <message>` (note: no
/// quotes around the name here, unlike the unknown-tool case).
pub fn execution_error_message(name: &str, error: &ServiceError) -> String {
    format!("Error executing {name}: {}", error.public_message())
}

/// Execute one named tool call with already-prepared arguments.
///
/// This is the shared core of [`execute_action`]: the caller has
/// injected the current question into `arguments`. Returns
/// `(result, Some(suffix))` on success and
/// `(error_message, None)` for unknown tools and tool failures.
pub async fn dispatch_tool_call(
    registry: &ToolRegistry,
    name: &str,
    arguments: &ToolArguments,
    tool_history: Option<&mut ToolHistory>,
    config: &AgentConfig,
    stream_event: Option<ToolStreamEvent<'_>>,
) -> (String, Option<String>) {
    let Some(tool) = registry.get_tool(name) else {
        return (unknown_tool_message(name), None);
    };
    let result = match stream_event {
        Some(emit) => {
            tool.execute_stream(Some(emit), tool_history, arguments, config)
                .await
        }
        None => tool.execute(tool_history, arguments, config).await,
    };
    match result {
        Ok(result) => (result, Some(tool.suffix().to_string())),
        Err(error) => (execution_error_message(name, &error), None),
    }
}

/// Stream one already-looked-up tool call: emit the tool event
/// first (when a callback is given), then execute. Direct port
/// of `BaseTool.execute_stream`; [`execute_action`] selects it
/// when a stream callback exists, as Python does.
pub async fn execute_stream(
    tool: &dyn Tool,
    stream_event: Option<ToolStreamEvent<'_>>,
    tool_history: Option<&mut ToolHistory>,
    arguments: &ToolArguments,
    config: &AgentConfig,
) -> Result<String, ServiceError> {
    tool.execute_stream(stream_event, tool_history, arguments, config)
        .await
}

/// Execute one tool action, mirroring
/// `ReasoningAgent.execute_action`.
///
/// Looks the tool up by `action.name()`; unknown names return
/// the unknown-tool message with no injection and no event.
/// Known tools get the current `question` injected into their
/// arguments (mutating `action`, overwriting a model-supplied
/// `question`), then run directly or via the streaming path
/// when `stream_event` is present.
pub async fn execute_action<A: DispatchAction>(
    registry: &ToolRegistry,
    action: &mut A,
    question: &str,
    tool_history: Option<&mut ToolHistory>,
    config: &AgentConfig,
    stream_event: Option<ToolStreamEvent<'_>>,
) -> (String, Option<String>) {
    // Lookup first: Python returns the unknown-tool message
    // before injecting the question or emitting anything.
    if registry.get_tool(action.name()).is_none() {
        return (unknown_tool_message(action.name()), None);
    }
    action.set_argument("question", LiteralValue::String(question.to_string()));
    let arguments = ToolArguments::from_pairs(action.argument_pairs().iter().cloned());
    dispatch_tool_call(
        registry,
        action.name(),
        &arguments,
        tool_history,
        config,
        stream_event,
    )
    .await
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use serde_json::{json, Value};

    use super::*;
    use crate::reasoning::prompts;
    use crate::tools::registry::{ToolMetadata, ToolStreamEvent};

    /// Tool recording every execution (and its arguments) into a
    /// shared log, returning a fixed outcome.
    struct RecordingTool {
        metadata: ToolMetadata,
        log: Arc<Mutex<Vec<String>>>,
        outcome: Result<String, String>,
    }

    #[async_trait]
    impl Tool for RecordingTool {
        fn metadata(&self) -> &ToolMetadata {
            &self.metadata
        }

        async fn execute(
            &self,
            _tool_history: Option<&mut ToolHistory>,
            arguments: &ToolArguments,
            _config: &AgentConfig,
        ) -> Result<String, ServiceError> {
            self.log.lock().unwrap().push(format!(
                "execute question={:?} arguments={}",
                arguments.get_str("question"),
                arguments.to_json_value()
            ));
            match &self.outcome {
                Ok(result) => Ok(result.clone()),
                Err(message) => Err(ServiceError::input(message.clone())),
            }
        }
    }

    fn registry_with_recording_tool(
        outcome: Result<String, String>,
    ) -> (ToolRegistry, Arc<Mutex<Vec<String>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let metadata = ToolMetadata::new("stub_tool")
            .with_description("stub")
            .with_return_type("string")
            .with_suffix("SFX");
        let mut registry = ToolRegistry::new();
        registry
            .register(Arc::new(RecordingTool {
                metadata,
                log: log.clone(),
                outcome,
            }))
            .unwrap();
        (registry, log)
    }

    fn stream_logger(log: Arc<Mutex<Vec<String>>>) -> impl Fn(&str, Value) + Send + Sync {
        move |event_type: &str, data: Value| {
            log.lock()
                .unwrap()
                .push(format!("event:{event_type}:{data}"));
        }
    }

    #[test]
    fn message_helpers_match_python_format() {
        assert_eq!(
            unknown_tool_message("nope"),
            "Error: Tool 'nope' not found."
        );
        assert_eq!(
            execution_error_message("fail_tool", &ServiceError::input("boom")),
            "Error executing fail_tool: boom"
        );
    }

    #[tokio::test]
    async fn unknown_tool_returns_message_without_injecting_or_emitting() {
        let (registry, log) = registry_with_recording_tool(Ok("result-text".into()));
        let config = AgentConfig::default();
        let emit = stream_logger(log.clone());
        let stream_event: ToolStreamEvent<'_> = &emit;
        let mut action = ActionCall::with_arguments("nope", [("x", LiteralValue::Int(1))]);

        let (result, suffix) = execute_action(
            &registry,
            &mut action,
            "current q?",
            None,
            &config,
            Some(stream_event),
        )
        .await;

        assert_eq!(result, "Error: Tool 'nope' not found.");
        assert_eq!(suffix, None);
        // Python checks the tool before injecting the question.
        assert!(!action.arguments.contains_key("question"));
        assert_eq!(action.arguments.get("x"), Some(&LiteralValue::Int(1)));
        assert!(log.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn known_tool_streaming_injects_question_and_emits_before_execute() {
        let (registry, log) = registry_with_recording_tool(Ok("result-text".into()));
        let config = AgentConfig::default();
        let emit = stream_logger(log.clone());
        let stream_event: ToolStreamEvent<'_> = &emit;
        let mut history = ToolHistory::new();
        // Pre-existing question must be overwritten by injection.
        let mut action = ActionCall::with_arguments(
            "stub_tool",
            [
                (
                    "queries",
                    LiteralValue::List(vec![LiteralValue::String("q1".into())]),
                ),
                ("question", LiteralValue::String("old".into())),
            ],
        );

        let (result, suffix) = execute_action(
            &registry,
            &mut action,
            "current q?",
            Some(&mut history),
            &config,
            Some(stream_event),
        )
        .await;

        assert_eq!(result, "result-text");
        assert_eq!(suffix, Some("SFX".to_string()));
        // Caller's action was mutated, as in Python.
        assert_eq!(action.arguments.get_str("question"), Some("current q?"));
        let entries = log.lock().unwrap();
        assert_eq!(entries.len(), 2);
        // Event first, already carrying the injected question.
        assert_eq!(
            entries[0],
            format!(
                "event:tool:{}",
                json!({
                    "name": "stub_tool",
                    "arguments": {"queries": ["q1"], "question": "current q?"},
                })
            )
        );
        assert!(
            entries[1].starts_with("execute question=Some(\"current q?\")"),
            "execute entry: {}",
            entries[1]
        );
    }

    #[tokio::test]
    async fn known_tool_without_stream_executes_directly_and_still_injects() {
        let (registry, log) = registry_with_recording_tool(Ok("result-text".into()));
        let config = AgentConfig::default();
        let mut action = ActionCall::new("stub_tool");

        let (result, suffix) =
            execute_action(&registry, &mut action, "current q?", None, &config, None).await;

        assert_eq!(result, "result-text");
        assert_eq!(suffix, Some("SFX".to_string()));
        assert_eq!(action.arguments.get_str("question"), Some("current q?"));
        let entries = log.lock().unwrap();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].starts_with("execute "), "entries: {entries:?}");
    }

    #[tokio::test]
    async fn failing_tool_returns_error_message_and_no_suffix_after_event() {
        let (registry, log) = registry_with_recording_tool(Err("boom".into()));
        let config = AgentConfig::default();
        let emit = stream_logger(log.clone());
        let stream_event: ToolStreamEvent<'_> = &emit;
        let mut action = ActionCall::new("stub_tool");

        let (result, suffix) = execute_action(
            &registry,
            &mut action,
            "current q?",
            None,
            &config,
            Some(stream_event),
        )
        .await;

        assert_eq!(result, "Error executing stub_tool: boom");
        assert_eq!(suffix, None);
        let entries = log.lock().unwrap();
        assert_eq!(entries.len(), 2);
        assert!(
            entries[0].starts_with("event:tool:"),
            "entries: {entries:?}"
        );
        assert!(entries[1].starts_with("execute "), "entries: {entries:?}");
    }

    #[tokio::test]
    async fn execute_stream_emits_tool_event_before_execution() {
        let (registry, log) = registry_with_recording_tool(Ok("streamed".into()));
        let config = AgentConfig::default();
        let tool = registry.get_tool("stub_tool").unwrap();
        let emit = stream_logger(log.clone());
        let stream_event: ToolStreamEvent<'_> = &emit;
        let arguments =
            ToolArguments::from_pairs([("question", LiteralValue::String("current q?".into()))]);

        let result = execute_stream(&*tool, Some(stream_event), None, &arguments, &config)
            .await
            .unwrap();

        assert_eq!(result, "streamed");
        let entries = log.lock().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries[0],
            format!(
                "event:tool:{}",
                json!({
                    "name": "stub_tool",
                    "arguments": {"question": "current q?"},
                })
            )
        );
    }

    #[tokio::test]
    async fn default_web_search_without_queries_uses_real_tool_and_suffix() {
        // Exercises explicit registration + real executor path
        // without any network use: the inherent tool answers the
        // no-queries early return before searching.
        let registry = ToolRegistry::with_default_tools();
        let config = AgentConfig::default();
        let mut action = ActionCall::new("web_search");

        let (result, suffix) =
            execute_action(&registry, &mut action, "any question", None, &config, None).await;

        assert_eq!(result, "No search queries provided.");
        assert_eq!(suffix, Some(prompts::SEARCH_SUFFIX.to_string()));
        assert_eq!(action.arguments.get_str("question"), Some("any question"));
    }

    #[tokio::test]
    async fn default_page_visit_without_urls_uses_real_tool_and_suffix() {
        // Exercises explicit registration + real executor path
        // without any network use: the inherent tool answers the
        // no-URLs early return before visiting.
        let registry = ToolRegistry::with_default_tools();
        assert!(registry.get_tool("page_visit").is_some());
        let config = AgentConfig::default();
        let mut action = ActionCall::new("page_visit");

        let (result, suffix) =
            execute_action(&registry, &mut action, "any question", None, &config, None).await;

        assert_eq!(result, "No URLs provided.");
        // Python's WebScraperTool.suffix is SEARCH_SUFFIX.
        assert_eq!(suffix, Some(prompts::SEARCH_SUFFIX.to_string()));
        assert_eq!(action.arguments.get_str("question"), Some("any question"));
    }

    #[tokio::test]
    async fn parsed_action_dispatches_and_is_mutated_in_place() {
        // The R14 `Action` type participates directly: dispatch
        // injects `question` into its argument list, as Python
        // mutates `action.arguments`.
        let (registry, log) = registry_with_recording_tool(Ok("result-text".into()));
        let config = AgentConfig::default();
        let emit = stream_logger(log.clone());
        let stream_event: ToolStreamEvent<'_> = &emit;
        let mut action = crate::reasoning::action::Action::from_string(
            "stub_tool(queries=[\"q1\"], question=\"old\")",
        )
        .unwrap();

        let (result, suffix) = execute_action(
            &registry,
            &mut action,
            "current q?",
            None,
            &config,
            Some(stream_event),
        )
        .await;

        assert_eq!(result, "result-text");
        assert_eq!(suffix, Some("SFX".to_string()));
        // Old model-supplied question overwritten in place; the
        // pair keeps its original (second) position.
        assert_eq!(
            action.get("question"),
            Some(&LiteralValue::String("current q?".to_string()))
        );
        assert_eq!(action.arguments.len(), 2);
        assert_eq!(action.arguments[1].0, "question");
        let entries = log.lock().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries[0],
            format!(
                "event:tool:{}",
                json!({
                    "name": "stub_tool",
                    "arguments": {"queries": ["q1"], "question": "current q?"},
                })
            )
        );
    }
}
