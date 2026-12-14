//! Tool metadata and registry (R55).
//!
//! Port of `ii_researcher/reasoning/tools/base.py` (the `BaseTool`
//! metadata attributes, `format_description`, and the default
//! `execute_stream`) and `ii_researcher/reasoning/tools/registry.py`
//! (`ToolRegistry` and its module-level helpers).
//!
//! Python registers tool *classes* in a process-global singleton
//! (`registry`), instantiating a fresh object per call; dedupe
//! state lives on the class. The Rust port keeps the observable
//! registry behavior — lookup by name, insertion-ordered listing,
//! overwrite-on-reregister keeping the original position, and the
//! `web_search` → `page_visit` → alphabetical render order — but
//! a [`ToolRegistry`] is an owned value holding one `Arc<dyn Tool>`
//! per name, so each research run registers and resets its own
//! tools instead of sharing mutable global state.
//!
//! The built-in tools are registered explicitly by
//! [`ToolRegistry::with_default_tools`], mirroring Python's
//! import-order registration (`tools/__init__.py` imports
//! `web_scraper` before `web_search`, so `list_tools()` yields
//! `["page_visit", "web_search"]`):
//!
//! * `web_search` is wired to the real
//!   [`crate::tools::web_search::WebSearchTool`] through an
//!   adapter (its inherent `execute` takes typed queries plus the
//!   run config, which Python reads from the global config).
//! * `page_visit` is wired to the real
//!   [`crate::tools::page_visit::PageVisitTool`] through an
//!   adapter (its inherent `execute` takes typed URLs plus the
//!   run question and config, which Python reads from globals).

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Map, Value};

use crate::config::settings::AgentConfig;
use crate::error::ServiceError;
use crate::reasoning::literals::{py_repr_str, LiteralValue};

use super::history::ToolHistory;
use super::page_visit;
use super::web_search;

/// Ordered tool-call arguments: the Python `**kwargs` dict an
/// action carries into a tool.
///
/// Insertion order is preserved (Python dicts are ordered), and
/// [`ToolArguments::insert`] has dict-assignment semantics: a new
/// key is appended, an existing key keeps its position and takes
/// the new value. Agent dispatch relies on this when it injects
/// the current question (`arguments["question"] = question`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolArguments {
    entries: Vec<(String, LiteralValue)>,
}

impl ToolArguments {
    /// An empty argument set.
    pub fn new() -> ToolArguments {
        ToolArguments::default()
    }

    /// Arguments from ordered pairs; a repeated key keeps its
    /// first position and takes the later value (dict semantics).
    pub fn from_pairs<I, S>(pairs: I) -> ToolArguments
    where
        I: IntoIterator<Item = (S, LiteralValue)>,
        S: Into<String>,
    {
        let mut arguments = ToolArguments::new();
        for (key, value) in pairs {
            arguments.insert(key, value);
        }
        arguments
    }

    /// Insert `key`/`value` with Python dict-assignment semantics.
    pub fn insert(&mut self, key: impl Into<String>, value: LiteralValue) {
        let key = key.into();
        match self.entries.iter_mut().find(|(k, _)| *k == key) {
            Some((_, existing)) => *existing = value,
            None => self.entries.push((key, value)),
        }
    }

    /// The value for `key`, if present.
    pub fn get(&self, key: &str) -> Option<&LiteralValue> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Whether `key` is present.
    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// The value for `key` when it is a string, else `None`.
    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key) {
            Some(LiteralValue::String(s)) => Some(s),
            _ => None,
        }
    }

    /// The value for `key` as a list of strings.
    ///
    /// A missing key or a non-list/tuple value yields an empty
    /// list (the Python tools then take their "no queries/URLs
    /// provided" path through `kwargs.get(key, [])`). String
    /// items are taken as-is; other literal items are rendered
    /// with their Python string spelling, since the typed tool
    /// implementations only accept strings.
    pub fn get_string_list(&self, key: &str) -> Vec<String> {
        match self.get(key) {
            Some(LiteralValue::List(items)) | Some(LiteralValue::Tuple(items)) => items
                .iter()
                .map(|item| match item {
                    LiteralValue::String(s) => s.clone(),
                    other => other.to_python_string(),
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Ordered `(key, value)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &LiteralValue)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    /// The ordered pairs as a slice (the same shape the parsed
    /// `Action` carries, for interop with dispatch).
    pub fn as_pairs(&self) -> &[(String, LiteralValue)] {
        &self.entries
    }

    /// The ordered pairs mutably (for interop with types that
    /// store arguments as a plain `Vec` of pairs).
    pub fn as_pairs_mut(&mut self) -> &mut Vec<(String, LiteralValue)> {
        &mut self.entries
    }

    /// Number of arguments.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether there are no arguments.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// JSON object form of these arguments, for tool events.
    pub fn to_json_value(&self) -> Value {
        let mut object = Map::new();
        for (key, value) in &self.entries {
            object.insert(key.clone(), literal_to_json(value));
        }
        Value::Object(object)
    }
}

impl From<Vec<(String, LiteralValue)>> for ToolArguments {
    fn from(entries: Vec<(String, LiteralValue)>) -> ToolArguments {
        ToolArguments { entries }
    }
}

impl IntoIterator for ToolArguments {
    type Item = (String, LiteralValue);
    type IntoIter = std::vec::IntoIter<(String, LiteralValue)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

/// Convert a literal argument value to JSON for tool events.
///
/// The argument types model output actually produces (strings,
/// numbers, booleans, `None`, lists/tuples of them) convert
/// exactly. Exotic literals Python's `json` cannot serialize
/// either (complex, bytes, ellipsis) use their Python string
/// spelling; non-finite floats become `null`, matching
/// `serde_json`'s handling.
pub fn literal_to_json(value: &LiteralValue) -> Value {
    match value {
        LiteralValue::None | LiteralValue::Ellipsis => Value::Null,
        LiteralValue::Bool(b) => Value::Bool(*b),
        LiteralValue::Int(i) => match i64::try_from(*i) {
            Ok(v) => Value::Number(v.into()),
            Err(_) => big_int_json(*i),
        },
        LiteralValue::Float(f) => {
            serde_json::Number::from_f64(*f).map_or(Value::Null, Value::Number)
        }
        LiteralValue::Complex(..) | LiteralValue::Bytes(_) => {
            Value::String(value.to_python_string())
        }
        LiteralValue::String(s) => Value::String(s.clone()),
        LiteralValue::List(items) | LiteralValue::Tuple(items) | LiteralValue::Set(items) => {
            Value::Array(items.iter().map(literal_to_json).collect())
        }
        LiteralValue::Dict(entries) => {
            let mut object = Map::new();
            for (key, entry_value) in entries {
                object.insert(key.to_python_string(), literal_to_json(entry_value));
            }
            Value::Object(object)
        }
    }
}

fn big_int_json(value: i128) -> Value {
    // Integers outside i64 range: serde_json can only hold them as
    // f64 or via arbitrary precision (not enabled); keep the exact
    // decimal through a parsed Number when possible.
    value
        .to_string()
        .parse::<serde_json::Number>()
        .map_or(Value::Null, Value::Number)
}

/// Convert a JSON value to a literal argument value.
pub fn literal_from_json(value: &Value) -> LiteralValue {
    match value {
        Value::Null => LiteralValue::None,
        Value::Bool(b) => LiteralValue::Bool(*b),
        Value::Number(number) => {
            if let Some(i) = number.as_i64() {
                LiteralValue::Int(i128::from(i))
            } else if let Some(u) = number.as_u64() {
                LiteralValue::Int(u as i128)
            } else if let Some(f) = number.as_f64() {
                LiteralValue::Float(f)
            } else {
                LiteralValue::String(number.to_string())
            }
        }
        Value::String(s) => LiteralValue::String(s.clone()),
        Value::Array(items) => LiteralValue::List(items.iter().map(literal_from_json).collect()),
        Value::Object(object) => LiteralValue::Dict(
            object
                .iter()
                .map(|(k, v)| (LiteralValue::String(k.clone()), literal_from_json(v)))
                .collect(),
        ),
    }
}

/// Static metadata of one tool: the Python `BaseTool` class
/// attributes `name`, `description`, `argument_schema`,
/// `return_type`, and `suffix`.
///
/// `argument_schema` is an ordered list of
/// argument-name → ordered field pairs, mirroring the Python
/// `Dict[str, Dict[str, Any]]` and its insertion order, so
/// [`ToolMetadata::format_description`] reproduces the Python
/// dict rendering exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolMetadata {
    /// Tool name the model calls, e.g. `"web_search"`.
    pub name: String,
    /// Human/model-facing description.
    pub description: String,
    /// Argument schema entries in Python dict order.
    pub argument_schema: Vec<(String, Vec<(String, LiteralValue)>)>,
    /// Python `return_type`, here always `"string"`.
    pub return_type: String,
    /// Suffix the agent text carries alongside a successful
    /// result (`None` suffix accompanies errors in Python; the
    /// stored value is what successful dispatch returns).
    pub suffix: String,
}

impl ToolMetadata {
    /// Tool named `name` with no description, schema, or suffix.
    pub fn new(name: impl Into<String>) -> ToolMetadata {
        ToolMetadata {
            name: name.into(),
            description: String::new(),
            argument_schema: Vec::new(),
            return_type: String::new(),
            suffix: String::new(),
        }
    }

    /// Builder: set the description.
    pub fn with_description(mut self, description: impl Into<String>) -> ToolMetadata {
        self.description = description.into();
        self
    }

    /// Builder: set the return type.
    pub fn with_return_type(mut self, return_type: impl Into<String>) -> ToolMetadata {
        self.return_type = return_type.into();
        self
    }

    /// Builder: set the success suffix.
    pub fn with_suffix(mut self, suffix: impl Into<String>) -> ToolMetadata {
        self.suffix = suffix.into();
        self
    }

    /// Builder: set one argument's schema fields.
    pub fn with_argument(
        mut self,
        argument: impl Into<String>,
        fields: Vec<(String, LiteralValue)>,
    ) -> ToolMetadata {
        self.argument_schema.push((argument.into(), fields));
        self
    }

    /// Python `repr` of the argument schema dict, exactly as
    /// interpolating the dict into `format_description` renders
    /// it (single-quoted strings, `": "` and `", "` separators).
    pub fn argument_schema_repr(&self) -> String {
        let arguments: Vec<String> = self
            .argument_schema
            .iter()
            .map(|(name, fields)| {
                let fields: Vec<String> = fields
                    .iter()
                    .map(|(key, value)| format!("{}: {}", py_repr_str(key), value.to_python_repr()))
                    .collect();
                format!("{}: {{{}}}", py_repr_str(name), fields.join(", "))
            })
            .collect();
        format!("{{{}}}", arguments.join(", "))
    }

    /// The argument schema as a JSON object (for consumers that
    /// want the structured form rather than the prompt rendering).
    pub fn argument_schema_json(&self) -> Value {
        let mut object = Map::new();
        for (name, fields) in &self.argument_schema {
            let mut field_object = Map::new();
            for (key, value) in fields {
                field_object.insert(key.clone(), literal_to_json(value));
            }
            object.insert(name.clone(), Value::Object(field_object));
        }
        Value::Object(object)
    }

    /// `BaseTool.format_description`: the prompt block for this
    /// tool, byte-for-byte as Python renders it.
    pub fn format_description(&self) -> String {
        format!(
            "- {}: {}\n    Takes inputs: {}\n    Returns an output of type: {}",
            self.name,
            self.description,
            self.argument_schema_repr(),
            self.return_type
        )
    }
}

/// One schema field with a string value, e.g. `("type", "list")`.
fn schema_field_str(key: &str, value: &str) -> (String, LiteralValue) {
    (key.to_string(), LiteralValue::String(value.to_string()))
}

/// Metadata of the built-in `web_search` tool
/// (`WebSearchTool` in `web_search.py`).
pub fn web_search_metadata() -> ToolMetadata {
    ToolMetadata::new(web_search::NAME)
        .with_description(web_search::DESCRIPTION)
        .with_argument(
            "queries",
            vec![
                schema_field_str("type", "list"),
                schema_field_str("description", web_search::QUERIES_ARGUMENT_DESCRIPTION),
            ],
        )
        .with_return_type(web_search::RETURN_TYPE)
        .with_suffix(web_search::SUFFIX)
}

/// Metadata of the built-in `page_visit` tool
/// (`WebScraperTool` in `web_scraper.py`).
///
/// Note the suffix: Python sets `WebScraperTool.suffix =
/// ConfigConstants.SEARCH_SUFFIX` (not `PAGE_VISIT_SUFFIX`), and
/// the port preserves that baseline behavior, so successful page
/// visits carry the search suffix too.
pub fn page_visit_metadata() -> ToolMetadata {
    ToolMetadata::new(page_visit::NAME)
        .with_description(page_visit::DESCRIPTION)
        .with_argument(
            "urls",
            vec![
                schema_field_str("type", "list"),
                schema_field_str("description", page_visit::URLS_ARGUMENT_DESCRIPTION),
            ],
        )
        .with_return_type(page_visit::RETURN_TYPE)
        .with_suffix(page_visit::SUFFIX)
}

/// Stream callback receiving a tool event before execution:
/// the event type (`"tool"` in the default implementation) and
/// its data object, mirroring Python's
/// `Callable[[str, Dict[str, Any]], None]` stream event.
pub type ToolStreamEvent<'a> = &'a (dyn Fn(&str, Value) + Send + Sync);

/// One executable tool. Port of the Python `BaseTool` interface:
/// metadata attributes, `execute(tool_history, **kwargs)`,
/// `reset()`, and the default `execute_stream`.
///
/// Implementations receive the run [`AgentConfig`] explicitly
/// (Python tools read the global config inside `execute`) and
/// the ordered [`ToolArguments`] for the call. Implementations
/// must be `Send + Sync`; per-run mutable state either lives
/// behind interior synchronization (one registered instance is
/// shared, as Python classes are) or is supplied through
/// `tool_history`.
#[async_trait]
pub trait Tool: Send + Sync {
    /// This tool's metadata.
    fn metadata(&self) -> &ToolMetadata;

    /// Tool name, as in `tool.name`.
    fn name(&self) -> &str {
        &self.metadata().name
    }

    /// Suffix returned alongside a successful result, as in
    /// `tool.suffix`.
    fn suffix(&self) -> &str {
        &self.metadata().suffix
    }

    /// Prompt description block, as in
    /// `tool.format_description()`.
    fn format_description(&self) -> String {
        self.metadata().format_description()
    }

    /// Clear per-run tool state (Python `reset()` classmethod,
    /// called by the agent constructor for every registered
    /// tool). The default keeps no state.
    fn reset(&self) {}

    /// Execute the tool with the given arguments (Python
    /// `execute(tool_history, **kwargs)`).
    async fn execute(
        &self,
        tool_history: Option<&mut ToolHistory>,
        arguments: &ToolArguments,
        config: &AgentConfig,
    ) -> Result<String, ServiceError>;

    /// Execute with a tool event emitted first. Default port of
    /// `BaseTool.execute_stream`: emit
    /// `("tool", {"name": name, "arguments": kwargs})` via the
    /// stream callback, then run [`Tool::execute`]. When no
    /// stream callback is supplied this simply executes.
    async fn execute_stream(
        &self,
        stream_event: Option<ToolStreamEvent<'_>>,
        tool_history: Option<&mut ToolHistory>,
        arguments: &ToolArguments,
        config: &AgentConfig,
    ) -> Result<String, ServiceError> {
        if let Some(emit) = stream_event {
            emit(
                "tool",
                serde_json::json!({
                    "name": self.name(),
                    "arguments": arguments.to_json_value(),
                }),
            );
        }
        self.execute(tool_history, arguments, config).await
    }
}

/// A tool entry carrying only metadata, with no executor.
///
/// Used for explicitly registered entries that carry only
/// metadata (tests and placeholders). Execution fails with
/// [`ServiceError`], which dispatch
/// surfaces as `Error executing <name>: <message>` with no
/// suffix, exactly as it surfaces a failing Python tool.
#[derive(Clone, Debug)]
pub struct MetadataTool {
    metadata: ToolMetadata,
}

impl MetadataTool {
    /// A metadata-only tool for `metadata`.
    pub fn new(metadata: ToolMetadata) -> MetadataTool {
        MetadataTool { metadata }
    }
}

#[async_trait]
impl Tool for MetadataTool {
    fn metadata(&self) -> &ToolMetadata {
        &self.metadata
    }

    async fn execute(
        &self,
        _tool_history: Option<&mut ToolHistory>,
        _arguments: &ToolArguments,
        _config: &AgentConfig,
    ) -> Result<String, ServiceError> {
        Err(ServiceError::upstream(
            None,
            None,
            format!(
                "tool '{}' has no registered implementation",
                self.metadata.name
            ),
        ))
    }
}

/// Adapts the inherent [`web_search::WebSearchTool`] (typed
/// `queries` parameter, per-run config, `&mut self` state) to
/// the [`Tool`] trait. The wrapped tool lives behind a mutex so
/// the single registered instance can be shared as an
/// `Arc<dyn Tool>`, mirroring Python's class-level dedupe set.
struct WebSearchToolAdapter {
    metadata: ToolMetadata,
    // Tokio mutex (unlike `std`'s, its guard is `Send`): the
    // inherent tool's `&mut self` state must stay locked across
    // the awaited execution inside this `Send` future.
    inner: tokio::sync::Mutex<web_search::WebSearchTool>,
}

impl WebSearchToolAdapter {
    fn new() -> WebSearchToolAdapter {
        WebSearchToolAdapter {
            metadata: web_search_metadata(),
            inner: tokio::sync::Mutex::new(web_search::WebSearchTool::default()),
        }
    }
}

#[async_trait]
impl Tool for WebSearchToolAdapter {
    fn metadata(&self) -> &ToolMetadata {
        &self.metadata
    }

    fn reset(&self) {
        // `reset` is synchronous (Python's is a plain classmethod
        // the agent calls at construction, when no execution is
        // in flight), so a non-blocking lock is sufficient here.
        if let Ok(mut inner) = self.inner.try_lock() {
            inner.reset();
        }
    }

    async fn execute(
        &self,
        tool_history: Option<&mut ToolHistory>,
        arguments: &ToolArguments,
        config: &AgentConfig,
    ) -> Result<String, ServiceError> {
        // Inherent `WebSearchTool::execute_literal` (raw queries
        // argument normalized like Python kwargs handling, so a
        // string argument slices and iterates per character);
        // method resolution prefers it over this trait method.
        let result = self
            .inner
            .lock()
            .await
            .execute_literal(tool_history, arguments.get("queries"), config)
            .await;
        Ok(result)
    }
}

/// Adapts the inherent [`page_visit::PageVisitTool`] (typed `urls`
/// parameter, run question and config, `&mut self` state) to the
/// [`Tool`] trait, mirroring [`WebSearchToolAdapter`]: the wrapped
/// tool lives behind a tokio mutex so the single registered
/// instance can be shared as an `Arc<dyn Tool>`, mirroring
/// Python's class-level visited set.
struct PageVisitToolAdapter {
    metadata: ToolMetadata,
    inner: tokio::sync::Mutex<page_visit::PageVisitTool>,
}

impl PageVisitToolAdapter {
    fn new() -> PageVisitToolAdapter {
        PageVisitToolAdapter {
            metadata: page_visit_metadata(),
            inner: tokio::sync::Mutex::new(page_visit::PageVisitTool::default()),
        }
    }
}

#[async_trait]
impl Tool for PageVisitToolAdapter {
    fn metadata(&self) -> &ToolMetadata {
        &self.metadata
    }

    fn reset(&self) {
        // See `WebSearchToolAdapter::reset`: a non-blocking lock
        // suffices at agent-construction time.
        if let Ok(mut inner) = self.inner.try_lock() {
            inner.reset();
        }
    }

    async fn execute(
        &self,
        tool_history: Option<&mut ToolHistory>,
        arguments: &ToolArguments,
        config: &AgentConfig,
    ) -> Result<String, ServiceError> {
        // Inherent `PageVisitTool::execute_literal` (raw urls and
        // question arguments normalized like Python kwargs
        // handling); method resolution prefers it over this trait
        // method.
        let result = self
            .inner
            .lock()
            .await
            .execute_literal(
                tool_history,
                arguments.get("urls"),
                arguments.get("question"),
                config,
            )
            .await;
        Ok(result)
    }
}

/// Registry of tools by name. Port of `ToolRegistry`.
///
/// Entries keep Python dict insertion order for
/// [`ToolRegistry::list_tools`]; re-registering an existing name
/// replaces the tool but keeps its original position, as dict
/// assignment does. See the module docs for how this differs
/// from Python's process-global singleton.
#[derive(Clone, Default)]
pub struct ToolRegistry {
    tools: Vec<(String, Arc<dyn Tool>)>,
}

impl ToolRegistry {
    /// An empty registry.
    pub fn new() -> ToolRegistry {
        ToolRegistry::default()
    }

    /// A registry with the built-in tools registered explicitly,
    /// in Python's import order: `page_visit` first, then
    /// `web_search` (see module docs).
    pub fn with_default_tools() -> ToolRegistry {
        let mut registry = ToolRegistry::new();
        // Registration cannot fail: both names are non-empty.
        registry
            .register(Arc::new(PageVisitToolAdapter::new()))
            .expect("page_visit metadata has a name");
        registry
            .register(Arc::new(WebSearchToolAdapter::new()))
            .expect("web_search metadata has a name");
        registry
    }

    /// Register `tool` under its metadata name.
    ///
    /// Python raises `ValueError` when a tool class has no name;
    /// here an empty metadata name is an [`ServiceError::Input`].
    /// Re-registering a name replaces the previous tool in place.
    pub fn register(&mut self, tool: Arc<dyn Tool>) -> Result<(), ServiceError> {
        let name = tool.name().to_string();
        if name.is_empty() {
            return Err(ServiceError::input("Tool must have a name"));
        }
        match self.tools.iter_mut().find(|(n, _)| *n == name) {
            Some((_, existing)) => *existing = tool,
            None => self.tools.push((name, tool)),
        }
        Ok(())
    }

    /// The registered tool named `name`, if any
    /// (Python `get_tool`).
    pub fn get_tool(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, tool)| tool.clone())
    }

    /// Metadata of the tool named `name`, if registered.
    pub fn get_metadata(&self, name: &str) -> Option<&ToolMetadata> {
        self.tools
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, tool)| tool.metadata())
    }

    /// Registered tool names in insertion order
    /// (Python `list_tools`).
    pub fn list_tools(&self) -> Vec<String> {
        self.tools.iter().map(|(name, _)| name.clone()).collect()
    }

    /// All registered tools in insertion order
    /// (Python `get_all_tools` returns the name→class dict).
    pub fn get_all_tools(&self) -> Vec<Arc<dyn Tool>> {
        self.tools.iter().map(|(_, tool)| tool.clone()).collect()
    }

    /// Number of registered tools.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Whether no tools are registered.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Reset every registered tool (the agent constructor calls
    /// `reset()` on each tool class in Python).
    pub fn reset_all(&self) {
        for (_, tool) in &self.tools {
            tool.reset();
        }
    }

    /// Prompt tool definitions for the system/instructions
    /// templates (Python `format_tool_descriptions`).
    ///
    /// Tools are ordered `web_search` first, then `page_visit`,
    /// then alphabetically by name — Python's sort key
    /// `(name != "web_search", name != "page_visit", name)` —
    /// regardless of registration order. The result is
    /// `"*You only have access to these tools:\n"` followed by
    /// the blocks joined with `"\n"` (no trailing newline).
    pub fn format_tool_descriptions(&self) -> String {
        let mut tools: Vec<&(String, Arc<dyn Tool>)> = self.tools.iter().collect();
        tools.sort_by(|(a_name, _), (b_name, _)| sort_key(a_name).cmp(&sort_key(b_name)));
        let descriptions: Vec<String> = tools
            .iter()
            .map(|(_, tool)| tool.format_description())
            .collect();
        format!(
            "*You only have access to these tools:\n{}",
            descriptions.join("\n")
        )
    }
}

/// Python render-order key: `web_search` first, `page_visit`
/// second, everything else alphabetical.
fn sort_key(name: &str) -> (bool, bool, &str) {
    (name != "web_search", name != "page_visit", name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning::prompts;

    fn mock_metadata(name: &str, description: &str) -> ToolMetadata {
        ToolMetadata::new(name)
            .with_description(description)
            .with_return_type("string")
    }

    fn register_metadata(registry: &mut ToolRegistry, metadata: ToolMetadata) {
        registry
            .register(Arc::new(MetadataTool::new(metadata)))
            .unwrap();
    }

    #[test]
    fn builtin_metadata_matches_python_baseline() {
        let web_search = web_search_metadata();
        assert_eq!(web_search.name, "web_search");
        assert_eq!(
            web_search.description,
            "Performs a google web search based on your queries (think a Google search) then returns the top search results but only the title, url and a short snippet of the search results. To get the full content of the search results, you MUST use the page_visit tool."
        );
        assert_eq!(
            web_search.argument_schema_repr(),
            "{'queries': {'type': 'list', 'description': 'The list of queries to perform. Max 2 queries in style of google search.'}}"
        );
        assert_eq!(web_search.return_type, "string");
        assert_eq!(web_search.suffix, prompts::SEARCH_SUFFIX);

        let page_visit = page_visit_metadata();
        assert_eq!(page_visit.name, "page_visit");
        assert_eq!(
            page_visit.description,
            "Retrieves the content of a webpage by accessing the specified URL. This tool simulates a visit to the website and returns the full HTML source code of the page as a string"
        );
        assert_eq!(
            page_visit.argument_schema_repr(),
            "{'urls': {'type': 'list', 'description': 'The list of urls to visit. Max 3 urls.'}}"
        );
        assert_eq!(page_visit.return_type, "string");
        // Python bug preserved: WebScraperTool.suffix is SEARCH_SUFFIX.
        assert_eq!(page_visit.suffix, prompts::SEARCH_SUFFIX);
        assert_ne!(page_visit.suffix.as_str(), prompts::PAGE_VISIT_SUFFIX);
    }

    #[test]
    fn format_description_matches_python_rendering() {
        let metadata = ToolMetadata::new("mock_tool")
            .with_description("Mock tool for testing")
            .with_argument("arg1", vec![schema_field_str("type", "string")])
            .with_return_type("string");
        assert_eq!(
            metadata.format_description(),
            "- mock_tool: Mock tool for testing\n    Takes inputs: {'arg1': {'type': 'string'}}\n    Returns an output of type: string"
        );
        // Empty schema renders as an empty Python dict.
        assert_eq!(ToolMetadata::new("x").argument_schema_repr(), "{}");
    }

    #[test]
    fn default_registry_registers_both_tools_in_python_import_order() {
        let registry = ToolRegistry::with_default_tools();
        // tools/__init__.py imports web_scraper before web_search.
        assert_eq!(registry.list_tools(), vec!["page_visit", "web_search"]);
        assert!(registry.get_tool("web_search").is_some());
        assert!(registry.get_tool("page_visit").is_some());
        assert!(registry.get_tool("nonexistent_tool").is_none());
        assert_eq!(
            registry.get_metadata("web_search").unwrap().name,
            "web_search"
        );
    }

    #[test]
    fn default_format_descriptions_match_python_baseline_exactly() {
        let registry = ToolRegistry::with_default_tools();
        // Captured from Python `format_tool_descriptions()` on the
        // baseline (web_search sorts before page_visit).
        let expected = concat!(
            "*You only have access to these tools:\n",
            "- web_search: Performs a google web search based on your queries (think a Google search) then returns the top search results but only the title, url and a short snippet of the search results. To get the full content of the search results, you MUST use the page_visit tool.\n",
            "    Takes inputs: {'queries': {'type': 'list', 'description': 'The list of queries to perform. Max 2 queries in style of google search.'}}\n",
            "    Returns an output of type: string\n",
            "- page_visit: Retrieves the content of a webpage by accessing the specified URL. This tool simulates a visit to the website and returns the full HTML source code of the page as a string\n",
            "    Takes inputs: {'urls': {'type': 'list', 'description': 'The list of urls to visit. Max 3 urls.'}}\n",
            "    Returns an output of type: string",
        );
        assert_eq!(registry.format_tool_descriptions(), expected);
        // The registered web_search adapter renders identically
        // to its metadata (and to web_search::format_description).
        assert_eq!(
            registry
                .get_tool("web_search")
                .unwrap()
                .format_description(),
            web_search::format_description()
        );
    }

    #[test]
    fn empty_registry_lists_nothing_and_renders_header_only() {
        let registry = ToolRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(registry.list_tools(), Vec::<String>::new());
        assert!(registry.get_all_tools().is_empty());
        assert_eq!(
            registry.format_tool_descriptions(),
            "*You only have access to these tools:\n"
        );
    }

    #[test]
    fn register_without_name_is_an_input_error() {
        let mut registry = ToolRegistry::new();
        let error = registry
            .register(Arc::new(MetadataTool::new(ToolMetadata::new(""))))
            .unwrap_err();
        assert_eq!(error.kind(), "input");
        assert!(error.public_message().contains("must have a name"));
        assert!(registry.is_empty());
    }

    #[test]
    fn reregistering_replaces_tool_keeping_position() {
        let mut registry = ToolRegistry::new();
        register_metadata(&mut registry, mock_metadata("mock_tool", "first"));
        register_metadata(&mut registry, mock_metadata("other_tool", "other"));
        register_metadata(&mut registry, mock_metadata("mock_tool", "second"));
        assert_eq!(registry.list_tools(), vec!["mock_tool", "other_tool"]);
        assert_eq!(
            registry.get_metadata("mock_tool").unwrap().description,
            "second"
        );
        assert_eq!(registry.get_all_tools().len(), 2);
    }

    #[test]
    fn render_order_is_web_search_then_page_visit_then_alphabetical() {
        // Mirrors test_tool_sorting_in_descriptions: register in
        // the wrong order on purpose.
        let mut registry = ToolRegistry::new();
        register_metadata(&mut registry, mock_metadata("z_tool", "Z tool"));
        register_metadata(
            &mut registry,
            mock_metadata("page_visit", "Page visit tool"),
        );
        register_metadata(
            &mut registry,
            mock_metadata("web_search", "Web search tool"),
        );
        register_metadata(&mut registry, mock_metadata("a_tool", "A tool"));

        let description = registry.format_tool_descriptions();
        assert!(description.index_of("web_search") < description.index_of("page_visit"));
        assert!(description.index_of("page_visit") < description.index_of("a_tool"));
        assert!(description.index_of("a_tool") < description.index_of("z_tool"));
        // Listing keeps registration (insertion) order instead.
        assert_eq!(
            registry.list_tools(),
            vec!["z_tool", "page_visit", "web_search", "a_tool"]
        );
    }

    #[test]
    fn single_tool_format_matches_python_expectation() {
        let mut registry = ToolRegistry::new();
        register_metadata(
            &mut registry,
            ToolMetadata::new("mock_tool")
                .with_description("Mock tool for testing")
                .with_argument("arg1", vec![schema_field_str("type", "string")])
                .with_return_type("string"),
        );
        assert_eq!(
            registry.format_tool_descriptions(),
            "*You only have access to these tools:\n\
             - mock_tool: Mock tool for testing\n    \
             Takes inputs: {'arg1': {'type': 'string'}}\n    \
             Returns an output of type: string"
        );
    }

    #[test]
    fn arguments_preserve_order_and_dict_assignment_semantics() {
        let mut arguments = ToolArguments::from_pairs([
            (
                "queries",
                LiteralValue::List(vec![LiteralValue::String("q".into())]),
            ),
            ("question", LiteralValue::String("old".into())),
        ]);
        // Dict assignment: existing key keeps position, new value.
        arguments.insert("question", LiteralValue::String("new".into()));
        arguments.insert("extra", LiteralValue::Int(3));
        let keys: Vec<&str> = arguments.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, vec!["queries", "question", "extra"]);
        assert_eq!(arguments.get_str("question"), Some("new"));
        assert_eq!(arguments.get_string_list("queries"), vec!["q".to_string()]);
        assert!(arguments.get_string_list("missing").is_empty());
        assert_eq!(
            arguments.to_json_value(),
            serde_json::json!({
                "queries": ["q"],
                "question": "new",
                "extra": 3,
            })
        );
    }

    trait IndexOf {
        fn index_of(&self, needle: &str) -> usize;
    }

    impl IndexOf for String {
        fn index_of(&self, needle: &str) -> usize {
            self.find(needle).expect("needle present")
        }
    }
}
