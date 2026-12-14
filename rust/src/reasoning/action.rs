//! R14/R15: parse and render one bare tool-call action.
//!
//! Mirrors `ii_researcher/reasoning/models/action.py`:
//!
//! * [`Action::from_string`] parses `name(key=value, ...)` where the
//!   function is a bare identifier (grouping parentheses around it are
//!   accepted, as `ast` collapses them). Attribute or subscript
//!   functions are rejected.
//! * Only keyword arguments become [`Action::arguments`]; positional
//!   arguments before the first keyword (including `*args` and
//!   arbitrary expressions) are ignored exactly as Python ignores
//!   `call.args`, while `**kwargs` unpacking and any plain positional
//!   argument after a keyword are rejected, as Python syntax requires.
//! * A repeated keyword keeps its first position with the last value,
//!   matching Python dict assignment.
//! * When extra statements follow the call on a later line or after
//!   `;`, only the first call is used, matching `tree.body[0]`.
//! * [`Action::to_string`] renders in insertion order; string values
//!   are wrapped in double quotes with no escaping, and other values
//!   use their Python `str` spelling (see [`LiteralValue`]).
//!
//! Argument values are read by [`parse_literal`]; executable
//! expressions are rejected there.

use std::fmt;

use crate::error::ServiceError;
use crate::reasoning::literals::{parse_literal, LiteralError, LiteralValue};

/// One parsed tool-call action: a bare name plus ordered arguments.
#[derive(Debug, Clone, PartialEq)]
pub struct Action {
    /// The bare function name.
    pub name: String,
    /// Keyword arguments in first-appearance order.
    pub arguments: Vec<(String, LiteralValue)>,
}

impl Action {
    /// Build an action from a name and ordered arguments.
    pub fn new(name: impl Into<String>, arguments: Vec<(String, LiteralValue)>) -> Self {
        Action {
            name: name.into(),
            arguments,
        }
    }

    /// The value bound to `key`, if present.
    pub fn get(&self, key: &str) -> Option<&LiteralValue> {
        self.arguments
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    /// Parse `name(arg1=value1, arg2=value2)` mirroring
    /// `Action.from_string`.
    pub fn from_string(source: &str) -> Result<Action, ActionError> {
        let stripped = source.trim();
        if !stripped.ends_with(')') || !stripped.contains('(') {
            return Err(ActionError::InvalidFormat(format!(
                "String must be in format 'name(arg1=value1, arg2=...)' but got {stripped}"
            )));
        }
        let chars: Vec<char> = stripped.chars().collect();
        CallParser { chars, pos: 0 }.parse_call()
    }

    /// Render as `name(arg1=value1, ...)` mirroring `Action.to_string`.
    /// The inherent name is deliberate Python-API parity for callers.
    #[allow(clippy::inherent_to_string)]
    pub fn to_string(&self) -> String {
        let parts: Vec<String> = self
            .arguments
            .iter()
            .map(|(key, value)| match value {
                LiteralValue::String(text) => format!("{key}=\"{text}\""),
                other => format!("{key}={}", other.to_python_string()),
            })
            .collect();
        format!("{}({})", self.name, parts.join(", "))
    }
}

/// Parse an action string; free-function alias of [`Action::from_string`].
pub fn parse_action(source: &str) -> Result<Action, ActionError> {
    Action::from_string(source)
}

/// Why an action string was rejected. Messages mirror the Python
/// `ValueError` texts from `Action.from_string` as closely as the
/// shape allows.
#[derive(Debug, Clone, PartialEq)]
pub enum ActionError {
    /// The string is not a bare `name(...)` call, or uses `**` unpacking.
    InvalidFormat(String),
    /// The string is not syntactically a call.
    InvalidSyntax(String),
    /// A keyword value is not a readable literal.
    Literal(LiteralError),
}

impl fmt::Display for ActionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ActionError::InvalidFormat(msg) => {
                write!(f, "Invalid action string format: {msg}")
            }
            ActionError::InvalidSyntax(msg) => {
                write!(f, "Invalid action string syntax: {msg}")
            }
            ActionError::Literal(err) => {
                write!(f, "Invalid action string format: {err}")
            }
        }
    }
}

impl std::error::Error for ActionError {}

impl From<LiteralError> for ActionError {
    fn from(err: LiteralError) -> Self {
        ActionError::Literal(err)
    }
}

impl From<ActionError> for ServiceError {
    /// Parse failures surface at the service boundary as input errors.
    fn from(err: ActionError) -> Self {
        ServiceError::input(err.to_string())
    }
}

const HARD_KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield",
];

struct CallParser {
    chars: Vec<char>,
    pos: usize,
}

impl CallParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        loop {
            while matches!(self.peek(), Some(c) if c.is_whitespace()) {
                self.pos += 1;
            }
            if self.peek() == Some('#') {
                while matches!(self.peek(), Some(c) if c != '\n') {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn parse_call(&mut self) -> Result<Action, ActionError> {
        self.skip_ws();
        let mut grouping = 0usize;
        while self.peek() == Some('(') {
            self.pos += 1;
            grouping += 1;
            self.skip_ws();
        }
        let name = self.parse_identifier()?;
        match name.as_str() {
            "True" | "False" | "None" => {
                return Err(ActionError::InvalidFormat(
                    "Action name must be a valid identifier".to_string(),
                ));
            }
            other if HARD_KEYWORDS.contains(&other) => {
                return Err(ActionError::InvalidSyntax("invalid syntax".to_string()));
            }
            _ => {}
        }
        self.skip_ws();
        // `(f)(...)` groups only the name; `(f(...))` wraps the whole
        // call. Python accepts both because parentheses collapse.
        let wrapped_call = grouping > 0 && self.peek() == Some('(');
        if !wrapped_call {
            for _ in 0..grouping {
                self.skip_ws();
                if self.peek() != Some(')') {
                    return Err(ActionError::InvalidFormat(
                        "String must contain a valid function call".to_string(),
                    ));
                }
                self.pos += 1;
            }
        }
        self.skip_ws();
        match self.peek() {
            Some('(') => {
                self.pos += 1;
            }
            Some('.') | Some('[') => {
                return Err(ActionError::InvalidFormat(
                    "Action name must be a valid identifier".to_string(),
                ));
            }
            _ => {
                return Err(ActionError::InvalidFormat(
                    "String must contain a valid function call".to_string(),
                ));
            }
        }
        let mut arguments: Vec<(String, LiteralValue)> = Vec::new();
        let mut seen_keyword = false;
        self.skip_ws();
        if self.peek() == Some(')') {
            self.pos += 1;
        } else {
            loop {
                let segment = self.scan_segment()?;
                process_segment(&segment, &mut arguments, &mut seen_keyword)?;
                self.skip_ws();
                match self.peek() {
                    Some(',') => {
                        self.pos += 1;
                        self.skip_ws();
                        if self.peek() == Some(')') {
                            self.pos += 1;
                            break;
                        }
                    }
                    Some(')') => {
                        self.pos += 1;
                        break;
                    }
                    _ => {
                        return Err(ActionError::InvalidSyntax("invalid syntax".to_string()));
                    }
                }
            }
        }
        if wrapped_call {
            for _ in 0..grouping {
                self.skip_ws();
                if self.peek() != Some(')') {
                    return Err(ActionError::InvalidSyntax("invalid syntax".to_string()));
                }
                self.pos += 1;
            }
        }
        self.check_trailing()?;
        Ok(Action { name, arguments })
    }

    fn parse_identifier(&mut self) -> Result<String, ActionError> {
        self.skip_ws();
        match self.peek() {
            Some(c) if c == '_' || c.is_alphabetic() => {}
            _ => {
                return Err(ActionError::InvalidFormat(
                    "Action name must be a valid identifier".to_string(),
                ));
            }
        }
        let start = self.pos;
        while matches!(self.peek(), Some(c) if c == '_' || c.is_alphanumeric()) {
            self.pos += 1;
        }
        Ok(self.chars[start..self.pos].iter().collect())
    }

    /// Collect one argument's source text, stopping at the top-level
    /// `,` or closing `)` that ends it (neither consumed). Comments
    /// are dropped; string contents are kept verbatim.
    fn scan_segment(&mut self) -> Result<String, ActionError> {
        let mut segment = String::new();
        let mut depth = 0usize;
        loop {
            let Some(c) = self.peek() else {
                return Ok(segment);
            };
            if c == '#' {
                // Comment text never reaches the segment; the newline
                // itself is kept by the next iteration.
                while matches!(self.peek(), Some(ch) if ch != '\n') {
                    self.pos += 1;
                }
                continue;
            }
            if is_string_start(&self.chars, self.pos) {
                let end = scan_string_token(&self.chars, self.pos)?;
                segment.extend(&self.chars[self.pos..end]);
                self.pos = end;
                continue;
            }
            match c {
                '(' | '[' | '{' => {
                    depth += 1;
                    segment.push(c);
                    self.pos += 1;
                }
                ')' | ']' | '}' => {
                    if depth == 0 {
                        return Ok(segment);
                    }
                    depth -= 1;
                    segment.push(c);
                    self.pos += 1;
                }
                ',' if depth == 0 => return Ok(segment),
                _ => {
                    segment.push(c);
                    self.pos += 1;
                }
            }
        }
    }

    /// Validate whatever follows the call. Python parses the whole
    /// input as a module and uses only the first statement, so
    /// trailing comments are ignorable and trailing statements after
    /// a newline or `;` must themselves be syntactically valid.
    /// Same-line junk and unexpected indentation are rejected.
    fn check_trailing(&mut self) -> Result<(), ActionError> {
        let invalid = || ActionError::InvalidSyntax("invalid syntax".to_string());
        let mut i = self.pos;
        let mut seen_separator = false;
        let mut at_line_start = false;
        let mut line_indent = 0usize;
        let code_start = loop {
            match self.chars.get(i) {
                None => return Ok(()),
                Some('\n') => {
                    seen_separator = true;
                    at_line_start = true;
                    line_indent = 0;
                    i += 1;
                }
                Some(';') => {
                    seen_separator = true;
                    at_line_start = false;
                    i += 1;
                }
                Some(' ') | Some('\t') | Some('\r') => {
                    if at_line_start {
                        line_indent += 1;
                    }
                    i += 1;
                }
                Some('#') => {
                    at_line_start = false;
                    while matches!(self.chars.get(i), Some(c) if *c != '\n') {
                        i += 1;
                    }
                }
                Some(_) => break i,
            }
        };
        if !seen_separator || (at_line_start && line_indent > 0) {
            return Err(invalid());
        }
        let tail: String = self.chars[code_start..].iter().collect();
        if crate::reasoning::fences::is_valid_python_module(&tail) {
            Ok(())
        } else {
            Err(invalid())
        }
    }
}

fn process_segment(
    segment: &str,
    arguments: &mut Vec<(String, LiteralValue)>,
    seen_keyword: &mut bool,
) -> Result<(), ActionError> {
    let trimmed = segment.trim();
    if trimmed.is_empty() {
        return Err(ActionError::InvalidSyntax("invalid syntax".to_string()));
    }
    if trimmed.starts_with("**") {
        return Err(ActionError::InvalidFormat(
            "All arguments must be named (keyword arguments)".to_string(),
        ));
    }
    if let Some(rest) = trimmed.strip_prefix('*') {
        if rest.trim().is_empty() {
            return Err(ActionError::InvalidSyntax(
                "Invalid star expression".to_string(),
            ));
        }
        return Ok(()); // Starred positional: ignored, as Python ignores args.
    }
    let chars: Vec<char> = trimmed.chars().collect();
    if let Some(eq) = keyword_equals_at(&chars) {
        let name: String = chars[..name_end(&chars)].iter().collect();
        if HARD_KEYWORDS.contains(&name.as_str()) {
            return Err(ActionError::InvalidSyntax("invalid syntax".to_string()));
        }
        let value_text: String = chars[eq + 1..].iter().collect();
        let value = parse_literal(&value_text)?;
        *seen_keyword = true;
        match arguments.iter_mut().find(|(k, _)| *k == name) {
            Some((_, slot)) => *slot = value,
            None => arguments.push((name, value)),
        }
        return Ok(());
    }
    if has_top_level_assign(&chars, 0)
        || (trimmed.starts_with('(') && has_top_level_assign(&chars, 1))
    {
        return Err(ActionError::InvalidSyntax(
            "expression cannot contain assignment".to_string(),
        ));
    }
    if *seen_keyword {
        return Err(ActionError::InvalidSyntax(
            "positional argument follows keyword argument".to_string(),
        ));
    }
    Ok(()) // Positional argument: ignored without evaluation.
}

fn name_end(chars: &[char]) -> usize {
    let mut i = 0;
    while i < chars.len() && (chars[i] == '_' || chars[i].is_alphanumeric()) {
        i += 1;
    }
    i
}

/// If the segment begins with `identifier`, whitespace, and a single
/// `=` (not `==`), return the index of that `=`.
fn keyword_equals_at(chars: &[char]) -> Option<usize> {
    if chars.is_empty() || !(chars[0] == '_' || chars[0].is_alphabetic()) {
        return None;
    }
    let mut i = name_end(chars);
    while i < chars.len() && chars[i].is_whitespace() {
        i += 1;
    }
    if chars.get(i) == Some(&'=')
        && chars.get(i + 1) != Some(&'=')
        && chars.get(i + 1) != Some(&'>')
    {
        Some(i)
    } else {
        None
    }
}

/// Whether a single `=` (not `==`, `>=`, `<=`, `!=`, `:=`) appears at
/// the given bracket depth, outside strings.
fn has_top_level_assign(chars: &[char], target_depth: usize) -> bool {
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        if is_string_start(chars, i) {
            i = scan_string_token(chars, i).unwrap_or(chars.len());
            continue;
        }
        match chars[i] {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            '=' if depth == target_depth => {
                let prev = if i > 0 { Some(chars[i - 1]) } else { None };
                let next = chars.get(i + 1);
                if !matches!(
                    prev,
                    Some('=') | Some('<') | Some('>') | Some('!') | Some(':')
                ) && next != Some(&'=')
                {
                    return true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    false
}

fn is_string_start(chars: &[char], start: usize) -> bool {
    let mut i = start;
    match chars.get(i) {
        Some('"') | Some('\'') => true,
        Some(c) if "rRbBuUfF".contains(*c) => {
            while matches!(chars.get(i), Some(ch) if "rRbBuUfF".contains(*ch)) {
                i += 1;
            }
            matches!(chars.get(i), Some('"') | Some('\''))
        }
        _ => false,
    }
}

/// Return the index just past the string token starting at `start`.
fn scan_string_token(chars: &[char], mut i: usize) -> Result<usize, ActionError> {
    while matches!(chars.get(i), Some(c) if "rRbBuUfF".contains(*c)) {
        i += 1;
    }
    let quote = match chars.get(i) {
        Some(q @ ('"' | '\'')) => *q,
        _ => return Err(ActionError::InvalidSyntax("invalid syntax".to_string())),
    };
    let triple = chars.get(i + 1) == Some(&quote) && chars.get(i + 2) == Some(&quote);
    i += if triple { 3 } else { 1 };
    loop {
        let Some(c) = chars.get(i).copied() else {
            return Err(ActionError::InvalidSyntax(
                "unterminated string literal".to_string(),
            ));
        };
        if c == '\\' {
            i += 2;
            continue;
        }
        if c == '\n' && !triple {
            return Err(ActionError::InvalidSyntax(
                "unterminated string literal".to_string(),
            ));
        }
        if c == quote {
            if triple {
                if chars.get(i + 1) == Some(&quote) && chars.get(i + 2) == Some(&quote) {
                    return Ok(i + 3);
                }
                i += 1;
                continue;
            }
            return Ok(i + 1);
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning::literals::LiteralValue as V;

    fn ok(src: &str) -> Action {
        Action::from_string(src).unwrap_or_else(|e| panic!("{src:?} should parse: {e}"))
    }

    fn bad(src: &str) {
        assert!(
            Action::from_string(src).is_err(),
            "{src:?} should be rejected"
        );
    }

    #[test]
    fn parses_basics() {
        let a = ok("search(query=\"test query\")");
        assert_eq!(a.name, "search");
        assert_eq!(a.get("query"), Some(&V::String("test query".to_string())));

        let a = ok("analyze(text=\"sample text\", max_tokens=100, include_metadata=True)");
        assert_eq!(a.get("max_tokens"), Some(&V::Int(100)));
        assert_eq!(a.get("include_metadata"), Some(&V::Bool(true)));

        let a = ok("list_all()");
        assert_eq!(a.name, "list_all");
        assert!(a.arguments.is_empty());

        let a = ok("complex_action(numbers=[1, 2, 3], mapping={\"a\": 1, \"b\": 2}, flag=True, value=None)");
        assert_eq!(
            a.get("numbers"),
            Some(&V::List(vec![V::Int(1), V::Int(2), V::Int(3)]))
        );
        assert_eq!(a.get("flag"), Some(&V::Bool(true)));
        assert_eq!(a.get("value"), Some(&V::None));

        let a =
            ok("nested_action(data={\"items\": [1, 2, {\"nested\": True}], \"tuple\": (1, 2, 3)})");
        let data = a.get("data").expect("data argument");
        assert_eq!(
            data.dict_get_str("tuple"),
            Some(&V::Tuple(vec![V::Int(1), V::Int(2), V::Int(3)]))
        );
    }

    #[test]
    fn positional_arguments_are_ignored_and_unpacking_rejected() {
        // Python ignores call.args entirely, even variables and *args.
        assert!(ok("f(some_var)").arguments.is_empty());
        assert!(ok("f(1, 2)").arguments.is_empty());
        assert!(ok("f(x==1)").arguments.is_empty());
        let a = ok("f(*[1, 2], x=1)");
        assert_eq!(a.arguments.len(), 1);
        let a = ok("f(x=1, *args)");
        assert_eq!(a.get("x"), Some(&V::Int(1)));
        bad("f(**{\"x\": 1})");
        bad("f(*)");
    }

    #[test]
    fn repeated_keywords_keep_first_position_with_last_value() {
        let a = ok("f(x=1, x=2)");
        assert_eq!(a.arguments, vec![("x".to_string(), V::Int(2))]);
        assert_eq!(ok("f(a=1, b=2, a=3)").to_string(), "f(a=3, b=2)");
    }

    #[test]
    fn positional_after_keyword_is_rejected() {
        // Python syntax: plain positional args may not follow a
        // keyword argument, even with a starred arg between them.
        for src in [
            "f(x=1, 2)",
            "f(x=1, y)",
            "f(x=1, *a, 2)",
            "f(1, *a, x=2, 3)",
        ] {
            bad(src);
        }
        assert_eq!(ok("f(*a, 2, x=1)").get("x"), Some(&V::Int(1)));
        assert_eq!(ok("f(x=1, *a)").get("x"), Some(&V::Int(1)));
        assert_eq!(ok("f(x=1, *a, y=2)").get("y"), Some(&V::Int(2)));
    }

    #[test]
    fn wrapped_calls_and_comment_lines() {
        for src in [
            "(f(x=1))",
            "((f(x=1)))",
            "( f(x=1) )",
            "# comment\nf(x=1)",
            "# c1\n# c2\nf(x=1)",
            "# c\n(f(x=1))",
            "# c\nf(x=1)\n# trailing )",
        ] {
            assert_eq!(ok(src).get("x"), Some(&V::Int(1)), "src: {src:?}");
        }
        for src in [
            "(f(x=1)",
            "(f(x=1)))",
            "((f(x=1))",
            "f(x=1))",
            "f(x=1, # inline\n2)",
        ] {
            bad(src);
        }
    }

    #[test]
    fn trailing_comments_need_the_guard_paren() {
        // Python's endswith(")") guard passes when a trailing comment
        // itself ends with `)`, and ast.parse ignores the comment.
        for src in [
            "f(x=1) # done)",
            "f(x=1)\n# done)",
            "f(x=1) # c)\ng(y=2)",
            "f(x=1); # c)",
            "f(x=1)\n# only a comment )",
        ] {
            assert_eq!(ok(src).get("x"), Some(&V::Int(1)), "src: {src:?}");
        }
        bad("f(x=1) # c");
        bad("f(x=1) # c\n");
    }

    #[test]
    fn trailing_module_syntax_is_validated() {
        for src in [
            "f(x=1)\nx = g(y=2)",
            "f(x=1)\nif x:\n    g(y=2)",
            "f(x=1)\nif x: g(y=2)",
            "f(x=1)\ngarbage()",
            "f(x=1); x = g(y=2)",
            "(f(x=1))\ng(y=2)",
        ] {
            assert_eq!(ok(src).name, "f", "src: {src:?}");
        }
        for src in [
            "f(x=1)\nfoo bar)",
            "f(x=1)\n    indented()",
            "f(x=1)\n\tx = g(y=2)",
            "f(x=1)\nx = )",
            "f(x=1) # c)\n    g(y=2)",
            "f(x=1)\n# c\n    g(y=2)",
        ] {
            bad(src);
        }
    }

    #[test]
    fn first_statement_wins_and_same_line_junk_fails() {
        assert_eq!(ok("f(x=1)\ng(y=2)").name, "f");
        assert_eq!(ok("f(x=1); g(y=2)").name, "f");
        bad("f(x=1) g(y=2)");
        bad("x=1\nf(y=2)");
    }

    #[test]
    fn bare_names_only() {
        bad("mod.f(x=1)");
        bad("f[0](x=1)");
        bad("True(x=1)");
        bad("None(x=1)");
        bad("lambda(x=1)");
        assert_eq!(ok("(f)(x=1)").name, "f");
        assert_eq!(ok("((f))(x=1)").name, "f");
        assert_eq!(ok("f ( x = 1 )").name, "f");
        assert_eq!(ok("f(x=1,)").get("x"), Some(&V::Int(1)));
        assert_eq!(ok("f(match=1)").get("match"), Some(&V::Int(1)));
    }

    #[test]
    fn malformed_calls_are_rejected() {
        for src in [
            "not_a_function",
            "missing_parens",
            "incorrect(syntax",
            "wrong_syntax)",
            "invalid argument=value)",
            "no_name(arg=value)",
            "f(class=1)",
            "f(1=2)",
            "f(a.b=1)",
            "f((x=1))",
            "f(x=)",
            "f(=1)",
            "f(x=1,,y=2)",
            "f(x=1) # comment",
            "f(x=g(y=1))",
            "action(arg=variable_name)",
        ] {
            bad(src);
        }
    }

    #[test]
    fn renders_ordered_mixed_types() {
        let src = "f(x=[1, 2], y={\"a\": True}, z=None, w=1.5, v=-3, u=(1, 2), t={1, 2}, s=b\"ab\", r=1+2j)";
        assert_eq!(
            ok(src).to_string(),
            "f(x=[1, 2], y={'a': True}, z=None, w=1.5, v=-3, u=(1, 2), t={1, 2}, s=b'ab', r=(1+2j))"
        );
        let a = Action::new(
            "analyze",
            vec![
                ("text".to_string(), V::String("sample text".to_string())),
                ("max_tokens".to_string(), V::Int(100)),
                ("include_metadata".to_string(), V::Bool(true)),
            ],
        );
        assert_eq!(
            a.to_string(),
            "analyze(text=\"sample text\", max_tokens=100, include_metadata=True)"
        );
        assert_eq!(Action::new("list_all", vec![]).to_string(), "list_all()");
    }

    #[test]
    fn string_values_render_without_escaping() {
        let a = Action::new(
            "f",
            vec![
                ("x".to_string(), V::String("a\"b".to_string())),
                ("y".to_string(), V::String("line1\nline2".to_string())),
            ],
        );
        assert_eq!(a.to_string(), "f(x=\"a\"b\", y=\"line1\nline2\")");
    }

    #[test]
    fn round_trip() {
        let original = "test_action(arg1=\"value\", arg2=42, flag=True)";
        let action = ok(original);
        let rendered = action.to_string();
        assert_eq!(rendered, original);
        assert_eq!(ok(&rendered), action);
    }
}
