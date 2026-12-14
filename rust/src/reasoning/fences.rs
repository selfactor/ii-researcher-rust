//! R12: extract tool-call candidates from model output.
//!
//! Mirrors `ii_researcher/reasoning/utils.py::parse_code_blobs`,
//! including its regex semantics:
//!
//! * The opening fence is three backticks, optional whitespace, then
//!   `py` (tried before `python`, exactly as the Python alternation
//!   `(?:py|python)` behaves, so a ```` ```python ```` fence yields
//!   content starting with `thon`).
//! * With tool names, a fence only matches when its content contains a
//!   tool name; matching is lazy, so a match can span across an earlier
//!   closing fence to reach a later block that names the tool.
//! * The last matching block wins and is stripped.
//! * With no match, the raw text is returned when it stands alone as
//!   valid Python (the `ast.parse` fallback); otherwise empty.
//!
//! The fallback validity check is a token-level approximation of
//! `ast.parse` (balanced brackets and strings, no leading indent, no
//! adjacent bare operands) that is exact for the code and prose shapes
//! model output takes, rather than a full Python grammar.

/// Extract the last matching `py`/`python` code block from `text`.
///
/// `tool_names` mirrors the Python argument: `None` or an empty slice
/// disables filtering; otherwise a block must contain at least one of
/// the names as a substring.
pub fn parse_code_blobs(text: &str, tool_names: Option<&[&str]>) -> String {
    let names: &[&str] = tool_names.unwrap_or(&[]);
    let filtering = !names.is_empty();
    let bytes = text.as_bytes();
    let mut last: Option<String> = None;
    let mut search_from = 0usize;
    while let Some(open) = find_subslice(bytes, b"```", search_from) {
        let Some(content_start) = opening_content_start(text, open) else {
            search_from = open + 1;
            continue;
        };
        let mut close_from = content_start;
        let mut matched_close: Option<usize> = None;
        while let Some(close) = find_subslice(bytes, b"```", close_from) {
            let content = &text[content_start..close];
            if filtering && !names.iter().any(|name| content.contains(name)) {
                close_from = close + 1;
                continue;
            }
            matched_close = Some(close);
            break;
        }
        match matched_close {
            Some(close) => {
                last = Some(text[content_start..close].trim().to_string());
                search_from = close + 3;
            }
            None => {
                search_from = open + 1;
            }
        }
    }
    if let Some(found) = last {
        return found;
    }
    if is_valid_python_module(text) {
        text.to_string()
    } else {
        String::new()
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() || from > haystack.len() - needle.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|offset| offset + from)
}

fn skip_whitespace(text: &str, mut pos: usize) -> usize {
    while pos < text.len() {
        let c = text[pos..].chars().next().expect("pos at a char boundary");
        if c.is_whitespace() {
            pos += c.len_utf8();
        } else {
            break;
        }
    }
    pos
}

/// If a `py`/`python` opening fence starts at `open`, return the byte
/// position where its content begins (after the language tag and any
/// following whitespace).
fn opening_content_start(text: &str, open: usize) -> Option<usize> {
    let after_ticks = skip_whitespace(text, open + 3);
    let lang_len = if text[after_ticks..].starts_with("py") {
        2
    } else if text[after_ticks..].starts_with("python") {
        6
    } else {
        return None;
    };
    Some(skip_whitespace(text, after_ticks + lang_len))
}

const PYTHON_KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield",
];

#[derive(Debug, Clone, PartialEq)]
enum Token {
    /// A name that is not a Python keyword.
    Name,
    /// `True`, `False`, or `None`.
    ConstantName,
    /// Any other Python keyword.
    Keyword,
    /// A numeric literal.
    Number,
    /// A string literal.
    Text,
    /// One punctuation or operator character.
    Punct(char),
    /// A logical-line break at bracket depth zero.
    Newline,
}

impl Token {
    fn is_operand(&self) -> bool {
        matches!(
            self,
            Token::Name | Token::ConstantName | Token::Number | Token::Text
        )
    }
}

/// Approximate `ast.parse(text)` success for the raw-code fallback:
/// balanced brackets and terminated strings, no leading indentation
/// on the first code line, no statement shaped like bare prose
/// (adjacent operands with no operator between them), and no
/// statement that starts or ends with a dangling operator (so
/// `x =` and a body-less `def f():` are rejected).
pub(crate) fn is_valid_python_module(text: &str) -> bool {
    if text.contains('\0') {
        return false;
    }
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if line.starts_with(' ') || line.starts_with('\t') {
            return false;
        }
        break;
    }
    let Some(tokens) = tokenize_python(text) else {
        return false;
    };
    let mut previous: Option<&Token> = None;
    for (index, token) in tokens.iter().enumerate() {
        if token.is_operand()
            && previous.is_some_and(Token::is_operand)
            && !matches!((previous, token), (Some(Token::Text), Token::Text))
        {
            return false;
        }
        if matches!(token, Token::Punct('.')) {
            match tokens.get(index + 1) {
                Some(Token::Name) | Some(Token::Number) => {}
                _ => return false,
            }
        }
        previous = match token {
            Token::Newline | Token::Punct(';') => None,
            _ => Some(token),
        };
    }
    // Statement-shape checks: reject dangling operators at either end.
    let statements: Vec<&[Token]> = tokens
        .split(|t| matches!(t, Token::Newline | Token::Punct(';')))
        .filter(|statement| !statement.is_empty())
        .collect();
    let last_index = statements.len().saturating_sub(1);
    for (index, statement) in statements.iter().enumerate() {
        if matches!(
            statement.first(),
            Some(Token::Punct(
                '*' | '/' | '%' | '=' | '<' | '>' | '&' | '|' | '^' | ',' | '.' | ':' | '!'
            ))
        ) {
            return false;
        }
        match statement.last() {
            Some(Token::Punct(
                '=' | '+' | '-' | '*' | '/' | '%' | '<' | '>' | '&' | '|' | '^' | '~' | ',' | '.'
                | '@' | '!',
            )) => return false,
            Some(Token::Punct(':')) if index == last_index => return false,
            _ => {}
        }
    }
    true
}

fn tokenize_python(text: &str) -> Option<Vec<Token>> {
    let chars: Vec<char> = text.chars().collect();
    let mut tokens = Vec::new();
    let mut stack: Vec<char> = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        match c {
            ' ' | '\t' | '\r' | '\x0b' | '\x0c' => {
                i += 1;
            }
            '\n' => {
                if stack.is_empty() {
                    tokens.push(Token::Newline);
                }
                i += 1;
            }
            '#' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '\\' => {
                if i + 1 < chars.len() && chars[i + 1] == '\n' {
                    i += 2;
                } else {
                    return None;
                }
            }
            '(' | '[' | '{' => {
                stack.push(c);
                tokens.push(Token::Punct(c));
                i += 1;
            }
            ')' | ']' | '}' => {
                let want = match c {
                    ')' => '(',
                    ']' => '[',
                    _ => '{',
                };
                if stack.pop() != Some(want) {
                    return None;
                }
                tokens.push(Token::Punct(c));
                i += 1;
            }
            '"' | '\'' => {
                i = scan_string(&chars, i)?;
                tokens.push(Token::Text);
            }
            c if c.is_ascii_digit()
                || (c == '.' && matches!(chars.get(i + 1), Some(d) if d.is_ascii_digit())) =>
            {
                while i < chars.len()
                    && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.')
                {
                    i += 1;
                }
                tokens.push(Token::Number);
            }
            c if c == '_' || c.is_alphabetic() => {
                if is_string_prefix_at(&chars, i) {
                    i = scan_string(&chars, i)?;
                    tokens.push(Token::Text);
                    continue;
                }
                let start = i;
                while i < chars.len() && (chars[i] == '_' || chars[i].is_alphanumeric()) {
                    i += 1;
                }
                let name: String = chars[start..i].iter().collect();
                tokens.push(match name.as_str() {
                    "True" | "False" | "None" => Token::ConstantName,
                    other if PYTHON_KEYWORDS.contains(&other) => Token::Keyword,
                    _ => Token::Name,
                });
            }
            _ if is_operator_char(c) => {
                tokens.push(Token::Punct(c));
                i += 1;
            }
            _ => return None,
        }
    }
    if stack.is_empty() {
        Some(tokens)
    } else {
        None
    }
}

fn is_operator_char(c: char) -> bool {
    matches!(
        c,
        '+' | '-'
            | '*'
            | '/'
            | '%'
            | '<'
            | '>'
            | '='
            | '&'
            | '|'
            | '^'
            | '~'
            | '@'
            | ','
            | ':'
            | ';'
            | '!'
    )
}

fn is_string_prefix_at(chars: &[char], start: usize) -> bool {
    let mut i = start;
    if !matches!(chars.get(i), Some(c) if "rRbBuUfF".contains(*c)) {
        return false;
    }
    while matches!(chars.get(i), Some(c) if "rRbBuUfF".contains(*c)) {
        i += 1;
    }
    matches!(chars.get(i), Some('"') | Some('\''))
}

/// Scan a string literal starting at or after `start` (which may point
/// at a prefix letter) and return the index just past it.
fn scan_string(chars: &[char], mut i: usize) -> Option<usize> {
    while matches!(chars.get(i), Some(c) if "rRbBuUfF".contains(*c)) {
        i += 1;
    }
    let quote = *chars.get(i)?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let triple = chars.get(i + 1) == Some(&quote) && chars.get(i + 2) == Some(&quote);
    i += if triple { 3 } else { 1 };
    loop {
        let c = *chars.get(i)?;
        if c == '\\' {
            i += 2;
            continue;
        }
        if c == '\n' && !triple {
            return None;
        }
        if c == quote {
            if triple {
                if chars.get(i + 1) == Some(&quote) && chars.get(i + 2) == Some(&quote) {
                    return Some(i + 3);
                }
                i += 1;
                continue;
            }
            return Some(i + 1);
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_from_markdown_block() {
        let text = "Here's some code:\n```py\ndef hello():\n    print(\"Hello World\")\n```\n";
        assert_eq!(
            parse_code_blobs(text, None),
            "def hello():\n    print(\"Hello World\")"
        );
    }

    #[test]
    fn extracts_with_tool_names() {
        let text =
            "```py\ndef use_search_tool():\n    result = search(\"query\")\n    return result\n```";
        assert_eq!(
            parse_code_blobs(text, Some(&["search"])),
            "def use_search_tool():\n    result = search(\"query\")\n    return result"
        );
    }

    #[test]
    fn last_matching_block_wins() {
        let text = "```py\na=1\n```\nmid\n```py\nb=2\n```";
        assert_eq!(parse_code_blobs(text, None), "b=2");
    }

    #[test]
    fn tool_filter_matching_is_lazy_and_spans_blocks() {
        // Python regex behavior: the match starting at the first fence
        // expands until the content names the tool.
        let text = "```py\nx=1\n```\n```py\nweb_search(q=1)\n```";
        assert_eq!(
            parse_code_blobs(text, Some(&["web_search"])),
            "x=1\n```\n```py\nweb_search(q=1)"
        );
    }

    #[test]
    fn python_fence_tag_is_consumed_as_py() {
        // The (?:py|python) alternation tries `py` first, so the
        // capture of a ```python fence starts at `thon`.
        assert_eq!(parse_code_blobs("```python\nx=1\n```", None), "thon\nx=1");
        assert_eq!(parse_code_blobs("```pyfoo\nx=1\n```", None), "foo\nx=1");
    }

    #[test]
    fn non_py_fences_and_case_sensitivity() {
        assert_eq!(parse_code_blobs("```js\nx=1\n```", None), "");
        assert_eq!(parse_code_blobs("```PY\nx=1\n```", None), "");
        assert_eq!(parse_code_blobs("```py\nx=1\n", None), "");
        assert_eq!(
            parse_code_blobs("```py\nx=1\n```", Some(&["web_search"])),
            ""
        );
        assert_eq!(parse_code_blobs("```py\nx=1\n```", Some(&[])), "x=1");
    }

    #[test]
    fn raw_code_fallback() {
        assert_eq!(
            parse_code_blobs("def hello():\n    print(\"Hello World\")", None),
            "def hello():\n    print(\"Hello World\")"
        );
        assert_eq!(
            parse_code_blobs("web_search(queries=[\"a\"])", None),
            "web_search(queries=[\"a\"])"
        );
        assert_eq!(parse_code_blobs("x = 1", None), "x = 1");
        assert_eq!(parse_code_blobs("   \n  ", None), "   \n  ");
        assert_eq!(parse_code_blobs("", None), "");
    }

    #[test]
    fn malformed_raw_statements_have_no_candidate() {
        // Differential cases against Python ast.parse, which rejects
        // dangling operators and body-less compound headers.
        for text in [
            "x =", "x = 1\n=", "def f():", "foo bar", "x = (1", "hello!", "= 1",
        ] {
            assert_eq!(parse_code_blobs(text, None), "", "text: {text:?}");
        }
        assert_eq!(parse_code_blobs("x = 1", None), "x = 1");
        assert_eq!(parse_code_blobs("x == 1", None), "x == 1");
        assert_eq!(parse_code_blobs("x = 1;", None), "x = 1;");
        assert_eq!(parse_code_blobs("return 5", None), "return 5");
    }

    #[test]
    fn prose_and_indented_text_have_no_candidate() {
        assert_eq!(parse_code_blobs("This is just text with no code", None), "");
        assert_eq!(parse_code_blobs("hello world this is prose", None), "");
        assert_eq!(parse_code_blobs("    x = 1", None), "");
    }
}
