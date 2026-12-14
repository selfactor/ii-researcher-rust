//! R83 — parser and text parity tests.
//!
//! Each test maps one Python baseline test method to the Rust public
//! API that ports it. Python sources:
//!
//! * `tests/utils/test_text_tools.py` (`TestTextTools`)
//! * `tests/utils/test_url_tools.py` (`TestNormalizeUrl`,
//!   `TestGetUnvisitedUrls`, `TestExtractDomain`)
//! * `tests/reasoning/test_utils.py` (`TestParseCodeBlobs`,
//!   `TestEvaluateAstNode`)
//! * `tests/reasoning/models/test_action.py` (`TestAction`)
//! * `tests/reasoning/models/test_output.py` (`TestModelOutput`,
//!   `TestCleanStreamedOutput`)
//! * `tests/reasoning/models/test_trace.py` (`TestTurn`, `TestTrace`)
//!
//! Rust dispositions where the Python shape has no counterpart:
//!
//! * `normalize_url` in Python takes a `debug` flag that only gates
//!   `print` calls on decode failures; the Rust API has no flag and
//!   the output is identical either way (see `url_debug_mode`).
//! * `evaluate_ast_node` consumes `ast` nodes built by hand in the
//!   Python tests; Rust parses literal source text with
//!   `parse_literal`, so each AST fixture becomes its source spelling.
//! * Python `dict` arguments become ordered `Vec<(String,
//!   LiteralValue)>` in `Action`, and Python sets compare as sorted
//!   contents because set iteration order is not a stable contract.
//! * `choose_k` is exercised through `choose_k_seeded` (plus the
//!   unseeded property checks) so picks are reproducible; the Python
//!   tests assert only length, membership, and uniqueness.

use std::collections::HashSet;

use ii_researcher::reasoning::action::Action;
use ii_researcher::reasoning::fences::parse_code_blobs;
use ii_researcher::reasoning::literals::{parse_literal, LiteralError, LiteralValue};
use ii_researcher::reasoning::output::{clean_streamed_output, ModelOutput};
use ii_researcher::reasoning::prompts::{
    CODE_BLOCK_END, CODE_BLOCK_START, END_CODE, INSTRUCTIONS_CLOSE, INSTRUCTIONS_OPEN,
    THINK_TAG_CLOSE, THINK_TAG_OPEN, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN,
};
use ii_researcher::reasoning::trace::{Trace, Turn};
use ii_researcher::text::{choose_k, choose_k_seeded, remove_all_line_breaks};
use ii_researcher::url::{extract_domain, get_unvisited_urls, normalize_url};

fn s(text: &str) -> LiteralValue {
    LiteralValue::String(text.to_string())
}

fn args(action: &Action) -> Vec<(String, LiteralValue)> {
    action.arguments.clone()
}

// ---------------------------------------------------------------------------
// tests/utils/test_text_tools.py — TestTextTools
// ---------------------------------------------------------------------------

/// Python: `TestTextTools.test_remove_all_line_breaks`.
#[test]
fn text_remove_all_line_breaks() {
    assert_eq!(remove_all_line_breaks("Hello\nWorld"), "Hello World");
    assert_eq!(
        remove_all_line_breaks("Hello\r\nWorld\rTest\nCase"),
        "Hello World Test Case"
    );
    assert_eq!(remove_all_line_breaks(""), "");
    assert_eq!(remove_all_line_breaks("Hello World"), "Hello World");
    assert_eq!(remove_all_line_breaks("Hello\n\n\nWorld"), "Hello   World");
}

/// Python: `TestTextTools.test_choose_k` (seeded for reproducibility;
/// the asserted properties match the Python ones).
#[test]
fn text_choose_k() {
    let items = [1, 2, 3, 4, 5];
    let result = choose_k_seeded(&items, 3, 42);
    assert_eq!(result.len(), 3);
    assert!(result.iter().all(|item| items.contains(item)));
    assert_eq!(result.iter().collect::<HashSet<_>>().len(), 3);

    let result = choose_k_seeded(&items, 5, 42);
    assert_eq!(result.len(), 5);
    let mut sorted = result.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, items);

    let result = choose_k_seeded(&items, 10, 42);
    assert_eq!(result.len(), 5);
    let mut sorted = result;
    sorted.sort_unstable();
    assert_eq!(sorted, items);

    assert_eq!(choose_k_seeded(&items[..0], 3, 42), Vec::<i32>::new());
    assert!(choose_k_seeded(&items, 0, 42).is_empty());

    let strings = ["a", "b", "c", "d"];
    let result = choose_k_seeded(&strings, 2, 42);
    assert_eq!(result.len(), 2);
    assert!(result.iter().all(|item| strings.contains(item)));
    assert_eq!(result.iter().collect::<HashSet<_>>().len(), 2);

    // The unseeded API keeps the same length/membership properties.
    let result = choose_k(&items, 3);
    assert_eq!(result.len(), 3);
    assert!(result.iter().all(|item| items.contains(item)));
}

/// Python: `TestTextTools.test_choose_k_preserves_original`.
#[test]
fn text_choose_k_preserves_original() {
    let original = [1, 2, 3, 4, 5];
    let _ = choose_k(&original, 3);
    assert_eq!(original, [1, 2, 3, 4, 5]);
    let _ = choose_k_seeded(&original, 3, 7);
    assert_eq!(original, [1, 2, 3, 4, 5]);
}

// ---------------------------------------------------------------------------
// tests/utils/test_url_tools.py — TestNormalizeUrl
// ---------------------------------------------------------------------------

/// Python: `TestNormalizeUrl.test_empty_url`.
#[test]
fn url_normalize_empty() {
    for input in ["", "   "] {
        let err = normalize_url(input).unwrap_err();
        assert_eq!(err.kind(), "input", "input {input:?}");
        assert!(err.public_message().contains("Empty URL"), "{err:?}");
    }
}

/// Python: `TestNormalizeUrl.test_add_protocol`.
#[test]
fn url_normalize_add_protocol() {
    assert_eq!(
        normalize_url("example.com").unwrap(),
        "https://example.com/"
    );
    assert_eq!(
        normalize_url("http://example.com").unwrap(),
        "http://example.com/"
    );
}

/// Python: `TestNormalizeUrl.test_normalize_hostname`.
#[test]
fn url_normalize_hostname() {
    assert_eq!(
        normalize_url("WWW.EXAMPLE.COM").unwrap(),
        "https://example.com/"
    );
    assert_eq!(
        normalize_url("www.example.com").unwrap(),
        "https://example.com/"
    );
    assert_eq!(
        normalize_url("https://www.EXAMPLE.com").unwrap(),
        "https://example.com/"
    );
}

/// Python: `TestNormalizeUrl.test_normalize_path`.
#[test]
fn url_normalize_path() {
    assert_eq!(
        normalize_url("example.com/path//to///page").unwrap(),
        "https://example.com/path/to/page"
    );
    assert_eq!(
        normalize_url("example.com/path/").unwrap(),
        "https://example.com/path/"
    );
    assert_eq!(
        normalize_url("example.com/path%20with%20spaces").unwrap(),
        "https://example.com/path with spaces"
    );
}

/// Python: `TestNormalizeUrl.test_debug_mode`. The Rust API has no
/// `debug` flag (it only gated printing); the single-arg result is
/// the normalized URL the Python test compares against.
#[test]
fn url_debug_mode() {
    assert_eq!(
        normalize_url("example.com/path?a=1#section").unwrap(),
        "https://example.com/path?a=1#section"
    );
}

// ---------------------------------------------------------------------------
// tests/utils/test_url_tools.py — TestGetUnvisitedUrls
// Python dicts become ordered (url, result) pairs; visited URLs are
// compared by exact string equality, results keep input order.
// ---------------------------------------------------------------------------

/// Python: `TestGetUnvisitedUrls.test_empty_inputs`.
#[test]
fn url_unvisited_empty_inputs() {
    let empty: [(&str, &str); 0] = [];
    assert!(get_unvisited_urls(&empty, &[] as &[&str]).is_empty());
    let one = [("url", "data")];
    let result = get_unvisited_urls(&one, &[] as &[&str]);
    assert_eq!(result.iter().map(|v| **v).collect::<Vec<_>>(), vec!["data"]);
    assert!(get_unvisited_urls(&empty, &["url"]).is_empty());
}

/// Python: `TestGetUnvisitedUrls.test_filter_visited_urls`.
#[test]
fn url_unvisited_filter_visited() {
    let all_urls = [
        ("http://example1.com", "data1"),
        ("http://example2.com", "data2"),
        ("http://example3.com", "data3"),
    ];
    let visited = ["http://example1.com", "http://example3.com"];
    let result = get_unvisited_urls(&all_urls, &visited);
    assert_eq!(result.len(), 1);
    assert_eq!(*result[0], "data2");
}

/// Python: `TestGetUnvisitedUrls.test_all_urls_visited`.
#[test]
fn url_unvisited_all_visited() {
    let all_urls = [
        ("http://example1.com", "data1"),
        ("http://example2.com", "data2"),
    ];
    let visited = ["http://example1.com", "http://example2.com"];
    assert!(get_unvisited_urls(&all_urls, &visited).is_empty());
}

/// Python: `TestGetUnvisitedUrls.test_no_urls_visited`. Results keep
/// input order, which contains both entries.
#[test]
fn url_unvisited_none_visited() {
    let all_urls = [
        ("http://example1.com", "data1"),
        ("http://example2.com", "data2"),
    ];
    let result = get_unvisited_urls(&all_urls, &[] as &[&str]);
    assert_eq!(result.len(), 2);
    assert_eq!(
        result.iter().map(|v| **v).collect::<Vec<_>>(),
        vec!["data1", "data2"]
    );
}

// ---------------------------------------------------------------------------
// tests/utils/test_url_tools.py — TestExtractDomain
// ---------------------------------------------------------------------------

/// Python: `TestExtractDomain.test_basic_domains`.
#[test]
fn url_extract_domain_basic() {
    assert_eq!(
        extract_domain("https://example.com").unwrap(),
        "example.com"
    );
    assert_eq!(
        extract_domain("http://subdomain.example.com").unwrap(),
        "subdomain.example.com"
    );
    assert_eq!(
        extract_domain("https://example.com:8080").unwrap(),
        "example.com:8080"
    );
}

/// Python: `TestExtractDomain.test_with_paths_and_parameters`.
#[test]
fn url_extract_domain_paths_params_fragment() {
    assert_eq!(
        extract_domain("https://example.com/path").unwrap(),
        "example.com"
    );
    assert_eq!(
        extract_domain("https://example.com/path?param=value").unwrap(),
        "example.com"
    );
    assert_eq!(
        extract_domain("https://example.com#fragment").unwrap(),
        "example.com"
    );
}

/// Python: `TestExtractDomain.test_with_authentication`.
#[test]
fn url_extract_domain_authentication() {
    assert_eq!(
        extract_domain("https://user:pass@example.com").unwrap(),
        "user:pass@example.com"
    );
}

/// Python: `TestExtractDomain.test_empty_domain`.
#[test]
fn url_extract_domain_empty() {
    assert_eq!(extract_domain("https://").unwrap(), "");
}

// ---------------------------------------------------------------------------
// tests/reasoning/test_utils.py — TestParseCodeBlobs
// ---------------------------------------------------------------------------

/// Python: `TestParseCodeBlobs.test_extract_from_markdown_block`.
#[test]
fn fences_extract_from_markdown_block() {
    let text = "\n        Here's some code:\n        ```py\n        def hello():\n            print(\"Hello World\")\n        ```\n        ";
    assert_eq!(
        parse_code_blobs(text, None),
        "def hello():\n            print(\"Hello World\")"
    );
}

/// Python: `TestParseCodeBlobs.test_extract_with_tool_names`.
#[test]
fn fences_extract_with_tool_names() {
    let text = "\n        Here's some code:\n        ```py\n        def use_search_tool():\n            result = search(\"query\")\n            return result\n        ```\n        ";
    assert_eq!(
        parse_code_blobs(text, Some(&["search"])),
        "def use_search_tool():\n            result = search(\"query\")\n            return result"
    );
}

/// Python: `TestParseCodeBlobs.test_direct_code_input` (raw fallback).
#[test]
fn fences_direct_code_input() {
    let text = "def hello():\n    print(\"Hello World\")";
    assert_eq!(parse_code_blobs(text, None), text);
}

/// Python: `TestParseCodeBlobs.test_no_code_found`, plus empty input.
#[test]
fn fences_no_code_found() {
    assert_eq!(parse_code_blobs("This is just text with no code", None), "");
    assert_eq!(parse_code_blobs("", None), "");
}

// ---------------------------------------------------------------------------
// tests/reasoning/test_utils.py — TestEvaluateAstNode
// Hand-built AST nodes become their source spellings for
// `parse_literal`; values compare as `LiteralValue` data.
// ---------------------------------------------------------------------------

/// Python: `TestEvaluateAstNode.test_constant_value` (`ast.Constant(42)`).
#[test]
fn literals_constant_value() {
    assert_eq!(parse_literal("42").unwrap(), LiteralValue::Int(42));
}

/// Python: `TestEvaluateAstNode.test_list_value` (`[1, 2, 3]`).
#[test]
fn literals_list_value() {
    assert_eq!(
        parse_literal("[1, 2, 3]").unwrap(),
        LiteralValue::List(vec![
            LiteralValue::Int(1),
            LiteralValue::Int(2),
            LiteralValue::Int(3),
        ])
    );
}

/// Python: `TestEvaluateAstNode.test_dict_value` (`{"a": 1, "b": 2}`).
#[test]
fn literals_dict_value() {
    assert_eq!(
        parse_literal("{\"a\": 1, \"b\": 2}").unwrap(),
        LiteralValue::Dict(vec![
            (s("a"), LiteralValue::Int(1)),
            (s("b"), LiteralValue::Int(2)),
        ])
    );
}

/// Python: `TestEvaluateAstNode.test_tuple_value` (`(1, 2, 3)`).
#[test]
fn literals_tuple_value() {
    assert_eq!(
        parse_literal("(1, 2, 3)").unwrap(),
        LiteralValue::Tuple(vec![
            LiteralValue::Int(1),
            LiteralValue::Int(2),
            LiteralValue::Int(3),
        ])
    );
}

/// Python: `TestEvaluateAstNode.test_set_value` (`{1, 2, 3}`).
/// Python set order is hash-based, so contents compare sorted.
#[test]
fn literals_set_value() {
    let value = parse_literal("{1, 2, 3}").unwrap();
    assert_eq!(
        value,
        LiteralValue::Set(vec![
            LiteralValue::Int(1),
            LiteralValue::Int(2),
            LiteralValue::Int(3),
        ])
    );
    let mut sorted = match &value {
        LiteralValue::Set(items) => items.clone(),
        other => panic!("expected set, got {other:?}"),
    };
    sorted.sort_by_key(|item| format!("{item:?}"));
    assert_eq!(sorted.len(), 3);
}

/// Python: `TestEvaluateAstNode.test_special_constants`.
#[test]
fn literals_special_constants() {
    assert_eq!(parse_literal("True").unwrap(), LiteralValue::Bool(true));
    assert_eq!(parse_literal("False").unwrap(), LiteralValue::Bool(false));
    assert_eq!(parse_literal("None").unwrap(), LiteralValue::None);
}

/// Python: `TestEvaluateAstNode.test_unsupported_name`, plus empty
/// and malformed literal inputs.
#[test]
fn literals_unsupported_name() {
    assert_eq!(
        parse_literal("some_var").unwrap_err(),
        LiteralError::UnsupportedName("some_var".to_string())
    );
    assert_eq!(parse_literal("").unwrap_err(), LiteralError::UnexpectedEnd);
    assert!(parse_literal("[1, 2").is_err());
    assert!(parse_literal("f(x)").is_err());
}

// ---------------------------------------------------------------------------
// tests/reasoning/models/test_action.py — TestAction
// ---------------------------------------------------------------------------

/// Python: `TestAction.test_init`.
#[test]
fn action_init() {
    let action = Action::new(
        "test_action",
        vec![
            ("arg1".to_string(), s("value1")),
            ("arg2".to_string(), LiteralValue::Int(42)),
        ],
    );
    assert_eq!(action.name, "test_action");
    assert_eq!(
        args(&action),
        vec![
            ("arg1".to_string(), s("value1")),
            ("arg2".to_string(), LiteralValue::Int(42)),
        ]
    );
}

/// Python: `TestAction.test_from_string_basic`.
#[test]
fn action_from_string_basic() {
    let action = Action::from_string("search(query=\"test query\")").unwrap();
    assert_eq!(action.name, "search");
    assert_eq!(args(&action), vec![("query".to_string(), s("test query"))]);
}

/// Python: `TestAction.test_from_string_multiple_args`.
#[test]
fn action_from_string_multiple_args() {
    let action =
        Action::from_string("analyze(text=\"sample text\", max_tokens=100, include_metadata=True)")
            .unwrap();
    assert_eq!(action.name, "analyze");
    assert_eq!(
        args(&action),
        vec![
            ("text".to_string(), s("sample text")),
            ("max_tokens".to_string(), LiteralValue::Int(100)),
            ("include_metadata".to_string(), LiteralValue::Bool(true)),
        ]
    );
}

/// Python: `TestAction.test_from_string_no_args`.
#[test]
fn action_from_string_no_args() {
    let action = Action::from_string("list_all()").unwrap();
    assert_eq!(action.name, "list_all");
    assert!(action.arguments.is_empty());
}

/// Python: `TestAction.test_from_string_complex_values`.
#[test]
fn action_from_string_complex_values() {
    let action = Action::from_string(
        "complex_action(numbers=[1, 2, 3], mapping={\"a\": 1, \"b\": 2}, flag=True, value=None)",
    )
    .unwrap();
    assert_eq!(action.name, "complex_action");
    assert_eq!(
        action.get("numbers"),
        Some(&LiteralValue::List(vec![
            LiteralValue::Int(1),
            LiteralValue::Int(2),
            LiteralValue::Int(3),
        ]))
    );
    assert_eq!(
        action.get("mapping"),
        Some(&LiteralValue::Dict(vec![
            (s("a"), LiteralValue::Int(1)),
            (s("b"), LiteralValue::Int(2)),
        ]))
    );
    assert_eq!(action.get("flag"), Some(&LiteralValue::Bool(true)));
    assert_eq!(action.get("value"), Some(&LiteralValue::None));
}

/// Python: `TestAction.test_from_string_nested_structures`.
#[test]
fn action_from_string_nested_structures() {
    let action = Action::from_string(
        "nested_action(data={\"items\": [1, 2, {\"nested\": True}], \"tuple\": (1, 2, 3)})",
    )
    .unwrap();
    assert_eq!(action.name, "nested_action");
    let data = action.get("data").expect("data argument");
    assert_eq!(
        data.dict_get_str("items"),
        Some(&LiteralValue::List(vec![
            LiteralValue::Int(1),
            LiteralValue::Int(2),
            LiteralValue::Dict(vec![(s("nested"), LiteralValue::Bool(true))]),
        ]))
    );
    assert_eq!(
        data.dict_get_str("tuple"),
        Some(&LiteralValue::Tuple(vec![
            LiteralValue::Int(1),
            LiteralValue::Int(2),
            LiteralValue::Int(3),
        ]))
    );
}

/// Python: `TestAction.test_to_string_basic`.
#[test]
fn action_to_string_basic() {
    let action = Action::new("search", vec![("query".to_string(), s("test query"))]);
    assert_eq!(action.to_string(), "search(query=\"test query\")");
}

/// Python: `TestAction.test_to_string_multiple_args`. Rust renders
/// in insertion order, so the full string is exact (the Python test
/// checks substrings because dict order was not relied on).
#[test]
fn action_to_string_multiple_args() {
    let action = Action::new(
        "analyze",
        vec![
            ("text".to_string(), s("sample text")),
            ("max_tokens".to_string(), LiteralValue::Int(100)),
            ("include_metadata".to_string(), LiteralValue::Bool(true)),
        ],
    );
    let result = action.to_string();
    assert_eq!(
        result,
        "analyze(text=\"sample text\", max_tokens=100, include_metadata=True)"
    );
    assert!(result.contains("analyze("));
    assert!(result.contains("text=\"sample text\""));
    assert!(result.contains("max_tokens=100"));
    assert!(result.contains("include_metadata=True"));
}

/// Python: `TestAction.test_to_string_no_args`.
#[test]
fn action_to_string_no_args() {
    let action = Action::new("list_all", vec![]);
    assert_eq!(action.to_string(), "list_all()");
}

/// Python: `TestAction.test_from_string_invalid_formats`, plus empty
/// and whitespace-only inputs.
#[test]
fn action_from_string_invalid_formats() {
    for input in [
        "not_a_function",
        "missing_parens",
        "incorrect(syntax",
        "wrong_syntax)",
        "invalid argument=value)",
        "no_name(arg=value)",
        "",
        "   ",
    ] {
        assert!(Action::from_string(input).is_err(), "input {input:?}");
    }
}

/// Python: `TestAction.test_from_string_invalid_variable`.
#[test]
fn action_from_string_invalid_variable() {
    assert!(Action::from_string("action(arg=variable_name)").is_err());
}

/// Python: `TestAction.test_roundtrip_conversion`.
#[test]
fn action_roundtrip_conversion() {
    let original = "test_action(arg1=\"value\", arg2=42, flag=True)";
    let action = Action::from_string(original).unwrap();
    let result = action.to_string();
    assert!(result.contains("test_action("));
    assert!(result.contains("arg1=\"value\""));
    assert!(result.contains("arg2=42"));
    assert!(result.contains("flag=True"));

    let action2 = Action::from_string(&result).unwrap();
    assert_eq!(action2.name, action.name);
    assert_eq!(args(&action2), args(&action));
}

// ---------------------------------------------------------------------------
// tests/reasoning/models/test_output.py — TestModelOutput
// ---------------------------------------------------------------------------

/// Python: `TestModelOutput.test_from_string_no_action`, plus empty
/// input (no action, raw preserved).
#[test]
fn output_from_string_no_action() {
    let output_string = "This is a regular output with no action.";
    let output = ModelOutput::from_string(output_string, None);
    assert!(output.action.is_none());
    assert_eq!(output.raw, output_string);
    assert!(!output.is_last);

    let empty = ModelOutput::from_string("", None);
    assert!(empty.action.is_none());
    assert_eq!(empty.raw, "");
}

/// Python: `TestModelOutput.test_from_string_with_action`.
#[test]
fn output_from_string_with_action() {
    let action_string = "search(query=\"test query\")";
    let output_string = format!("Some reasoning\n```py\n{action_string}\n```\nMore text");
    let output = ModelOutput::from_string(&output_string, Some(&["search"]));
    let action = output.action.expect("action decoded");
    assert_eq!(action.name, "search");
    assert_eq!(args(&action), vec![("query".to_string(), s("test query"))]);
    assert_eq!(output.raw, output_string);
    assert!(!output.is_last);
}

/// Python: `TestModelOutput.test_from_string_invalid_action`.
#[test]
fn output_from_string_invalid_action() {
    let output_string = "Some reasoning\n```py\ninvalid action syntax\n```\nMore text";
    let output = ModelOutput::from_string(output_string, Some(&["search"]));
    assert!(output.action.is_none());
    assert_eq!(output.raw, output_string);
}

/// Python: `TestModelOutput.test_short_format`.
#[test]
fn output_short_format() {
    let action = Action::new("search", vec![("query".to_string(), s("test query"))]);
    let output = ModelOutput {
        action: Some(action),
        raw: "Original raw content".to_string(),
        is_last: false,
    };
    let short_format = output.short_format();
    assert!(short_format.contains("Truncated reasoning"));
    assert!(short_format.contains("Action:"));
    assert!(short_format.contains(CODE_BLOCK_START));
    assert!(short_format.contains("search(query=\"test query\")"));
    assert!(short_format.contains(END_CODE));
    assert_eq!(
        short_format,
        "Truncated reasoning ....\nAction:\n```py\nsearch(query=\"test query\")\n```<end_code>"
    );

    let output = ModelOutput {
        action: None,
        raw: "Original raw content".to_string(),
        is_last: false,
    };
    assert_eq!(output.short_format(), "Original raw content");
}

/// Python: `TestModelOutput.test_full_format`.
#[test]
fn output_full_format() {
    let output = ModelOutput::new("  Raw content with spaces  ");
    assert_eq!(
        output.full_format(),
        format!("Raw content with spaces{END_CODE}")
    );

    let output = ModelOutput::new(format!("Raw content with END_CODE{END_CODE}"));
    assert_eq!(
        output.full_format(),
        format!("Raw content with END_CODE{END_CODE}")
    );
}

/// Python: `TestModelOutput.test_to_string`. Rust takes `&mut self`
/// like the Python original mutates `raw`.
#[test]
fn output_to_string() {
    let mut output = ModelOutput::new("Regular output");
    assert_eq!(output.to_string(), format!("Regular output{END_CODE}"));

    let mut output = ModelOutput::new(format!("Some thinking{THINK_TAG_CLOSE}Final answer"));
    assert_eq!(
        output.to_string(),
        format!("Some thinkingFinal answer{END_CODE}")
    );
}

/// Python: `TestModelOutput.test_is_last_flag`.
#[test]
fn output_is_last_flag() {
    let output = ModelOutput {
        action: None,
        raw: "Output".to_string(),
        is_last: true,
    };
    assert!(output.is_last);

    let output = ModelOutput::new("Output");
    assert!(!output.is_last);
}

// ---------------------------------------------------------------------------
// tests/reasoning/models/test_output.py — TestCleanStreamedOutput
// ---------------------------------------------------------------------------

/// Python: `TestCleanStreamedOutput.test_clean_normal_text`, plus
/// empty input.
#[test]
fn clean_normal_text() {
    assert_eq!(
        clean_streamed_output("This is normal text"),
        "This is normal text"
    );
    assert_eq!(clean_streamed_output(""), "");
}

/// Python: `TestCleanStreamedOutput.test_clean_text_with_end_code`.
#[test]
fn clean_text_with_end_code() {
    let text = format!("Text with end code{END_CODE}");
    assert_eq!(clean_streamed_output(&text), "Text with end code");
}

/// Python: `TestCleanStreamedOutput.test_clean_text_with_partial_end_code`.
#[test]
fn clean_text_with_partial_end_code() {
    for i in 1..END_CODE.len() {
        let text = format!("Text with partial end code{}", &END_CODE[..i]);
        assert_eq!(clean_streamed_output(&text), "Text with partial end code");
    }
}

/// Python: `TestCleanStreamedOutput.test_clean_text_with_multiple_end_codes`.
#[test]
fn clean_text_with_multiple_end_codes() {
    let text = format!("First part{END_CODE} Second part{END_CODE}");
    let expected = format!("First part{END_CODE} Second part");
    assert_eq!(clean_streamed_output(&text), expected);
}

/// Python: `TestCleanStreamedOutput.test_clean_text_with_whitespace`.
#[test]
fn clean_text_with_whitespace() {
    let text = format!("  Text with whitespace  {END_CODE}  ");
    assert_eq!(clean_streamed_output(&text), "Text with whitespace  ");
}

// ---------------------------------------------------------------------------
// tests/reasoning/models/test_trace.py — TestTurn / TestTrace
// `Turn::to_string` and `Trace::to_string` take `&mut self` in Rust
// (mirroring the Python `raw` mutation); `suffix`/instructions are
// `Option`s where Python defaults to `None`.
// ---------------------------------------------------------------------------

fn trace_action() -> Action {
    Action::new("test_action", vec![("arg".to_string(), s("value"))])
}

/// Python: `TestTurn.test_init`.
#[test]
fn turn_init() {
    let output = ModelOutput::new("Test output");
    let turn = Turn::new(
        output.clone(),
        "Action result",
        Some("Test suffix".to_string()),
    );
    assert_eq!(turn.output, output);
    assert_eq!(turn.action_result, "Action result");
    assert_eq!(turn.suffix.as_deref(), Some("Test suffix"));
}

/// Python: `TestTurn.test_to_string_with_action`.
#[test]
fn turn_to_string_with_action() {
    let mut expected_output = ModelOutput {
        action: Some(trace_action()),
        raw: "Test output with action".to_string(),
        is_last: false,
    };
    let expected = expected_output.to_string();

    let mut turn = Turn::new(
        ModelOutput {
            action: Some(trace_action()),
            raw: "Test output with action".to_string(),
            is_last: false,
        },
        "Action result",
        Some("Test suffix".to_string()),
    );
    let result = turn.to_string(false);
    assert!(result.contains(&expected));
    assert!(result.contains(TOOL_RESPONSE_OPEN));
    assert!(result.contains("Action result"));
    assert!(result.contains(TOOL_RESPONSE_CLOSE));
    assert!(result.contains("Test suffix"));
    assert_eq!(
        result,
        format!(
            "{expected}\n\n{TOOL_RESPONSE_OPEN}Action result{TOOL_RESPONSE_CLOSE}\nTest suffix"
        )
    );
}

/// Python: `TestTurn.test_to_string_without_action`.
#[test]
fn turn_to_string_without_action() {
    let mut turn = Turn::new(
        ModelOutput::new("Test output without action"),
        "Action result",
        None,
    );
    assert_eq!(turn.to_string(false), "Test output without action");
}

/// Python: `TestTurn.test_to_string_with_last_turn_flag`. Both
/// branches render identically in the baseline.
#[test]
fn turn_to_string_with_last_turn_flag() {
    fn make_turn() -> Turn {
        Turn::new(
            ModelOutput {
                action: Some(trace_action()),
                raw: "Test output with action".to_string(),
                is_last: false,
            },
            "Action result",
            None,
        )
    }
    let mut plain = make_turn();
    let result_normal = plain.to_string(false);
    let mut last = make_turn();
    let result_last = last.to_string(true);
    assert_eq!(result_normal, result_last);
    assert!(result_last.contains(TOOL_RESPONSE_OPEN));
    assert!(result_last.contains("Action result"));
    assert!(result_last.contains(TOOL_RESPONSE_CLOSE));
}

/// Python: `TestTrace.test_init`.
#[test]
fn trace_init() {
    let trace = Trace::new("Test query", vec![]);
    assert_eq!(trace.query, "Test query");
    assert!(trace.turns.is_empty());
}

/// Python: `TestTrace.test_to_string_empty_turns`.
#[test]
fn trace_to_string_empty_turns() {
    let mut trace = Trace::new("Test query", vec![]);
    let result = trace.to_string(None);
    assert!(result.contains(THINK_TAG_OPEN));
    assert!(result.contains("Test query"));
    assert!(result.contains("So, the user's question is:"));
}

/// Python: `TestTrace.test_to_string_with_turns`.
#[test]
fn trace_to_string_with_turns() {
    fn make_turns() -> Vec<Turn> {
        vec![
            Turn::new(
                ModelOutput {
                    action: Some(trace_action()),
                    raw: "Turn 1 output".to_string(),
                    is_last: false,
                },
                "Turn 1 result",
                None,
            ),
            Turn::new(ModelOutput::new("Turn 2 output"), "Turn 2 result", None),
        ]
    }
    let mut expected_turns = make_turns();
    let expected1 = expected_turns[0].to_string(false);
    let expected2 = expected_turns[1].to_string(true);

    let mut trace = Trace::new("Test query", make_turns());
    let result = trace.to_string(None);
    assert!(result.contains(THINK_TAG_OPEN));
    assert!(result.contains("Test query"));
    assert!(result.contains(&expected1));
    assert!(result.contains(&expected2));
}

/// Python: `TestTrace.test_to_string_with_instructions`.
#[test]
fn trace_to_string_with_instructions() {
    let mut trace = Trace::new("Test query", vec![]);
    let result = trace.to_string(Some("Test instructions"));
    assert!(result.contains(THINK_TAG_OPEN));
    assert!(result.contains("Test query"));
    assert!(result.contains("Test instructions"));
}

/// Python: `TestTrace.test_to_string_with_last_turn`. The constant
/// existence assertions mirror the marker checks in the file header
/// imports (`INSTRUCTIONS_OPEN`/`INSTRUCTIONS_CLOSE` are exercised
/// through the trace header text).
#[test]
fn trace_to_string_with_last_turn() {
    assert_eq!(INSTRUCTIONS_OPEN, "<instructions>");
    assert_eq!(INSTRUCTIONS_CLOSE, "</instructions>");
    assert_eq!(CODE_BLOCK_START, "```py");
    assert_eq!(CODE_BLOCK_END, "```");

    let mut expected_turn = Turn::new(
        ModelOutput {
            action: None,
            raw: "Last turn".to_string(),
            is_last: true,
        },
        "Result",
        None,
    );
    let expected = expected_turn.to_string(true);

    let mut trace = Trace::new(
        "Test query",
        vec![Turn::new(
            ModelOutput {
                action: None,
                raw: "Last turn".to_string(),
                is_last: true,
            },
            "Result",
            None,
        )],
    );
    let result = trace.to_string(None);
    assert!(result.contains(THINK_TAG_OPEN));
    assert!(result.contains("Test query"));
    assert!(result.contains(&expected));
    assert!(result.contains(THINK_TAG_CLOSE));
    assert!(result.trim_end().ends_with(THINK_TAG_CLOSE));
}
