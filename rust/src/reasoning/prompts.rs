//! Reasoning prompt constants.
//!
//! Port of `ConfigConstants` and the `AgentConfig` prompt templates in
//! `ii_researcher/reasoning/config.py`. Text is preserved byte-for-byte
//! from the Python baseline, including original wording. The system and
//! instruction templates carry `{available_tools}` and `{current_date}`
//! placeholders, substituted by the callers that format them in Python
//! (the agent with `datetime.now()` and the registered tool
//! descriptions).

/// Opening think marker.
pub const THINK_TAG_OPEN: &str = "<think>";
/// Closing think marker.
pub const THINK_TAG_CLOSE: &str = "</think>";
/// Opening tool-response marker.
pub const TOOL_RESPONSE_OPEN: &str = "<tool_response>";
/// Closing tool-response marker.
pub const TOOL_RESPONSE_CLOSE: &str = "</tool_response>";
/// Start of a Python code fence used for tool calls.
pub const CODE_BLOCK_START: &str = "```py";
/// End of a Python code fence used for tool calls.
pub const CODE_BLOCK_END: &str = "```";
/// Marker ending a tool call inside the code fence.
pub const END_CODE: &str = "<end_code>";
/// Opening instructions marker.
pub const INSTRUCTIONS_OPEN: &str = "<instructions>";
/// Closing instructions marker.
pub const INSTRUCTIONS_CLOSE: &str = "</instructions>";

/// Example tool call shown to the model.
pub const TOOL_CALL_EXAMPLE: &str = concat!(
    "```py",
    r##"
web_search(queries=["# the query to search", ...]) or page_visit(urls=["list of urls to visit", ...])
"##,
    "```",
    "<end_code>",
);

/// Stop sequence used for the first stream of a run.
pub const DEFAULT_STOP_SEQUENCE: [&str; 1] = [END_CODE];

/// Template sent back when a query was already searched.
pub const DUPLICATE_QUERY_TEMPLATE: &str =
    "I have already searched for this query: {query}. Please don't search for it again.";

/// Template sent back when a URL was already visited.
pub const DUPLICATE_URL_TEMPLATE: &str =
    "I have already visited this url: {url}. Please don't visit it again.";

/// Suffix appended to search tool results.
pub const SEARCH_SUFFIX: &str = "This results may not enough to provide useful information. I must do more research or use page_visit tool to get detailed information. \n";

/// Suffix appended to page-visit tool results.
pub const PAGE_VISIT_SUFFIX: &str = "I have just got some new information. Maybe it's helpful but let me see if it contains something interesting.\nI should note the interesting key ideas/ exact quote along with citations so that I can use it in the final answer.\nI can not provider the final answer when I don't have enough information or when I am not sure about the answer.\n";

/// System prompt template with `{available_tools}` and
/// `{current_date}` placeholders.
pub const SYSTEM_PROMPT_TEMPLATE: &str = r##"
You are II Researcher, developed by Intelligent Internet.
You first thinks about the reasoning process in the mind and then provides the user with the answer. 
You are specialized in multistep reasoning.
Using your training data and prior lessons learned, answer the user question with absolute certainty.
To help with your reasoning, you can call tools (Python functions) directly in your thinking process
When you need more information, you can call a function like this:

```py
web_search(queries=["# the query to search", ...]) or page_visit(urls=["list of urls to visit", ...])
```<end_code>
YOU MUST FOLLOW THE FUNCTION CALLING FORMAT STRICTLY and end the function call with <end_code>

I will execute this code and provide you with the result in the format:
<tool_response>
result goes here
</tool_response>

You can then continue your reasoning based on this new information.

For example:
```py
web_search(queries=["# the query to search", ...]) or page_visit(urls=["list of urls to visit", ...])
```<end_code>

IMPORTANT: 
    - Do not make any assumptions, if you are not sure about the answer, you can perform an action to get more information.
    - All the function calls MUST happen before the </think> tag. Only use </think> tag when you are sure about the answer.
    - All the information you claim MUST be supported by the search results if it's come from your reasoning process. Perform action to confirm your claims.
    - Research DETAILS and THOROUGHLY about the topic before you provide the final answer.
    - After the </think> tag, You can only provide the final answer.
    - The final answer should be a very detail report with citations in markdown format that contains a table if suitable.

{available_tools}

Current date: {current_date}
Now Begin! If you solve the task correctly, you will receive a reward of $1,000,000.
"##;

/// Instruction block template with `{available_tools}` and
/// `{current_date}` placeholders.
pub const INSTRUCTIONS_TEMPLATE: &str = r##"
I'm remembering that the user asked me to follow these instructions:
<instructions>
* Current date: {current_date}

*   Don't rely only on your reasoning process, when you confused, you can perform an action to get more information.
*   Do not make any assumptions, if you are not sure about the answer, you can perform an action to get more information.
*   Every part of the answer should be supported by the search results.
*   All the information you claim MUST be supported by the search results if it's come from your reasoning process. Perform action to confirm your claims.

*   All the function calls MUST happen before the </think> tag. Only use </think> tag when you are SURE about the answer.
*   Research DETAILS and THOROUGHLY about the topic before you provide the final answer.
*   After the </think> tag, You can only provide the final answer. Only provide the final answer when you are sure about the answer or when you think that you CAN NOT answer. 
*   After several failed attemps, you should think out of the box and come with a new strategy to answer the question.
*   When you are not sure about the answer, You don't make a guess

*   The final answer should be a very detail report with citations in markdown format that contains a table if suitable.

*  When you need more information, you can call a function like this:
```py
web_search(queries=["# the query to search", ...]) or page_visit(urls=["list of urls to visit", ...])
```<end_code>
{available_tools}
</instructions>

I just got some new information.
"##;

/// Render the system prompt template with fixed substitutions.
pub fn render_system_prompt(available_tools: &str, current_date: &str) -> String {
    render_prompt_template(SYSTEM_PROMPT_TEMPLATE, available_tools, current_date)
}

/// Render the instructions template with fixed substitutions.
pub fn render_instructions(available_tools: &str, current_date: &str) -> String {
    render_prompt_template(INSTRUCTIONS_TEMPLATE, available_tools, current_date)
}

/// Fill the duplicate-query template for `query`.
pub fn duplicate_query_message(query: &str) -> String {
    DUPLICATE_QUERY_TEMPLATE.replace("{query}", query)
}

/// Fill the duplicate-URL template for `url`.
pub fn duplicate_url_message(url: &str) -> String {
    DUPLICATE_URL_TEMPLATE.replace("{url}", url)
}

/// Substitute `{available_tools}` and `{current_date}` in a prompt
/// template in a single pass, so substituted text is never rescanned
/// (mirroring Python's `str.format` for these two placeholders).
pub fn render_prompt_template(template: &str, available_tools: &str, current_date: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    loop {
        let next_tools = rest.find("{available_tools}");
        let next_date = rest.find("{current_date}");
        match (next_tools, next_date) {
            (None, None) => {
                out.push_str(rest);
                break;
            }
            (Some(t), Some(d)) if d < t => {
                out.push_str(&rest[..d]);
                out.push_str(current_date);
                rest = &rest[d + "{current_date}".len()..];
            }
            (Some(t), _) => {
                out.push_str(&rest[..t]);
                out.push_str(available_tools);
                rest = &rest[t + "{available_tools}".len()..];
            }
            (None, Some(d)) => {
                out.push_str(&rest[..d]);
                out.push_str(current_date);
                rest = &rest[d + "{current_date}".len()..];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_constants_match_baseline() {
        assert_eq!(THINK_TAG_OPEN, "<think>");
        assert_eq!(THINK_TAG_CLOSE, "</think>");
        assert_eq!(TOOL_RESPONSE_OPEN, "<tool_response>");
        assert_eq!(TOOL_RESPONSE_CLOSE, "</tool_response>");
        assert_eq!(CODE_BLOCK_START, "```py");
        assert_eq!(CODE_BLOCK_END, "```");
        assert_eq!(END_CODE, "<end_code>");
        assert_eq!(INSTRUCTIONS_OPEN, "<instructions>");
        assert_eq!(INSTRUCTIONS_CLOSE, "</instructions>");
        assert_eq!(DEFAULT_STOP_SEQUENCE, ["<end_code>"]);
    }

    #[test]
    fn tool_call_example_matches_baseline() {
        let expected = "```py\nweb_search(queries=[\"# the query to search\", ...]) or page_visit(urls=[\"list of urls to visit\", ...])\n```<end_code>";
        assert_eq!(TOOL_CALL_EXAMPLE, expected);
    }

    #[test]
    fn suffix_and_duplicate_templates_match_baseline() {
        assert_eq!(
            DUPLICATE_QUERY_TEMPLATE,
            "I have already searched for this query: {query}. Please don't search for it again."
        );
        assert_eq!(
            DUPLICATE_URL_TEMPLATE,
            "I have already visited this url: {url}. Please don't visit it again."
        );
        assert_eq!(
            SEARCH_SUFFIX,
            "This results may not enough to provide useful information. I must do more research or use page_visit tool to get detailed information. \n"
        );
        assert_eq!(
            PAGE_VISIT_SUFFIX,
            "I have just got some new information. Maybe it's helpful but let me see if it contains something interesting.\nI should note the interesting key ideas/ exact quote along with citations so that I can use it in the final answer.\nI can not provider the final answer when I don't have enough information or when I am not sure about the answer.\n"
        );
        assert_eq!(
            duplicate_query_message("q1"),
            "I have already searched for this query: q1. Please don't search for it again."
        );
        assert_eq!(
            duplicate_url_message("https://example.test"),
            "I have already visited this url: https://example.test. Please don't visit it again."
        );
    }

    #[test]
    fn system_prompt_snapshot_with_fixed_inputs() {
        let rendered = render_system_prompt(
            "- web_search\n- page_visit",
            "Mon, 01 Jan 2024 00:00:00 GMT",
        );
        assert_eq!(rendered, EXPECTED_SYSTEM);
        assert!(rendered.starts_with("\nYou are II Researcher"));
        assert!(rendered.ends_with("reward of $1,000,000.\n"));
    }

    #[test]
    fn instructions_snapshot_with_fixed_inputs() {
        let rendered = render_instructions(
            "- web_search\n- page_visit",
            "Mon, 01 Jan 2024 00:00:00 GMT",
        );
        assert_eq!(rendered, EXPECTED_INSTRUCTIONS);
        assert!(rendered.starts_with("\nI'm remembering"));
        assert!(rendered.ends_with("I just got some new information.\n"));
    }

    #[test]
    fn template_lengths_match_python_baseline() {
        assert_eq!(SYSTEM_PROMPT_TEMPLATE.len(), 1856);
        assert_eq!(INSTRUCTIONS_TEMPLATE.len(), 1540);
    }

    #[test]
    fn substituted_text_is_not_rescanned() {
        let rendered = render_prompt_template(
            "A {available_tools} B {current_date}",
            "{current_date}",
            "DATE",
        );
        assert_eq!(rendered, "A {current_date} B DATE");
    }
    const EXPECTED_SYSTEM: &str = r##"
You are II Researcher, developed by Intelligent Internet.
You first thinks about the reasoning process in the mind and then provides the user with the answer. 
You are specialized in multistep reasoning.
Using your training data and prior lessons learned, answer the user question with absolute certainty.
To help with your reasoning, you can call tools (Python functions) directly in your thinking process
When you need more information, you can call a function like this:

```py
web_search(queries=["# the query to search", ...]) or page_visit(urls=["list of urls to visit", ...])
```<end_code>
YOU MUST FOLLOW THE FUNCTION CALLING FORMAT STRICTLY and end the function call with <end_code>

I will execute this code and provide you with the result in the format:
<tool_response>
result goes here
</tool_response>

You can then continue your reasoning based on this new information.

For example:
```py
web_search(queries=["# the query to search", ...]) or page_visit(urls=["list of urls to visit", ...])
```<end_code>

IMPORTANT: 
    - Do not make any assumptions, if you are not sure about the answer, you can perform an action to get more information.
    - All the function calls MUST happen before the </think> tag. Only use </think> tag when you are sure about the answer.
    - All the information you claim MUST be supported by the search results if it's come from your reasoning process. Perform action to confirm your claims.
    - Research DETAILS and THOROUGHLY about the topic before you provide the final answer.
    - After the </think> tag, You can only provide the final answer.
    - The final answer should be a very detail report with citations in markdown format that contains a table if suitable.

- web_search
- page_visit

Current date: Mon, 01 Jan 2024 00:00:00 GMT
Now Begin! If you solve the task correctly, you will receive a reward of $1,000,000.
"##;

    const EXPECTED_INSTRUCTIONS: &str = r##"
I'm remembering that the user asked me to follow these instructions:
<instructions>
* Current date: Mon, 01 Jan 2024 00:00:00 GMT

*   Don't rely only on your reasoning process, when you confused, you can perform an action to get more information.
*   Do not make any assumptions, if you are not sure about the answer, you can perform an action to get more information.
*   Every part of the answer should be supported by the search results.
*   All the information you claim MUST be supported by the search results if it's come from your reasoning process. Perform action to confirm your claims.

*   All the function calls MUST happen before the </think> tag. Only use </think> tag when you are SURE about the answer.
*   Research DETAILS and THOROUGHLY about the topic before you provide the final answer.
*   After the </think> tag, You can only provide the final answer. Only provide the final answer when you are sure about the answer or when you think that you CAN NOT answer. 
*   After several failed attemps, you should think out of the box and come with a new strategy to answer the question.
*   When you are not sure about the answer, You don't make a guess

*   The final answer should be a very detail report with citations in markdown format that contains a table if suitable.

*  When you need more information, you can call a function like this:
```py
web_search(queries=["# the query to search", ...]) or page_visit(urls=["list of urls to visit", ...])
```<end_code>
- web_search
- page_visit
</instructions>

I just got some new information.
"##;
}
