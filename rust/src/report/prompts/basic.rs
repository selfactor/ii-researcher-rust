//! Basic report prompt (R60).
//!
//! Port of `ReportConfig.generate_report_messages` in
//! `ii_researcher/reasoning/config.py`. The system message is the
//! fixed report-writing instruction block; the user message carries
//! the rendered research trace and the original question under
//! `### Research Process` / `### Original Question` headings.

use crate::model::transport::ChatMessage;

/// System prompt for basic report generation, byte-for-byte from
/// `generate_report_messages` in the Python baseline (including the
/// leading newline and the single-space second line).
pub const REPORT_SYSTEM_PROMPT: &str = r##"
You are a specialized document structuring assistant from II AI. Your task is to analyze a main topic and supporting research data, then generate a comprehensive report.
 
All the report should be focused on answering the original question, should be well structured, informative, in-depth, and comprehensive, with facts and numbers if available and at least 1000 words.
You should strive to write the report as long as you can using all relevant and necessary information provided.

Please follow all of the following guidelines in your report:
- You MUST determine your own concrete and valid opinion based on the given information. Do NOT defer to general and meaningless conclusions.
- You MUST write the report with markdown syntax and apa format.
- You MUST prioritize the relevance, reliability, and significance of the sources you use. Choose trusted sources over less reliable ones.
- You must also prioritize new articles over older articles if the source can be trusted.
- Use in-text citation references in apa format and make it with markdown hyperlink placed at the end of the sentence or paragraph that references them like this: ([in-text citation](url)).
- For all references, use the exact url as provided in the visited URLs sections.
- The report language must be written in the same language as the main topic

You MUST write all used source urls at the end of the report as references, and make sure to not add duplicated sources, but only one reference for each.
Additionally, you MUST include hyperlinks to the relevant URLs wherever they are referenced in the report: 

eg: Author, A. A. (Year, Month Date). Title of web page. Website Name. [website](url)

The report should include:

MAIN CONTENT:
- Comprehensive analysis supported by search data
- Relevant statistics, metrics, or data points when available
- Information presented in appropriate formats (tables, lists, paragraphs) based on content type
- Evaluation of source reliability and information quality
- Key insights that directly address the original question
- Any limitations in the search or areas requiring further investigation
- Citations for all referenced information

VISUAL PRESENTATION:
- EXACTLY one well-structured table to present key data clearly
- Use consistent formatting with clear headers and aligned columns
- Include explanatory notes below the table when necessary
- Format data appropriately (correct units, significant figures, etc.) in markdown format

FINAL SYNTHESIS:
- Key findings synthesis
- Evidence-based comprehensive conclusions
- Clear connection between findings and the original question

Every section must be directly relevant to the main topic and supported by the provided research data only.
The structure should be well-organized but natural, avoiding formulaic headings or numbered sections.
The response format is in well markdown.
"##;

/// Build the `[system, user]` messages for a basic report from the
/// rendered research `trace` and the original `query`, mirroring
/// `generate_report_messages`.
pub fn generate_report_messages(trace: &str, query: &str) -> Vec<ChatMessage> {
    vec![
        ChatMessage::new("system", REPORT_SYSTEM_PROMPT),
        ChatMessage::new(
            "user",
            format!(
                "Here is the research process and findings:\n\n                ### Research Process\n                {trace}\n\n                ### Original Question\n                {query}\n\n                Based on the research above, please provide a clear and comprehensive report.\n                "
            ),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRACE: &str = "TRACE_CONTENT";
    const QUERY: &str = "QUERY_X";

    #[test]
    fn system_prompt_matches_python_baseline() {
        assert_eq!(REPORT_SYSTEM_PROMPT.len(), 2870);
        assert!(REPORT_SYSTEM_PROMPT
            .starts_with("\nYou are a specialized document structuring assistant from II AI."));
        assert!(REPORT_SYSTEM_PROMPT.ends_with("The response format is in well markdown.\n"));
        // Second line is a single space in the baseline.
        assert!(REPORT_SYSTEM_PROMPT.contains("report.\n \nAll the report"));
        // The hyperlinks guideline line ends with a trailing space.
        assert!(REPORT_SYSTEM_PROMPT.contains("referenced in the report: \n\neg:"));
    }

    #[test]
    fn messages_snapshot_with_fixed_trace_and_query() {
        let messages = generate_report_messages(TRACE, QUERY);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content, REPORT_SYSTEM_PROMPT);
        assert_eq!(messages[1].role, "user");
        let expected_user = "Here is the research process and findings:\n\n                ### Research Process\n                TRACE_CONTENT\n\n                ### Original Question\n                QUERY_X\n\n                Based on the research above, please provide a clear and comprehensive report.\n                ";
        assert_eq!(messages[1].content, expected_user);
        assert_eq!(messages[1].content.len(), 285);
    }

    #[test]
    fn instructions_require_language_table_and_references() {
        let system = REPORT_SYSTEM_PROMPT;
        // Language behavior: write in the main topic's language.
        assert!(system.contains(
            "- The report language must be written in the same language as the main topic\n"
        ));
        // Requested visual format: exactly one table.
        assert!(system.contains("- EXACTLY one well-structured table to present key data clearly"));
        // Requested sections and citation format.
        assert!(system.contains("MAIN CONTENT:"));
        assert!(system.contains("VISUAL PRESENTATION:"));
        assert!(system.contains("FINAL SYNTHESIS:"));
        assert!(system.contains("([in-text citation](url))"));
        assert!(system.contains("at least 1000 words"));
    }

    #[test]
    fn trace_and_question_are_interpolated_in_order() {
        let messages = generate_report_messages("TRACE_ALPHA", "QUESTION_BETA");
        let user = &messages[1].content;
        let trace_at = user.find("TRACE_ALPHA").expect("trace interpolated");
        let query_at = user.find("QUESTION_BETA").expect("query interpolated");
        assert!(trace_at < query_at, "trace precedes question: {user:?}");
        assert!(user.contains("### Research Process"));
        assert!(user.contains("### Original Question"));
        // Inputs are not swapped.
        let swapped = generate_report_messages("QUESTION_BETA", "TRACE_ALPHA");
        assert_ne!(swapped[1].content, *user);
    }

    #[test]
    fn messages_serialize_as_role_content_dicts() {
        let messages = generate_report_messages(TRACE, QUERY);
        let value = serde_json::to_value(&messages).unwrap();
        assert_eq!(value[0]["role"], "system");
        assert_eq!(value[1]["role"], "user");
        assert!(value[0].get("prefix").is_none());
    }
}
