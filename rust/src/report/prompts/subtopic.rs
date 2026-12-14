//! Subtopic report prompt (R63).
//!
//! Port of `ReportConfig.generate_subtopic_report_messages` in
//! `ii_researcher/reasoning/config.py`. The user message embeds the
//! rendered research trace (in quotes), the content written for
//! previous subtopics, and the ordered outline, then instructs the
//! model to write only the `current_subtopic` section without
//! repeating earlier material. Prior sections are interpolated
//! verbatim as content. The outline interpolates with Python list
//! `repr` formatting via [`super::python_list_repr`], exactly as the
//! Python f-string renders `subtopics`. The embedded UTC date is an
//! explicit argument (see the `mod` docs);
//! [`generate_subtopic_report_messages_now`] supplies the live value.

use super::{current_utc_date, python_list_repr};
use crate::model::transport::ChatMessage;

/// System prompt for subtopic report generation, byte-for-byte from
/// `generate_subtopic_report_messages` in the Python baseline.
pub const SYSTEM_PROMPT: &str =
    "You are a professional writer. Please write a detailed report on the subtopic.";

/// Build the `[system, user]` messages for the `current_subtopic`
/// section of the report answering `query`, mirroring
/// `generate_subtopic_report_messages`. `subtopics` is the ordered
/// outline; `content_from_previous_subtopics` is passed through
/// verbatim; `current_date` is formatted as Python's `'%B %d, %Y'`.
pub fn generate_subtopic_report_messages(
    trace: &str,
    content_from_previous_subtopics: &str,
    subtopics: &[String],
    current_subtopic: &str,
    query: &str,
    current_date: &str,
) -> Vec<ChatMessage> {
    let outline = python_list_repr(subtopics);
    let user = format!(
        r##"
Context:
"{trace}"

Content from previous subtopics:
{content_from_previous_subtopics}

Main Topic and Subtopic:
Using the latest information available, you are constructing a detailed report on the subtopics: {outline} to answer the main topic: {query}. You are currently writing the report on the subtopic: {current_subtopic}.
You must limit the number of subsections to a maximum of 3

Content Focus:
- The report should focus on answering the question, be well-structured, informative, in-depth, and include facts and numbers if available.
- Use markdown syntax and follow the APA format.
- When presenting data, comparisons, or structured information, use markdown tables to enhance readability.

IMPORTANT:Content and Sections Uniqueness:
- This part of the instructions is crucial to ensure the content is unique and does not overlap with existing reports.
- Carefully review the existing headers and existing written contents provided below before writing any new subsections.
- Prevent any content that is already covered in the existing written contents.
- Do not use any of the existing headers as the new subsection headers.
- Do not repeat any information already covered in the existing written contents or closely related variations to avoid duplicates.
- If you have nested subsections, ensure they are unique and not covered in the existing written contents.
- Ensure that your content is entirely new and does not overlap with any information already covered in the previous subtopic reports.
- Your report must be written in the same language as the main topic and subtopic

- All the available topics are:

    {outline}

"Structure and Formatting":
- As this sub-report will be part of a larger report, include only the main body divided into suitable subtopics without any introduction or conclusion section.

- You MUST include markdown hyperlinks to relevant source URLs wherever referenced in the report, for example:

    ### Section Header
    
    This is a sample text ([in-text citation](url)).

- Use H2 for the main subtopic header (##) and H3 for subsections (###).
- Use smaller Markdown headers (e.g., H2 or H3) for content structure, avoiding the largest header (H1) as it will be used for the larger report's heading.
- Organize your content into distinct sections that build on top of each other and complement but do not overlap with existing subtopic reports.
- When adding similar or identical subsections to your report, you should clearly indicate the differences between and the new content and the existing written content from previous subtopic reports. For example:

    ### New header (similar to existing header)

    While the previous section discussed [topic A], this section will explore [topic B]."

"Date":
Assume the current date is {current_date} if required.

"IMPORTANT!":
- You must focus on your designated subtopic only. Each subtopic should build on the previous subtopic but do not repeat the same key information.
- The focus MUST be on the main topic! You MUST Leave out any information un-related to it!
- Must NOT have any introduction, conclusion, summary or reference section.
- You MUST use in-text citation references in APA format and make it with markdown hyperlink placed at the end of the sentence or paragraph that references them like this: ([in-text citation](url)).
- You MUST mention the difference between the existing content and the new content in the report if you are adding the similar or same subsections wherever necessary.

Do NOT add a conclusion section.
"##
    );
    vec![
        ChatMessage::new("system", SYSTEM_PROMPT),
        ChatMessage::new("user", user),
    ]
}

/// [`generate_subtopic_report_messages`] with the current UTC date,
/// matching the Python builder's internal `datetime.now(timezone.utc)`.
pub fn generate_subtopic_report_messages_now(
    trace: &str,
    content_from_previous_subtopics: &str,
    subtopics: &[String],
    current_subtopic: &str,
    query: &str,
) -> Vec<ChatMessage> {
    generate_subtopic_report_messages(
        trace,
        content_from_previous_subtopics,
        subtopics,
        current_subtopic,
        query,
        &current_utc_date(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRACE: &str = "TRACE_CONTENT";
    const PREVIOUS: &str = "PREV_CONTENT";
    const QUERY: &str = "QUERY_X";
    const CURRENT: &str = "Beta";
    const DATE: &str = "December 13, 2026";

    fn outline() -> Vec<String> {
        vec!["Alpha".to_string(), "Beta".to_string()]
    }

    #[test]
    fn system_prompt_matches_python_baseline() {
        assert_eq!(
            SYSTEM_PROMPT,
            "You are a professional writer. Please write a detailed report on the subtopic."
        );
        assert_eq!(SYSTEM_PROMPT.len(), 78);
    }

    #[test]
    fn messages_snapshot_with_fixed_inputs() {
        let messages =
            generate_subtopic_report_messages(TRACE, PREVIOUS, &outline(), CURRENT, QUERY, DATE);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content, SYSTEM_PROMPT);
        assert_eq!(messages[1].role, "user");
        let expected_user = r##"
Context:
"TRACE_CONTENT"

Content from previous subtopics:
PREV_CONTENT

Main Topic and Subtopic:
Using the latest information available, you are constructing a detailed report on the subtopics: ['Alpha', 'Beta'] to answer the main topic: QUERY_X. You are currently writing the report on the subtopic: Beta.
You must limit the number of subsections to a maximum of 3

Content Focus:
- The report should focus on answering the question, be well-structured, informative, in-depth, and include facts and numbers if available.
- Use markdown syntax and follow the APA format.
- When presenting data, comparisons, or structured information, use markdown tables to enhance readability.

IMPORTANT:Content and Sections Uniqueness:
- This part of the instructions is crucial to ensure the content is unique and does not overlap with existing reports.
- Carefully review the existing headers and existing written contents provided below before writing any new subsections.
- Prevent any content that is already covered in the existing written contents.
- Do not use any of the existing headers as the new subsection headers.
- Do not repeat any information already covered in the existing written contents or closely related variations to avoid duplicates.
- If you have nested subsections, ensure they are unique and not covered in the existing written contents.
- Ensure that your content is entirely new and does not overlap with any information already covered in the previous subtopic reports.
- Your report must be written in the same language as the main topic and subtopic

- All the available topics are:

    ['Alpha', 'Beta']

"Structure and Formatting":
- As this sub-report will be part of a larger report, include only the main body divided into suitable subtopics without any introduction or conclusion section.

- You MUST include markdown hyperlinks to relevant source URLs wherever referenced in the report, for example:

    ### Section Header
    
    This is a sample text ([in-text citation](url)).

- Use H2 for the main subtopic header (##) and H3 for subsections (###).
- Use smaller Markdown headers (e.g., H2 or H3) for content structure, avoiding the largest header (H1) as it will be used for the larger report's heading.
- Organize your content into distinct sections that build on top of each other and complement but do not overlap with existing subtopic reports.
- When adding similar or identical subsections to your report, you should clearly indicate the differences between and the new content and the existing written content from previous subtopic reports. For example:

    ### New header (similar to existing header)

    While the previous section discussed [topic A], this section will explore [topic B]."

"Date":
Assume the current date is December 13, 2026 if required.

"IMPORTANT!":
- You must focus on your designated subtopic only. Each subtopic should build on the previous subtopic but do not repeat the same key information.
- The focus MUST be on the main topic! You MUST Leave out any information un-related to it!
- Must NOT have any introduction, conclusion, summary or reference section.
- You MUST use in-text citation references in APA format and make it with markdown hyperlink placed at the end of the sentence or paragraph that references them like this: ([in-text citation](url)).
- You MUST mention the difference between the existing content and the new content in the report if you are adding the similar or same subsections wherever necessary.

Do NOT add a conclusion section.
"##;
        assert_eq!(messages[1].content, expected_user);
        assert_eq!(messages[1].content.len(), 3538);
    }

    #[test]
    fn prior_sections_pass_through_as_content_verbatim() {
        let previous = "## Alpha\n\nFirst section body with [citation](https://example.test/a).\n";
        let messages =
            generate_subtopic_report_messages(TRACE, previous, &outline(), CURRENT, QUERY, DATE);
        let user = &messages[1].content;
        assert!(user.contains(&format!("Content from previous subtopics:\n{previous}\n")));
        // Trace is quoted verbatim.
        assert!(user.contains(&format!("Context:\n\"{TRACE}\"\n")));
        // Empty prior content matches the Python first-section call.
        let first = generate_subtopic_report_messages(TRACE, "", &outline(), "Alpha", QUERY, DATE);
        assert!(first[1]
            .content
            .contains("Content from previous subtopics:\n\n\nMain Topic"));
        assert!(first[1]
            .content
            .contains("currently writing the report on the subtopic: Alpha."));
    }

    #[test]
    fn ordered_outline_and_current_topic_are_snapshot() {
        let messages =
            generate_subtopic_report_messages(TRACE, PREVIOUS, &outline(), CURRENT, QUERY, DATE);
        let user = &messages[1].content;
        // Ordered outline appears in both locations, Python-repr style.
        assert_eq!(user.matches("['Alpha', 'Beta']").count(), 2);
        assert!(user.contains("- All the available topics are:\n\n    ['Alpha', 'Beta']\n"));
        assert!(user.contains(
            "constructing a detailed report on the subtopics: ['Alpha', 'Beta'] to answer the main topic: QUERY_X."
        ));
        assert!(user.contains(
            "currently writing the report on the subtopic: Beta.\nYou must limit the number of subsections to a maximum of 3"
        ));
        // Reversing the outline changes both renderings.
        let reversed = vec!["Beta".to_string(), "Alpha".to_string()];
        let flipped =
            generate_subtopic_report_messages(TRACE, PREVIOUS, &reversed, "Alpha", QUERY, DATE);
        assert!(flipped[1].content.contains("['Beta', 'Alpha']"));
        // Python repr quoting for a heading containing an apostrophe.
        let apostrophe = vec!["O'Brien".to_string()];
        let quoted =
            generate_subtopic_report_messages(TRACE, PREVIOUS, &apostrophe, "O'Brien", QUERY, DATE);
        assert!(quoted[1].content.contains("[\"O'Brien\"]"));
    }

    #[test]
    fn now_variant_uses_current_utc_date() {
        let messages =
            generate_subtopic_report_messages_now(TRACE, PREVIOUS, &outline(), CURRENT, QUERY);
        let expected = generate_subtopic_report_messages(
            TRACE,
            PREVIOUS,
            &outline(),
            CURRENT,
            QUERY,
            &current_utc_date(),
        );
        assert_eq!(messages, expected);
    }
}
