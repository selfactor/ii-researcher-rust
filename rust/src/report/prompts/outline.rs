//! Advanced outline prompt (R61).
//!
//! Port of `ReportConfig.generate_subtopics_messages` in
//! `ii_researcher/reasoning/config.py` (task R61). The system message
//! asks for report subtopics; the user message supplies the main
//! topic and the rendered research trace and constrains the outline
//! (2–7 unique, ordered, on-topic subtopics in the topic's language).
//! The model's reply is decoded against the strict `Subtopics`
//! schema owned by `crate::model::structured` (R24); this module
//! owns only message assembly.

use crate::model::transport::ChatMessage;

/// System prompt for subtopic generation, byte-for-byte from
/// `generate_subtopics_messages` in the Python baseline.
pub const SYSTEM_PROMPT: &str = "You are a professional writer. Please generate a list of subtopics that can answer the main topic and relevant to the provided research data.";

/// Build the `[system, user]` messages requesting report subtopics
/// for `query` from the rendered research `trace`, mirroring
/// `generate_subtopics_messages`.
pub fn generate_subtopics_messages(trace: &str, query: &str) -> Vec<ChatMessage> {
    let user = format!(
        "\n            Provided the main topic:\n\n            {query}\n\n            and research data:\n\n            {trace}\n\n            - Construct a list of subtopics which indicate the headers of a report document to be generated on the task. \n            - There should NOT be any duplicate subtopics.\n            - Limit the number of subtopics from 2 to 7\n            - Finally order the subtopics by their tasks, in a relevant and meaningful order which is presentable in a detailed report\n            - The subtopics must be written in the same language as the main topic.\n\n            \"IMPORTANT!\":\n            - Every subtopic MUST be relevant to the main topic and provided research data ONLY!\n            "
    );
    vec![
        ChatMessage::new("system", SYSTEM_PROMPT),
        ChatMessage::new("user", user),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRACE: &str = "TRACE_CONTENT";
    const QUERY: &str = "QUERY_X";

    #[test]
    fn system_prompt_matches_python_baseline() {
        assert_eq!(
            SYSTEM_PROMPT,
            "You are a professional writer. Please generate a list of subtopics that can answer the main topic and relevant to the provided research data."
        );
        assert_eq!(SYSTEM_PROMPT.len(), 141);
    }

    #[test]
    fn messages_snapshot_with_fixed_query_and_trace() {
        let messages = generate_subtopics_messages(TRACE, QUERY);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content, SYSTEM_PROMPT);
        assert_eq!(messages[1].role, "user");
        let expected_user = "\n            Provided the main topic:\n\n            QUERY_X\n\n            and research data:\n\n            TRACE_CONTENT\n\n            - Construct a list of subtopics which indicate the headers of a report document to be generated on the task. \n            - There should NOT be any duplicate subtopics.\n            - Limit the number of subtopics from 2 to 7\n            - Finally order the subtopics by their tasks, in a relevant and meaningful order which is presentable in a detailed report\n            - The subtopics must be written in the same language as the main topic.\n\n            \"IMPORTANT!\":\n            - Every subtopic MUST be relevant to the main topic and provided research data ONLY!\n            ";
        assert_eq!(messages[1].content, expected_user);
        assert_eq!(messages[1].content.len(), 711);
    }

    #[test]
    fn topic_selection_instructions_are_present() {
        let messages = generate_subtopics_messages(TRACE, QUERY);
        let user = &messages[1].content;
        assert!(user.contains("- There should NOT be any duplicate subtopics."));
        assert!(user.contains("- Limit the number of subtopics from 2 to 7"));
        assert!(user
            .contains("- The subtopics must be written in the same language as the main topic."));
        assert!(user.contains(
            "- Every subtopic MUST be relevant to the main topic and provided research data ONLY!"
        ));
        // Query precedes trace, under their respective labels.
        let query_at = user.find("QUERY_X").unwrap();
        let trace_at = user.find("TRACE_CONTENT").unwrap();
        assert!(query_at < trace_at);
    }

    #[test]
    fn messages_feed_the_subtopics_schema_request() {
        // The messages produced here are the input the structured
        // decoder (R24) sends with the strict Subtopics schema.
        let messages = generate_subtopics_messages(TRACE, QUERY);
        let format = crate::model::structured::subtopics_response_format();
        assert_eq!(format["json_schema"]["name"], "Subtopics");
        let body = crate::model::structured::subtopics_request_body(
            &crate::model::structured::SubtopicsRequest {
                model: "gpt-4o",
                messages: &messages,
                temperature: 0.2,
                top_p: 0.95,
            },
        );
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["role"], "user");
        assert!(body["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("QUERY_X"));
    }
}
