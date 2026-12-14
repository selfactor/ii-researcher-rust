//! R18: render conversation turns and the full reasoning trace.
//!
//! Mirrors `ii_researcher/reasoning/models/trace.py`: an action turn
//! renders its output's full form, a blank line, the tool-response
//! block, and the optional suffix; a plain turn renders its raw
//! output. The trace opens with the think tag and the question,
//! joins turns with newlines, places instructions differently for
//! empty and non-empty traces, and appends a closing think tag when
//! the last turn is marked last and the text does not already end
//! with one.

use crate::reasoning::output::ModelOutput;
use crate::reasoning::prompts::{
    THINK_TAG_CLOSE, THINK_TAG_OPEN, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN,
};

/// One conversation turn: a model output, its tool result, and suffix.
#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    /// The model output for this turn.
    pub output: ModelOutput,
    /// Text returned by the invoked tool (unused for plain output).
    pub action_result: String,
    /// Instruction suffix appended after an action turn.
    pub suffix: Option<String>,
}

impl Turn {
    /// Build a turn from its parts.
    pub fn new(
        output: ModelOutput,
        action_result: impl Into<String>,
        suffix: Option<String>,
    ) -> Self {
        Turn {
            output,
            action_result: action_result.into(),
            suffix,
        }
    }

    /// Render this turn. `last_turn` mirrors the Python parameter;
    /// both branches render identically in the original.
    pub fn to_string(&mut self, last_turn: bool) -> String {
        let _ = last_turn;
        if self.output.action.is_some() {
            format!(
                "{}\n\n{TOOL_RESPONSE_OPEN}{}{TOOL_RESPONSE_CLOSE}\n{}",
                self.output.to_string(),
                self.action_result,
                self.suffix.as_deref().unwrap_or("")
            )
        } else {
            self.output.raw.clone()
        }
    }
}

/// The whole reasoning trace for one question.
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    /// The user question.
    pub query: String,
    /// Turns in conversation order.
    pub turns: Vec<Turn>,
}

impl Trace {
    /// Build a trace for `query` from ordered turns.
    pub fn new(query: impl Into<String>, turns: Vec<Turn>) -> Self {
        Trace {
            query: query.into(),
            turns,
        }
    }

    /// Render the trace, with optional instructions placed per the
    /// Python layout for empty and non-empty turn lists.
    pub fn to_string(&mut self, instructions: Option<&str>) -> String {
        let instructions = instructions.unwrap_or("");
        let count = self.turns.len();
        let turn_messages: Vec<String> = self
            .turns
            .iter_mut()
            .enumerate()
            .map(|(i, turn)| turn.to_string(i + 1 == count))
            .collect();
        let mut result = if self.turns.is_empty() {
            format!(
                "{THINK_TAG_OPEN} {instructions} \nSo, the user's question is: '{}' \n",
                self.query
            ) + &turn_messages.join("\n")
        } else {
            format!(
                "{THINK_TAG_OPEN} So, the user's question is: '{}' ",
                self.query
            ) + &turn_messages.join("\n")
                + &format!("\n{instructions}")
        };
        if !self.turns.is_empty()
            && self.turns.last().is_some_and(|turn| turn.output.is_last)
            && !result.trim().ends_with(THINK_TAG_CLOSE)
        {
            result.push_str(THINK_TAG_CLOSE);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning::literals::LiteralValue;

    fn action_turn(raw: &str, result: &str, suffix: Option<&str>) -> Turn {
        Turn::new(
            ModelOutput {
                action: Some(crate::reasoning::action::Action::new(
                    "test_action",
                    vec![("arg".to_string(), LiteralValue::String("value".to_string()))],
                )),
                raw: raw.to_string(),
                is_last: false,
            },
            result,
            suffix.map(str::to_string),
        )
    }

    #[test]
    fn turn_with_action_renders_tool_block() {
        let mut turn = action_turn(
            "Test output with action",
            "Action result",
            Some("Test suffix"),
        );
        assert_eq!(
            turn.to_string(false),
            "Test output with action<end_code>\n\n<tool_response>Action result</tool_response>\nTest suffix"
        );
        let mut turn = action_turn(
            "Test output with action",
            "Action result",
            Some("Test suffix"),
        );
        assert_eq!(
            turn.to_string(true),
            "Test output with action<end_code>\n\n<tool_response>Action result</tool_response>\nTest suffix"
        );
        let mut turn = action_turn("Test output with action", "Action result", None);
        assert_eq!(
            turn.to_string(false),
            "Test output with action<end_code>\n\n<tool_response>Action result</tool_response>\n"
        );
    }

    #[test]
    fn turn_without_action_renders_raw() {
        let mut turn = Turn::new(
            ModelOutput::new("Test output without action"),
            "Action result",
            None,
        );
        assert_eq!(turn.to_string(false), "Test output without action");
    }

    #[test]
    fn empty_trace_layout() {
        let mut trace = Trace::new("Test query", vec![]);
        assert_eq!(
            trace.to_string(None),
            "<think>  \nSo, the user's question is: 'Test query' \n"
        );
        let mut trace = Trace::new("Test query", vec![]);
        assert_eq!(
            trace.to_string(Some("Test instructions")),
            "<think> Test instructions \nSo, the user's question is: 'Test query' \n"
        );
    }

    #[test]
    fn trace_with_turns_layout() {
        let turns = vec![
            action_turn("Turn 1 output", "Turn 1 result", None),
            Turn::new(ModelOutput::new("Turn 2 output"), "Turn 2 result", None),
        ];
        let mut trace = Trace::new("Test query", turns);
        assert_eq!(
            trace.to_string(None),
            "<think> So, the user's question is: 'Test query' Turn 1 output<end_code>\n\n<tool_response>Turn 1 result</tool_response>\n\nTurn 2 output\n"
        );

        let turns = vec![
            action_turn("Turn 1 output", "Turn 1 result", None),
            Turn::new(ModelOutput::new("Turn 2 output"), "Turn 2 result", None),
        ];
        let mut trace = Trace::new("Test query", turns);
        assert_eq!(
            trace.to_string(Some("INSTR")),
            "<think> So, the user's question is: 'Test query' Turn 1 output<end_code>\n\n<tool_response>Turn 1 result</tool_response>\n\nTurn 2 output\nINSTR"
        );
    }

    #[test]
    fn terminal_trace_appends_closing_think_tag() {
        let mut last = ModelOutput::new("Last turn");
        last.is_last = true;
        let mut trace = Trace::new("Test query", vec![Turn::new(last, "Result", None)]);
        assert_eq!(
            trace.to_string(None),
            "<think> So, the user's question is: 'Test query' Last turn\n</think>"
        );

        // Already closed (after trimming) takes no second tag.
        let mut closed = ModelOutput::new("Last turn</think>");
        closed.is_last = true;
        let mut trace = Trace::new("Test query", vec![Turn::new(closed, "Result", None)]);
        assert_eq!(
            trace.to_string(None),
            "<think> So, the user's question is: 'Test query' Last turn</think>\n"
        );

        let mut act = action_turn("Act raw", "Res", Some("SUF"));
        act.output.is_last = true;
        let mut trace = Trace::new("Test query", vec![act]);
        assert_eq!(
            trace.to_string(None),
            "<think> So, the user's question is: 'Test query' Act raw<end_code>\n\n<tool_response>Res</tool_response>\nSUF\n</think>"
        );
    }
}
