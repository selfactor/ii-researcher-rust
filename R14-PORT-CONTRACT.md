# II-Researcher Rust action parser

## 1. Scope

Use the Python reference at 59525d9 and the eight selected rows of II-RESEARCHER-RUST-PORT-PRD.md. Leave Python intact. Implement a standalone library under rust/ with no interpreter dependency. Use fixed fixtures without network calls or real credentials. Review each row before releasing its dependents.

## 2. Contract

**VAL-PORT-001** — Build the library with compatible configuration and prompts.
Surface: cli
Needs: none
Behavior: A developer can build the crate, obtain redacted service errors and reproduce the Python defaults and fixed-date prompts.
Evidence: Record cargo check --manifest-path rust/Cargo.toml and passing Rust tests for errors, numeric settings, stop lists and prompt snapshots.

**VAL-PORT-002** — Parse tool calls as data.
Surface: cli
Needs: VAL-PORT-001
Behavior: A caller can select the last matching fence or raw call and read ordered keyword values with nested literals. Reject executable expressions, attributes, unpacking and malformed calls.
Evidence: Record cargo test --manifest-path rust/Cargo.toml with cases for fences, literals, positional arguments, repeated keys and invalid syntax. Compare against Python reference tests.

## 3. Execution Topology

## Phase 1: Port the action parser
**Purpose:** Establish types and stable prompt inputs for the parser.

### 1.1 Build the library
**Targets:** VAL-PORT-001
**Dependencies:** []
**Implementation Details**
- Implement R01, R02, R03, R04 and R06 in order. Verify VAL-PORT-001.

### 1.2 Parse actions
**Targets:** VAL-PORT-002
**Dependencies:** ["1.1"]
**Implementation Details**
- Combine fence selection and literal decoding into a safe parser.
Implement R12 and R13 before R14. Verify VAL-PORT-002 and rerun the library tests.
