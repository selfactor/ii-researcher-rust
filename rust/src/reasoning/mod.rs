//! Reasoning core: prompt constants now; parser modules are added by
//! their owning workers.

pub mod action;
pub mod agent;
pub mod depth;
pub mod fences;
pub mod literals;
pub mod output;
pub mod prompts;
pub mod stream;
pub mod trace;
pub(crate) mod unicode_names;
