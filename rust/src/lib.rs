//! II-Researcher, a deep search agent for referenced answers.
//!
//! II Deep Search: A reusable implementation of the II Deep Search agent

pub mod cli;
pub mod compress;
pub mod config;
pub mod error;
pub mod events;
pub mod http;
pub mod mcp;
pub mod model;
pub mod reasoning;
pub mod report;
pub mod scrape;
pub mod search;
pub mod text;
pub mod tools;
pub mod url;

/// Crate version, mirroring `ii_researcher.__version__` and `pyproject.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_cargo_package() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    }
}
