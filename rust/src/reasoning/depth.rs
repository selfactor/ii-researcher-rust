//! Pass control for opt-in deeper research.

use std::collections::HashSet;
use std::str::FromStr;

use crate::error::{Result, ServiceError};
use crate::tools::history::{SearchPass, ToolHistory};

/// Maximum research passes, or exhaustive search until successful saturation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResearchDepth {
    /// Existing single-pass behavior.
    #[default]
    One,
    /// At most two passes.
    Two,
    /// At most three passes.
    Three,
    /// At most four passes.
    Four,
    /// At most five passes.
    Five,
    /// Continue until a fresh search pass cannot add a unique source.
    Exhaustive,
}

impl FromStr for ResearchDepth {
    type Err = ServiceError;

    fn from_str(raw: &str) -> Result<Self> {
        match raw {
            "1" => Ok(Self::One),
            "2" => Ok(Self::Two),
            "3" => Ok(Self::Three),
            "4" => Ok(Self::Four),
            "5" => Ok(Self::Five),
            "exhaustive" => Ok(Self::Exhaustive),
            _ => Err(ServiceError::input(
                "depth must be 1, 2, 3, 4, 5, or exhaustive",
            )),
        }
    }
}

impl ResearchDepth {
    fn pass_limit(self) -> Option<usize> {
        match self {
            Self::One => Some(1),
            Self::Two => Some(2),
            Self::Three => Some(3),
            Self::Four => Some(4),
            Self::Five => Some(5),
            Self::Exhaustive => None,
        }
    }
}

pub(crate) struct DepthProgress {
    limit: Option<usize>,
    pass: usize,
    sources: HashSet<String>,
    reminded: bool,
}

impl DepthProgress {
    pub(crate) fn new(depth: ResearchDepth, history: &mut ToolHistory) -> Option<Self> {
        if depth == ResearchDepth::One {
            history.search_pass = None;
            return None;
        }
        history.search_pass = Some(SearchPass::default());
        Some(Self {
            limit: depth.pass_limit(),
            pass: 1,
            sources: HashSet::new(),
            reminded: false,
        })
    }

    pub(crate) fn instructions(&self, original: &str) -> String {
        format!(
            "{original}\nYou are on research pass {}. Use web_search with fresh queries \
             to investigate gaps or alternative terms, consult relevant sources, then \
             summarize this pass. A previously searched query does not count.",
            self.pass
        )
    }

    /// Returns true when the report may be rendered.
    pub(crate) fn finish_pass(&mut self, history: &mut ToolHistory) -> Result<bool> {
        let evidence = history
            .search_pass
            .as_ref()
            .expect("deeper run has a search pass");
        if evidence.failed > 0 {
            return Err(ServiceError::upstream(
                None,
                None,
                format!("research pass {} had a search provider failure", self.pass),
            ));
        }
        if evidence.succeeded == 0 {
            if self.reminded {
                return Err(ServiceError::upstream(
                    None,
                    None,
                    format!("research pass {} ended without a fresh search", self.pass),
                ));
            }
            self.reminded = true;
            return Ok(false);
        }
        let before = self.sources.len();
        self.sources.extend(
            history
                .get_searched_queries()
                .iter()
                .filter_map(|source| normalize_source(source)),
        );
        if self.sources.len() == before || self.limit == Some(self.pass) {
            return Ok(true);
        }
        self.pass += 1;
        self.reminded = false;
        history.search_pass = Some(SearchPass::default());
        Ok(false)
    }
}

fn normalize_source(raw: &str) -> Option<String> {
    let mut url = url::Url::parse(raw).ok()?;
    if !matches!(url.scheme(), "http" | "https") {
        return None;
    }
    url.set_fragment(None);
    if url.path().len() > 1 && url.path().ends_with('/') {
        let path = url.path().trim_end_matches('/').to_owned();
        url.set_path(&path);
    }
    if url.query().is_some() {
        let mut pairs: Vec<_> = url.query_pairs().into_owned().collect();
        pairs.sort_unstable();
        url.query_pairs_mut().clear().extend_pairs(pairs);
    }
    Some(url.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_normalization_ignores_fragments_default_ports_and_query_order() {
        assert_eq!(
            normalize_source("HTTPS://A.com:443/x/?b=2&a=1#f"),
            normalize_source("https://a.com/x?a=1&b=2")
        );
        assert_ne!(
            normalize_source("https://a.com/x?a=1"),
            normalize_source("https://a.com/x?a=2")
        );
        assert_eq!(normalize_source("file:///private"), None);
    }
}
