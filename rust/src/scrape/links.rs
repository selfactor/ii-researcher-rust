//! Hyperlink resolution and formatting ported from
//! `ii_researcher/tool_clients/scraper/browser/processing/html.py`
//! (`extract_hyperlinks`, `format_hyperlinks`).
//!
//! Both helpers are currently unused by every caller in the Python
//! baseline (no module imports them); they are ported here for the
//! browser adapter and recorded in `rust/docs/source-map.md`.

use scraper::{Html, Selector};

/// Extract `(link_text, absolute_url)` pairs for every anchor with an
/// `href`, in document order. Link text is the anchor's descendant
/// text concatenated with no separator (BeautifulSoup `link.text`);
/// URLs are resolved against `base_url` with `urljoin` semantics
/// (`Url::join`). Anchors without `href` are skipped, as in Python's
/// `find_all("a", href=True)`.
pub fn extract_hyperlinks(html: &str, base_url: &str) -> Vec<(String, String)> {
    let document = Html::parse_document(html);
    let selector = Selector::parse("a[href]").expect("static selector");
    let base = url::Url::parse(base_url).ok();
    document
        .select(&selector)
        .filter_map(|element| {
            let href = element.attr("href")?;
            let text: String = element.text().collect();
            let resolved = match &base {
                Some(base) => base
                    .join(href)
                    .map(|u| u.to_string())
                    .unwrap_or_else(|_| href.to_string()),
                None => href.to_string(),
            };
            Some((text, resolved))
        })
        .collect()
}

/// Format hyperlinks as `"{text} ({url})"` lines, matching Python's
/// `f"{link_text} ({link_url})"`.
pub fn format_hyperlinks(hyperlinks: &[(String, String)]) -> Vec<String> {
    hyperlinks
        .iter()
        .map(|(text, url)| format!("{text} ({url})"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = r##"<html><body>
<a href="/abs/path">Abs</a>
<a href="rel/page.html">Rel</a>
<a href="../up.html">Up</a>
<a href="https://other.com/x">Other</a>
<a href="#frag">Frag</a>
<a href="?q=2">Query</a>
<a name="anchor">No href</a>
<a href="page2.html">Multi <b>bold</b> text</a>
</body></html>"##;

    #[test]
    fn resolves_relative_links_against_base() {
        // Expected values verified against Python urljoin/BS4 output.
        let links = extract_hyperlinks(FIXTURE, "https://example.com/dir/index.html");
        assert_eq!(
            links,
            vec![
                (
                    "Abs".to_string(),
                    "https://example.com/abs/path".to_string()
                ),
                (
                    "Rel".to_string(),
                    "https://example.com/dir/rel/page.html".to_string()
                ),
                ("Up".to_string(), "https://example.com/up.html".to_string()),
                ("Other".to_string(), "https://other.com/x".to_string()),
                (
                    "Frag".to_string(),
                    "https://example.com/dir/index.html#frag".to_string()
                ),
                (
                    "Query".to_string(),
                    "https://example.com/dir/index.html?q=2".to_string()
                ),
                (
                    "Multi bold text".to_string(),
                    "https://example.com/dir/page2.html".to_string()
                ),
            ]
        );
    }

    #[test]
    fn formats_as_text_in_parens_url() {
        let links = extract_hyperlinks(FIXTURE, "https://example.com/dir/index.html");
        let formatted = format_hyperlinks(&links);
        assert_eq!(formatted[0], "Abs (https://example.com/abs/path)");
        assert_eq!(
            formatted[6],
            "Multi bold text (https://example.com/dir/page2.html)"
        );
        assert_eq!(formatted.len(), 7);
    }
}
