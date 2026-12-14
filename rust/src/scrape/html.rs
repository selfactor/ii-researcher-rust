//! HTML title/body extraction ported from
//! `ii_researcher/tool_clients/scraper/utils.py`
//! (`extract_title`, `clean_soup`, `get_text_from_soup`).
//!
//! Python removes `script`, `style`, `footer`, `header`, `nav`,
//! `menu`, `sidebar` and `svg` elements wholesale, then any element
//! carrying a `nav`, `menu`, `sidebar` or `footer` class, and reads
//! the remaining text with BeautifulSoup's
//! `get_text(strip=True, separator="\n")` followed by collapsing
//! whitespace runs of length two or more to a single space. The
//! `<title>` text is part of that text (it is not excluded), and the
//! extracted title is the first `<title>` element's raw text, or
//! empty when there is none.

use scraper::node::Node;
use scraper::{Html, Selector};

/// Tag names decomposed by `clean_soup` (first pass).
const DISALLOWED_TAGS: &[&str] = &[
    "script", "style", "footer", "header", "nav", "menu", "sidebar", "svg",
];

/// Class tokens decomposed by `clean_soup` (second pass).
const DISALLOWED_CLASSES: &[&str] = &["nav", "menu", "sidebar", "footer"];

/// Title and readable text extracted from one HTML document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedHtml {
    pub title: String,
    pub text: String,
}

fn is_disallowed(element: &scraper::node::Element) -> bool {
    let local: &str = &element.name.local;
    if DISALLOWED_TAGS.contains(&local) {
        return true;
    }
    element
        .classes()
        .any(|class: &str| DISALLOWED_CLASSES.contains(&class))
}

fn walk_text(node: ego_tree::NodeRef<'_, Node>, skip_disallowed: bool, out: &mut Vec<String>) {
    for child in node.children() {
        match child.value() {
            Node::Text(text) => out.push(text.text.to_string()),
            Node::Element(element) => {
                if skip_disallowed && is_disallowed(element) {
                    continue;
                }
                walk_text(child, skip_disallowed, out);
            }
            _ => {}
        }
    }
}

/// Collapse every run of two or more whitespace characters to one
/// space, preserving single whitespace characters, matching
/// `re.sub(r"\s{2,}", " ", text)`.
fn collapse_whitespace_runs(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending: Option<(char, usize)> = None;
    for ch in text.chars() {
        if ch.is_whitespace() {
            pending = Some(match pending {
                Some((first, count)) => (first, count + 1),
                None => (ch, 1),
            });
            continue;
        }
        if let Some((first, count)) = pending.take() {
            out.push(if count >= 2 { ' ' } else { first });
        }
        out.push(ch);
    }
    if let Some((first, count)) = pending {
        out.push(if count >= 2 { ' ' } else { first });
    }
    out
}

/// `get_text_from_soup` over an already-cleaned walk: stripped,
/// non-empty text nodes joined with newlines, then whitespace runs
/// collapsed.
fn readable_text(document: &Html) -> String {
    let mut nodes = Vec::new();
    walk_text(document.tree.root(), true, &mut nodes);
    let parts: Vec<&str> = nodes
        .iter()
        .map(|node| node.trim())
        .filter(|node| !node.is_empty())
        .collect();
    collapse_whitespace_runs(&parts.join("\n"))
}

/// All descendant text nodes of a parsed document concatenated with
/// no separator and no trimming (`"".join(soup.find_all(string=True))`),
/// used by the markdown-to-text conversion in [`super::clean`].
pub(crate) fn all_text_concat(document: &Html) -> String {
    let mut nodes = Vec::new();
    walk_text(document.tree.root(), false, &mut nodes);
    nodes.concat()
}

/// `extract_title`: the first `<title>` element's text, or empty when
/// the document has no title element.
pub fn extract_title(html: &str) -> String {
    let document = Html::parse_document(html);
    title_of(&document)
}

fn title_of(document: &Html) -> String {
    let selector = Selector::parse("title").expect("static selector");
    match document.select(&selector).next() {
        Some(element) => element.text().collect(),
        None => String::new(),
    }
}

/// `clean_soup` + `get_text_from_soup`: readable text with unwanted
/// elements removed.
pub fn extract_readable_text(html: &str) -> String {
    let document = Html::parse_document(html);
    readable_text(&document)
}

/// Title and readable text in one parse (the BeautifulSoup adapter's
/// `clean_soup` → `get_text_from_soup` + `extract_title` sequence).
pub fn extract_html(html: &str) -> ExtractedHtml {
    let document = Html::parse_document(html);
    ExtractedHtml {
        title: title_of(&document),
        text: readable_text(&document),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Baseline fixture output verified against the Python
    /// `clean_soup`/`get_text_from_soup`/`extract_title` behavior.
    const FIXTURE: &str = r#"<html><head><title>My Page &amp; Title</title></head><body>
<nav>Nav links here</nav>
<script>var x = "scripttext";</script>
<style>.a{color:red}</style>
<article><h1>Heading One</h1><p>First   paragraph with    spaces.</p>
<p>Second paragraph
with line breaks.</p></article>
<div class="sidebar">Sidebar junk</div>
<div class="content">Keep this div text</div>
<footer>Footer junk</footer>
</body></html>"#;

    #[test]
    fn fixture_yields_clean_text_and_title() {
        let out = extract_html(FIXTURE);
        assert_eq!(out.title, "My Page & Title");
        assert_eq!(
            out.text,
            "My Page & Title\nHeading One\nFirst paragraph with spaces.\n\
             Second paragraph\nwith line breaks.\nKeep this div text"
        );
    }

    #[test]
    fn disallowed_classes_are_removed() {
        let html = r#"<html><body>
<div class="content">Keep this</div>
<div class="nav">Remove this</div>
<div class="content menu">Remove this too</div>
<div class="sidebar">Remove this too</div>
<div class="footer extra">Remove this too</div>
</body></html>"#;
        assert_eq!(extract_readable_text(html), "Keep this");
    }

    #[test]
    fn missing_title_is_empty() {
        assert_eq!(extract_title("<html><head></head><body></body></html>"), "");
        assert_eq!(
            extract_title("<html><head><title>Test Title</title></head><body></body></html>"),
            "Test Title"
        );
    }

    #[test]
    fn missing_body_text_is_title_only() {
        // Python get_text_from_soup includes the title text node.
        let html = "<html><head><title>T</title></head><body></body></html>";
        assert_eq!(extract_readable_text(html), "T");
        assert_eq!(extract_html("").text, "");
        assert_eq!(extract_html("").title, "");
    }

    #[test]
    fn whitespace_runs_collapse_but_single_newlines_stay() {
        let html = "<html><body><div>First paragraph</div>\
                    <div>Second   paragraph  with    spaces</div></body></html>";
        let text = extract_readable_text(html);
        assert!(text.contains("First paragraph"));
        assert!(text.contains("Second paragraph with spaces"));
        assert!(!text.contains("  "));
    }
}
