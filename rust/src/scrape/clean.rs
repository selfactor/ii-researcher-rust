//! Extracted-content normalization ported from
//! `Scraper.extract_data_from_url` and `markdown_to_text` in
//! `ii_researcher/tool_clients/scraper/scraper.py`.
//!
//! Python's pipeline: reject content shorter than 100 characters
//! (checked on the pre-clean text), convert markdown to plain text
//! (markdown → HTML → all text nodes joined with no separator), run
//! `cleantext.clean(fix_unicode=True, no_urls=True,
//! no_line_breaks=True, replace_with_url="<URL>", lower=False)`
//! (whose library defaults also transliterate to ASCII and normalize
//! whitespace), then delete literal `<br>` substrings.
//!
//! `fix_bad_unicode`'s ftfy step is approximated by repairing
//! UTF-8-as-Latin-1/cp1252 mojibake runs (see `repair_mojibake`)
//! plus NFC normalization; the visible transliteration, URL
//! replacement and whitespace behavior match the baseline.

use std::sync::OnceLock;

use unicode_normalization::UnicodeNormalization;

use super::{RawPageData, ScrapedContent};

/// Minimum pre-clean length (`len(content) < 100` in Python, counted
/// in characters).
pub const MIN_CONTENT_CHARS: usize = 100;

/// Replacement token for URLs (`replace_with_url="<URL>"`).
pub const URL_TOKEN: &str = "<URL>";

/// `markdown_to_text`: render markdown to HTML and concatenate every
/// text node with no separator.
pub fn markdown_to_text(markdown: &str) -> String {
    let parser = pulldown_cmark::Parser::new(markdown);
    let mut html = String::new();
    pulldown_cmark::html::push_html(&mut html, parser);
    let document = scraper::Html::parse_document(&html);
    super::html::all_text_concat(&document)
}

fn url_regex() -> &'static fancy_regex::Regex {
    static RE: OnceLock<fancy_regex::Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // cleantext's URL_REGEX, transliterated for fancy-regex
        // (lookbehind/lookahead are unsupported by the regex crate).
        // The Python pattern is compiled with re.IGNORECASE
        // (flags 34), so uppercase schemes/hosts match too.
        fancy_regex::Regex::new(
            r"(?i)(?:^|(?<![\w\/\.]))(?:(?:https?:\/\/|ftp:\/\/|www\d{0,3}\.))(?:\S+(?::\S*)?@)?(?:(?!(?:10|127)(?:\.\d{1,3}){3})(?!(?:169\.254|192\.168)(?:\.\d{1,3}){2})(?!172\.(?:1[6-9]|2\d|3[0-1])(?:\.\d{1,3}){2})(?:[1-9]\d?|1\d\d|2[01]\d|22[0-3])(?:\.(?:1?\d{1,2}|2[0-4]\d|25[0-5])){2}(?:\.(?:[1-9]\d?|1\d\d|2[0-4]\d|25[0-4]))|(?:(?:[a-z\u{00a1}-\u{ffff}0-9]-?)*[a-z\u{00a1}-\u{ffff}0-9]+)(?:\.(?:[a-z\u{00a1}-\u{ffff}0-9]-?)*[a-z\u{00a1}-\u{ffff}0-9]+)*(?:\.(?:[a-z\u{00a1}-\u{ffff}]{2,}))|(?:(localhost)))(?::\d{2,5})?(?:\/[^\)\]\}\s]*)?",
        )
        .expect("url regex")
    })
}

/// Map a character that could be one byte of UTF-8-as-Latin-1 or
/// UTF-8-as-cp1252 mojibake back to that byte: Latin-1 range
/// U+0080..U+00FF maps to itself, and the cp1252 punctuation range
/// (0x80..0x9F byte values) maps from its Unicode characters.
fn mojibake_byte(ch: char) -> Option<u8> {
    let cp = ch as u32;
    if (0x80..=0xFF).contains(&cp) {
        return Some(cp as u8);
    }
    let byte = match ch {
        '\u{20AC}' => 0x80,
        '\u{201A}' => 0x82,
        '\u{0192}' => 0x83,
        '\u{201E}' => 0x84,
        '\u{2026}' => 0x85,
        '\u{2020}' => 0x86,
        '\u{2021}' => 0x87,
        '\u{02C6}' => 0x88,
        '\u{2030}' => 0x89,
        '\u{0160}' => 0x8A,
        '\u{2039}' => 0x8B,
        '\u{0152}' => 0x8C,
        '\u{017D}' => 0x8E,
        '\u{2018}' => 0x91,
        '\u{2019}' => 0x92,
        '\u{201C}' => 0x93,
        '\u{201D}' => 0x94,
        '\u{2022}' => 0x95,
        '\u{2013}' => 0x96,
        '\u{2014}' => 0x97,
        '\u{02DC}' => 0x98,
        '\u{2122}' => 0x99,
        '\u{0161}' => 0x9A,
        '\u{203A}' => 0x9B,
        '\u{0153}' => 0x9C,
        '\u{017E}' => 0x9E,
        '\u{0178}' => 0x9F,
        _ => return None,
    };
    Some(byte)
}

fn flush_mojibake_run(run_chars: &[char], run_bytes: &[u8], out: &mut String) {
    if run_bytes.len() >= 2 {
        if let Ok(decoded) = std::str::from_utf8(run_bytes) {
            let has_control = decoded.chars().any(|c| ('\u{80}'..='\u{9F}').contains(&c));
            if !has_control && decoded.chars().count() < run_chars.len() {
                out.push_str(decoded);
                return;
            }
        }
    }
    out.extend(run_chars.iter());
}

/// Repair UTF-8 mojibake the way ftfy's `fix_text` does for the
/// common cases: each maximal run of Latin-1/cp1252-mappable
/// non-ASCII characters is re-encoded to bytes and decoded as
/// UTF-8; the repair is kept only when the whole run decodes
/// strictly and shrinks (multi-byte sequences merged). Legitimate
/// accented text (e.g. "Café", where `é` alone is not valid UTF-8
/// bytes) is left untouched, as is ASCII text.
pub fn repair_mojibake(text: &str) -> String {
    if text.is_ascii() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut run_chars: Vec<char> = Vec::new();
    let mut run_bytes: Vec<u8> = Vec::new();
    for ch in text.chars() {
        match mojibake_byte(ch) {
            Some(byte) => {
                run_chars.push(ch);
                run_bytes.push(byte);
            }
            None => {
                flush_mojibake_run(&run_chars, &run_bytes, &mut out);
                run_chars.clear();
                run_bytes.clear();
                out.push(ch);
            }
        }
    }
    flush_mojibake_run(&run_chars, &run_bytes, &mut out);
    out
}

/// `cleantext.clean` with the scraper's arguments and defaults:
/// mojibake repair + NFC fix-up, ASCII transliteration, URL
/// replacement with `<URL>`, and whitespace normalization with no
/// line breaks (every whitespace run becomes one space; edges
/// trimmed). Case and punctuation are preserved.
pub fn clean_text(text: &str) -> String {
    let repaired = repair_mojibake(text);
    let fixed: String = repaired.nfc().collect();
    let transliterated = unidecode::unidecode(&fixed);
    let lowered = transliterated.to_ascii_lowercase();
    let urls_replaced =
        if lowered.contains("http") || lowered.contains("ftp") || lowered.contains("www") {
            url_regex()
                .replace_all(&transliterated, URL_TOKEN)
                .into_owned()
        } else {
            transliterated
        };
    urls_replaced
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Full R44 normalization of one adapter output: `None` when the raw
/// content is shorter than 100 characters, else the cleaned plain
/// text with `<br>` substrings removed.
pub fn normalize_scraped_content(content: &str) -> Option<String> {
    if content.chars().count() < MIN_CONTENT_CHARS {
        return None;
    }
    let text = markdown_to_text(content);
    let cleaned = clean_text(&text);
    Some(cleaned.replace("<br>", ""))
}

/// Apply R44 normalization to a full adapter output, producing the
/// `{"url", "raw_content", "title"}` page record Python builds.
/// Too-short content keeps its title with `raw_content: None`.
pub fn raw_page_data(url: &str, output: ScrapedContent) -> RawPageData {
    let raw_content = normalize_scraped_content(&output.content);
    RawPageData {
        url: url.to_string(),
        raw_content,
        title: output.title,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = "# Café Résumé Guide\n\n\
        The café serves **fresh** croissants and links to [the menu](https://example.com/menu) daily.\n\
        Visit www.example.com/cafe or https://example.com/food for details — open “late” nights.\n\
        Second line with<br>a break and ﬁne pâtés.";

    #[test]
    fn markdown_to_text_strips_markup_and_urls() {
        // Python test_scraper.py TestMarkdownToText expectations.
        let result = markdown_to_text(
            "# Header\n\nThis is **bold** text with a [link](https://example.com)",
        );
        assert!(result.contains("Header"), "{result}");
        assert!(result.contains("This is bold text with a link"), "{result}");
        assert!(!result.contains("https://example.com"), "{result}");
    }

    #[test]
    fn fixture_pipeline_matches_python_baseline() {
        // Expected string produced by the Python pipeline
        // (markdown_to_text + cleantext.clean + <br> removal).
        assert_eq!(
            normalize_scraped_content(FIXTURE).expect("long enough"),
            "Cafe Resume Guide The cafe serves fresh croissants and links to \
             the menu daily. Visit <URL> or <URL> for details -- open \"late\" \
             nights. Second line witha break and fine pates."
        );
    }

    #[test]
    fn hundred_character_boundary() {
        assert_eq!(normalize_scraped_content(&"a".repeat(99)), None);
        assert_eq!(
            normalize_scraped_content(&"a".repeat(100)),
            Some("a".repeat(100))
        );
    }

    #[test]
    fn raw_page_data_preserves_title_when_too_short() {
        let page = raw_page_data(
            "https://example.com",
            ScrapedContent::new("Short", "My Title"),
        );
        assert_eq!(page.raw_content, None);
        assert_eq!(page.title, "My Title");
        assert_eq!(page.url, "https://example.com");
    }

    #[test]
    fn clean_text_transliterates_unicode() {
        assert_eq!(
            clean_text("Café ﬁancée — smart “quotes” … naïve résumé"),
            "Cafe fiancee -- smart \"quotes\" ... naive resume"
        );
        assert_eq!(clean_text("Ünïcödé ß €"), "Unicode ss EUR");
    }

    #[test]
    fn clean_text_replaces_urls_like_cleantext() {
        assert_eq!(
            clean_text("See https://example.com. Next"),
            "See <URL>. Next"
        );
        assert_eq!(
            clean_text("See https://example.com, then go"),
            "See <URL>, then go"
        );
        assert_eq!(clean_text("(https://example.com/x)"), "(<URL>)");
        assert_eq!(clean_text("ftp://files.example.com/x here"), "<URL> here");
        assert_eq!(
            clean_text("www.example.com. trailing dot"),
            "<URL>. trailing dot"
        );
        // Bare domains, emails and one-letter TLDs are not matched.
        assert_eq!(
            clean_text("Bare example.com/path here"),
            "Bare example.com/path here"
        );
        assert_eq!(
            clean_text("http://a.b/c?d=e&f=g end"),
            "http://a.b/c?d=e&f=g end"
        );
        assert_eq!(
            clean_text("Mail me at user@example.com please"),
            "Mail me at user@example.com please"
        );
    }

    #[test]
    fn clean_text_replaces_uppercase_urls() {
        // cleantext's URL_REGEX is compiled IGNORECASE in Python.
        assert_eq!(
            clean_text("See HTTPS://EXAMPLE.COM/PATH now"),
            "See <URL> now"
        );
        assert_eq!(
            clean_text("See Https://Example.Com/Path now"),
            "See <URL> now"
        );
        assert_eq!(clean_text("See WWW.EXAMPLE.COM now"), "See <URL> now");
        assert_eq!(clean_text("HTTP://example.com/x here"), "<URL> here");
    }

    #[test]
    fn mojibake_repair_matches_ftfy_on_cafe_fixture() {
        // Python (ftfy) outputs verified against cleantext baseline:
        // "CafÃ© rÃ©sumÃ©" -> "Cafe resume" after full clean.
        assert_eq!(repair_mojibake("CafÃ© rÃ©sumÃ©"), "Café résumé");
        assert_eq!(clean_text("CafÃ© rÃ©sumÃ©"), "Cafe resume");
        // Latin-1 style smart-quote mojibake (bytes E2 80 9C / E2 80 9D).
        let moji =
            "\u{00E2}\u{0080}\u{009C}late\u{00E2}\u{0080}\u{009D} \u{00E2}\u{0080}\u{0093} fine";
        assert_eq!(repair_mojibake(moji), "\u{201C}late\u{201D} \u{2013} fine");
        assert_eq!(clean_text(moji), "\"late\" - fine");
        // cp1252 style: â € œ maps back through bytes E2 80 9C.
        let moji1252 = "\u{00E2}\u{20AC}\u{0153}late\u{00E2}\u{20AC}\u{009D}";
        assert_eq!(repair_mojibake(moji1252), "\u{201C}late\u{201D}");
    }

    #[test]
    fn mojibake_repair_leaves_legitimate_text_alone() {
        assert_eq!(repair_mojibake("Café résumé"), "Café résumé");
        assert_eq!(repair_mojibake("déjà vu — naïve"), "déjà vu — naïve");
        assert_eq!(repair_mojibake("plain ascii"), "plain ascii");
        assert_eq!(clean_text("Café résumé"), "Cafe resume");
    }

    #[test]
    fn clean_text_collapses_whitespace_and_preserves_case_punct() {
        assert_eq!(
            clean_text("  Line one\nLine   two\r\n\tLine three  "),
            "Line one Line two Line three"
        );
        assert_eq!(
            clean_text("Keep CASE, punct! a_b-c.d/e:f;g"),
            "Keep CASE, punct! a_b-c.d/e:f;g"
        );
    }

    #[test]
    fn br_substrings_removed_after_cleaning() {
        // "<br>" deletion happens after cleantext in Python and
        // joins the surrounding text with no space.
        let content = format!("{}<br>{}", "word ".repeat(30), "tail");
        let cleaned = normalize_scraped_content(&content).expect("long enough");
        assert!(!cleaned.contains("<br>"), "{cleaned}");
        assert!(cleaned.contains("word tail"), "{cleaned}");
    }
}
