//! Recursive character chunking, mirroring LangChain's
//! `RecursiveCharacterTextSplitter` as configured by the Python
//! `ContextCompressor` (`chunk_size`, `chunk_overlap`, default separators
//! `["\n\n", "\n", " ", ""]`, `keep_separator=True`).
//!
//! Lengths are measured in Unicode code points, matching Python `len(str)`.
//! Pieces at or over `chunk_size` are re-split with the next separator;
//! smaller pieces are merged greedily and rejoined with an empty separator
//! (because the separator is kept at the start of the following piece),
//! then stripped of surrounding whitespace like the Python splitter.

use std::collections::VecDeque;

use super::CompressError;

/// Separators used by `RecursiveCharacterTextSplitter` by default.
pub const DEFAULT_SEPARATORS: [&str; 4] = ["\n\n", "\n", " ", ""];

/// Whether `c` is whitespace for Python `str.split()` / `str.strip()`.
///
/// Python also treats `\x1c`..=`\x1f` as whitespace, which Rust's
/// `char::is_whitespace` does not.
pub(crate) fn is_python_whitespace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Split `text` on runs of Python whitespace, discarding empty pieces,
/// matching Python `text.split()`.
pub fn python_whitespace_split(text: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, c) in text.char_indices() {
        if is_python_whitespace(c) {
            if let Some(s) = start.take() {
                words.push(&text[s..idx]);
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        words.push(&text[s..]);
    }
    words
}

/// Number of words in `text`, matching Python `len(text.split())`.
pub fn word_count(text: &str) -> usize {
    python_whitespace_split(text).len()
}

/// Clamp input to the first `max_input_words` words, joined with single
/// spaces, matching `" ".join(context.split()[:max_input_words])` in
/// `ContextCompressor.acompress`.
pub fn clamp_input_words(text: &str, max_input_words: usize) -> String {
    python_whitespace_split(text)
        .into_iter()
        .take(max_input_words)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Length in Unicode code points, matching Python `len(s)`.
fn char_len(s: &str) -> usize {
    s.chars().count()
}

/// Recursive character text splitter with the Python defaults for
/// separators and separator keeping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecursiveCharacterSplitter {
    chunk_size: usize,
    chunk_overlap: usize,
}

impl RecursiveCharacterSplitter {
    /// Create a splitter. Fails when `chunk_overlap > chunk_size`,
    /// matching LangChain's `TextSplitter` validation.
    pub fn new(chunk_size: usize, chunk_overlap: usize) -> Result<Self, CompressError> {
        if chunk_overlap > chunk_size {
            return Err(CompressError::InvalidChunkConfig {
                chunk_size,
                chunk_overlap,
            });
        }
        Ok(Self {
            chunk_size,
            chunk_overlap,
        })
    }

    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    pub fn chunk_overlap(&self) -> usize {
        self.chunk_overlap
    }

    /// Split `text` into chunks, matching
    /// `RecursiveCharacterTextSplitter(...).split_text(text)`.
    pub fn split_text(&self, text: &str) -> Vec<String> {
        self.split_recursive(text, &DEFAULT_SEPARATORS)
    }

    fn split_recursive(&self, text: &str, separators: &[&str]) -> Vec<String> {
        // Get appropriate separator: the first one present in the text.
        let mut separator = separators.last().copied().unwrap_or("");
        let mut new_separators: &[&str] = &[];
        for (i, s) in separators.iter().enumerate() {
            if s.is_empty() {
                separator = s;
                break;
            }
            if text.contains(s) {
                separator = s;
                new_separators = &separators[i + 1..];
                break;
            }
        }

        let splits = split_with_regex(text, separator);
        let mut final_chunks: Vec<String> = Vec::new();
        let mut good_splits: Vec<String> = Vec::new();
        for s in splits {
            if char_len(&s) < self.chunk_size {
                good_splits.push(s);
            } else {
                if !good_splits.is_empty() {
                    let merged = self.merge_splits(std::mem::take(&mut good_splits), "");
                    final_chunks.extend(merged);
                }
                if new_separators.is_empty() {
                    final_chunks.push(s);
                } else {
                    final_chunks.extend(self.split_recursive(&s, new_separators));
                }
            }
        }
        if !good_splits.is_empty() {
            final_chunks.extend(self.merge_splits(good_splits, ""));
        }
        final_chunks
    }

    fn merge_splits(&self, splits: Vec<String>, separator: &str) -> Vec<String> {
        let separator_len = char_len(separator);
        let mut docs: Vec<String> = Vec::new();
        let mut current_doc: VecDeque<String> = VecDeque::new();
        let mut total: usize = 0;
        for d in splits {
            let len_d = char_len(&d);
            let sep_len = if current_doc.is_empty() {
                0
            } else {
                separator_len
            };
            if total + len_d + sep_len > self.chunk_size && !current_doc.is_empty() {
                if let Some(doc) = join_docs(&current_doc, separator) {
                    docs.push(doc);
                }
                while total > self.chunk_overlap
                    || (total
                        + len_d
                        + if current_doc.is_empty() {
                            0
                        } else {
                            separator_len
                        }
                        > self.chunk_size
                        && total > 0)
                {
                    let Some(first) = current_doc.pop_front() else {
                        break;
                    };
                    total -= char_len(&first)
                        + if current_doc.is_empty() {
                            0
                        } else {
                            separator_len
                        };
                }
            }
            current_doc.push_back(d);
            total += len_d
                + if current_doc.len() > 1 {
                    separator_len
                } else {
                    0
                };
        }
        if let Some(doc) = join_docs(&current_doc, separator) {
            docs.push(doc);
        }
        docs
    }
}

/// Join pieces and strip Python whitespace from both ends; an empty result
/// yields `None`. Mirrors `TextSplitter._join_docs` with
/// `strip_whitespace=True`.
fn join_docs(docs: &VecDeque<String>, separator: &str) -> Option<String> {
    let joined = docs.iter().cloned().collect::<Vec<_>>().join(separator);
    let stripped = joined.trim_matches(is_python_whitespace);
    if stripped.is_empty() {
        None
    } else {
        Some(stripped.to_string())
    }
}

/// Split `text` on `separator`, keeping the separator at the start of the
/// following piece (`keep_separator=True` behaves as `"start"` in the
/// Python splitter). An empty separator splits into code points. Empty
/// pieces are discarded.
fn split_with_regex(text: &str, separator: &str) -> Vec<String> {
    if separator.is_empty() {
        return text.chars().map(|c| c.to_string()).collect();
    }
    // Alternating non-separator / separator pieces, as `re.split` with a
    // capturing group produces.
    let mut parts: Vec<String> = Vec::new();
    let mut rest = text;
    loop {
        match rest.find(separator) {
            Some(pos) => {
                parts.push(rest[..pos].to_string());
                parts.push(separator.to_string());
                rest = &rest[pos + separator.len()..];
            }
            None => {
                parts.push(rest.to_string());
                break;
            }
        }
    }
    // Pairs of (separator, following text).
    let mut splits: Vec<String> = Vec::new();
    let mut i = 1;
    while i + 1 < parts.len() {
        splits.push(format!("{}{}", parts[i], parts[i + 1]));
        i += 2;
    }
    if parts.len().is_multiple_of(2) {
        if let Some(last) = parts.last() {
            splits.push(last.clone());
        }
    }
    let mut out: Vec<String> = Vec::with_capacity(splits.len() + 1);
    if let Some(first) = parts.first() {
        out.push(first.clone());
    }
    out.extend(splits);
    out.retain(|s| !s.is_empty());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values captured from the Python baseline
    // (langchain-text-splitters 0.3.6, RecursiveCharacterTextSplitter).
    const MIXED: &str = "Alpha beta gamma delta epsilon zeta eta theta\n\n\
        Second paragraph has several words to split around here indeed yes\n\
        a line with trailing spaces   \n\n\n\
        Supercalifragilisticexpialidociouslongwordwithoutanyspacesatall12345 \
        more words follow here now\n\
        Final\tbit with tabs\tand  double  spaces inside it.\n";

    const SAMPLE: &str = "This is the first paragraph of the sample text. \n\n\
        This is the second paragraph of the sample text.\n\n\
        This is the third paragraph of the sample text.\n\n\
        This is the fourth paragraph of the sample text.\n\n\
        This is the fifth paragraph of the sample text. \n\n\
        This is the sixth paragraph of the sample text.\n\n\
        This is the seventh paragraph of the sample text.\n\n\
        This is the eighth paragraph of the sample text.\n";

    fn owned(chunks: &[&str]) -> Vec<String> {
        chunks.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn sample_paragraphs_match_python() {
        let splitter = RecursiveCharacterSplitter::new(50, 0).unwrap();
        assert_eq!(
            splitter.split_text(SAMPLE),
            owned(&[
                "This is the first paragraph of the sample text.",
                "This is the second paragraph of the sample text.",
                "This is the third paragraph of the sample text.",
                "This is the fourth paragraph of the sample text.",
                "This is the fifth paragraph of the sample text.",
                "This is the sixth paragraph of the sample text.",
                "This is the seventh paragraph of the sample text.",
                "This is the eighth paragraph of the sample text.",
            ])
        );
    }

    #[test]
    fn mixed_whitespace_no_overlap_match_python() {
        let splitter = RecursiveCharacterSplitter::new(40, 0).unwrap();
        assert_eq!(
            splitter.split_text(MIXED),
            owned(&[
                "Alpha beta gamma delta epsilon zeta eta",
                "theta",
                "Second paragraph has several words to",
                "split around here indeed yes",
                "a line with trailing spaces",
                "Supercalifragilisticexpialidociouslongw",
                "ordwithoutanyspacesatall12345",
                "more words follow here now",
                "Final\tbit with tabs\tand  double  spaces",
                "inside it.",
            ])
        );
    }

    #[test]
    fn mixed_whitespace_with_overlap_match_python() {
        let splitter = RecursiveCharacterSplitter::new(40, 10).unwrap();
        assert_eq!(
            splitter.split_text(MIXED),
            owned(&[
                "Alpha beta gamma delta epsilon zeta eta",
                "zeta eta theta",
                "Second paragraph has several words to",
                "words to split around here indeed yes",
                "a line with trailing spaces",
                "Supercalifragilisticexpialidociouslongw",
                "ciouslongwordwithoutanyspacesatall12345",
                "more words follow here now",
                "Final\tbit with tabs\tand  double  spaces",
                "spaces inside it.",
            ])
        );
        let splitter = RecursiveCharacterSplitter::new(25, 5).unwrap();
        assert_eq!(
            splitter.split_text(MIXED),
            owned(&[
                "Alpha beta gamma delta",
                "epsilon zeta eta theta",
                "Second paragraph has",
                "has several words to",
                "to split around here",
                "here indeed yes",
                "a line with trailing",
                "spaces",
                "Supercalifragilisticexpi",
                "cexpialidociouslongwordwi",
                "ordwithoutanyspacesatall1",
                "tall12345",
                "more words follow here",
                "here now",
                "Final\tbit with tabs\tand",
                "double  spaces inside",
                "it.",
            ])
        );
    }

    #[test]
    fn long_word_forces_character_recursion_match_python() {
        let text = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ end.";
        let splitter = RecursiveCharacterSplitter::new(20, 5).unwrap();
        assert_eq!(
            splitter.split_text(text),
            owned(&[
                "abcdefghijklmnopqrst",
                "pqrstuvwxyz012345678",
                "456789ABCDEFGHIJKLMN",
                "JKLMNOPQRSTUVWXYZ",
                "end.",
            ])
        );
        let splitter = RecursiveCharacterSplitter::new(20, 0).unwrap();
        assert_eq!(
            splitter.split_text(text),
            owned(&[
                "abcdefghijklmnopqrst",
                "uvwxyz0123456789ABCD",
                "EFGHIJKLMNOPQRSTUVWX",
                "YZ",
                "end.",
            ])
        );
    }

    #[test]
    fn edge_cases_match_python() {
        let splitter = RecursiveCharacterSplitter::new(20, 0).unwrap();
        assert_eq!(
            splitter.split_text("\n\nhello world foo bar baz qux more text here\n\n"),
            owned(&["hello world foo bar", "baz qux more text", "here"])
        );
        assert_eq!(
            splitter.split_text("12345678901234567890"),
            owned(&["12345678901234567890"])
        );
        let splitter = RecursiveCharacterSplitter::new(20, 5).unwrap();
        assert_eq!(
            splitter.split_text("123456789012345678901"),
            owned(&["12345678901234567890", "678901"])
        );
        let splitter = RecursiveCharacterSplitter::new(15, 3).unwrap();
        assert_eq!(
            splitter.split_text("   leading and  double  spaces everywhere in this text block   "),
            owned(&[
                "leading and",
                "double",
                "spaces",
                "everywhere in",
                "in this text",
                "block",
            ])
        );
        assert!(splitter.split_text("").is_empty());
        assert!(splitter.split_text("   \n\n  \n ").is_empty());
    }

    #[test]
    fn unicode_lengths_are_code_points_match_python() {
        let text = "café résumé naïve façade αβγδ εζηθ ικλμ νξοπρς στυφχψω end";
        let splitter = RecursiveCharacterSplitter::new(20, 0).unwrap();
        assert_eq!(
            splitter.split_text(text),
            owned(&[
                "café résumé naïve",
                "façade αβγδ εζηθ",
                "ικλμ νξοπρς στυφχψω",
                "end",
            ])
        );
        let splitter = RecursiveCharacterSplitter::new(20, 5).unwrap();
        assert_eq!(
            splitter.split_text(text),
            owned(&[
                "café résumé naïve",
                "façade αβγδ εζηθ",
                "εζηθ ικλμ νξοπρς",
                "στυφχψω end",
            ])
        );
    }

    #[test]
    fn overlap_larger_than_chunk_size_is_rejected() {
        assert_eq!(
            RecursiveCharacterSplitter::new(10, 11),
            Err(CompressError::InvalidChunkConfig {
                chunk_size: 10,
                chunk_overlap: 11,
            })
        );
        assert!(RecursiveCharacterSplitter::new(10, 10).is_ok());
    }

    #[test]
    fn clamp_input_words_matches_python() {
        let long = format!("This is a {}with many words.", "word ".repeat(20));
        assert_eq!(clamp_input_words(&long, 7), "This is a word word word word");
        assert_eq!(
            clamp_input_words("one\n\ntwo\tthree   four\r\nfive\u{a0}six seven eight", 5),
            "one two three four five"
        );
        assert_eq!(clamp_input_words("one two", 0), "");
        assert_eq!(clamp_input_words("a b c", 100), "a b c");
        assert_eq!(clamp_input_words("", 10), "");
        assert_eq!(word_count("  one\ntwo\tthree  "), 3);
        assert_eq!(word_count(""), 0);
    }
}
