//! Common text operations ported from `ii_researcher/utils/text_tools.py`
//! (and the duplicate `remove_all_line_breaks` in
//! `ii_researcher/tool_clients/search_client.py`).

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Replace every line break with a single space.
///
/// Mirrors the Python `re.sub(r"(\r\n|\n|\r)", " ", text)`: a CRLF pair
/// becomes one space, while each lone CR or LF becomes one space, so
/// consecutive line breaks produce consecutive spaces.
pub fn remove_all_line_breaks(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                result.push(' ');
            }
            '\n' => result.push(' '),
            _ => result.push(ch),
        }
    }
    result
}

/// Randomly sample `k` items from `items` without repetition.
///
/// If `k` is larger than the list length, the whole list is returned in
/// random order. `k == 0` and an empty list both yield an empty vector.
/// The input is never modified.
pub fn choose_k<T: Clone>(items: &[T], k: usize) -> Vec<T> {
    let mut rng = rand::rng();
    choose_k_with_rng(items, k, &mut rng)
}

/// Like [`choose_k`], but driven by a caller-supplied seed so results are
/// reproducible (used by tests).
pub fn choose_k_seeded<T: Clone>(items: &[T], k: usize, seed: u64) -> Vec<T> {
    let mut rng = StdRng::seed_from_u64(seed);
    choose_k_with_rng(items, k, &mut rng)
}

/// Like [`choose_k`], but driven by a caller-supplied RNG.
pub fn choose_k_with_rng<T: Clone, R: Rng>(items: &[T], k: usize, rng: &mut R) -> Vec<T> {
    if k == 0 || items.is_empty() {
        return Vec::new();
    }
    let take = k.min(items.len());
    let mut indices: Vec<usize> = (0..items.len()).collect();
    // Partial Fisher-Yates: shuffle only the first `take` positions.
    for i in 0..take {
        let j = rng.random_range(i..items.len());
        indices.swap(i, j);
    }
    indices[..take].iter().map(|&i| items[i].clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn remove_all_line_breaks_matches_python() {
        // Cases from tests/utils/test_text_tools.py.
        assert_eq!(remove_all_line_breaks("Hello\nWorld"), "Hello World");
        assert_eq!(
            remove_all_line_breaks("Hello\r\nWorld\rTest\nCase"),
            "Hello World Test Case"
        );
        assert_eq!(remove_all_line_breaks(""), "");
        assert_eq!(remove_all_line_breaks("Hello World"), "Hello World");
        assert_eq!(remove_all_line_breaks("Hello\n\n\nWorld"), "Hello   World");
        // Cases from tests/tool_clients/test_search_client.py.
        assert_eq!(remove_all_line_breaks("Hello\r\nWorld"), "Hello World");
        assert_eq!(remove_all_line_breaks("Hello\rWorld"), "Hello World");
        assert_eq!(remove_all_line_breaks("Hello\n\nWorld"), "Hello  World");
        // CRLF counts as one break; a trailing break still becomes a space.
        assert_eq!(remove_all_line_breaks("a\r\n\r\nb\n"), "a  b ");
        assert_eq!(remove_all_line_breaks("\r\n"), " ");
        assert_eq!(remove_all_line_breaks("\n\r"), "  ");
    }

    #[test]
    fn choose_k_smaller_list_seeded() {
        let items = [1, 2, 3, 4, 5];
        let result = choose_k_seeded(&items, 3, 42);
        assert_eq!(result.len(), 3);
        assert!(result.iter().all(|item| items.contains(item)));
        assert_eq!(result.iter().collect::<HashSet<_>>().len(), 3);
    }

    #[test]
    fn choose_k_is_deterministic_for_same_seed() {
        let items = ["a", "b", "c", "d", "e", "f", "g", "h"];
        assert_eq!(choose_k_seeded(&items, 4, 7), choose_k_seeded(&items, 4, 7));
        assert_eq!(choose_k_seeded(&items, 8, 7), choose_k_seeded(&items, 8, 7));
        // A seeded RNG passed directly gives the same result as the seed helper.
        let mut rng = StdRng::seed_from_u64(7);
        assert_eq!(
            choose_k_with_rng(&items, 4, &mut rng),
            choose_k_seeded(&items, 4, 7)
        );
    }

    #[test]
    fn choose_k_empty_zero_and_larger_than_list() {
        let items = [1, 2, 3, 4, 5];
        assert!(choose_k_seeded(&items[..0], 3, 1).is_empty());
        assert!(choose_k_seeded(&items, 0, 1).is_empty());

        let mut all = choose_k_seeded(&items, 5, 1);
        all.sort_unstable();
        assert_eq!(all, items);

        let mut clamped = choose_k_seeded(&items, 10, 1);
        assert_eq!(clamped.len(), 5);
        clamped.sort_unstable();
        assert_eq!(clamped, items);
    }

    #[test]
    fn choose_k_unseeded_and_preserves_original() {
        let items = vec!["a", "b", "c", "d"];
        let result = choose_k(&items, 2);
        assert_eq!(result.len(), 2);
        assert!(result.iter().all(|s| items.contains(s)));
        assert_eq!(items, vec!["a", "b", "c", "d"]);

        let original = [1, 2, 3, 4, 5];
        let _ = choose_k(&original, 3);
        assert_eq!(original, [1, 2, 3, 4, 5]);
    }
}
