//! Budget selection over compressor results, mirroring the selection
//! half of `ContextCompressor.acompress` in Python.
//!
//! Each compressor result is a list of chunk indices sorted by decreasing
//! relevance. The selection keeps chunks within `max_output_words` by
//! word count (`len(chunk.split())` per chunk):
//!
//! * If the intersection of all results exceeds the budget, keep the
//!   most relevant intersection chunks in the first compressor's order,
//!   stopping at the first chunk that does not fit.
//! * Else if the union exceeds the budget, keep every intersection chunk,
//!   then fill from the remaining union chunks ranked by average position
//!   across compressors (absent compressors penalize by `len + 1`),
//!   stopping at the first chunk that does not fit. Ties break by
//!   original chunk index so the choice is stable.
//! * Else keep the whole union.
//!
//! The returned indices are always in document order. An empty list of
//! compressor results selects nothing.

use std::collections::{HashMap, HashSet};

use super::chunks::word_count;
use super::CompressError;

/// Select chunk indices within `max_output_words`, in document order.
pub fn select_indices(
    chunks: &[String],
    compressor_results: &[Vec<usize>],
    max_output_words: usize,
) -> Result<Vec<usize>, CompressError> {
    for result in compressor_results {
        for &index in result {
            if index >= chunks.len() {
                return Err(CompressError::IndexOutOfRange {
                    index,
                    num_chunks: chunks.len(),
                });
            }
        }
    }
    if compressor_results.is_empty() {
        return Ok(Vec::new());
    }

    let words_in_chunks: Vec<usize> = chunks.iter().map(|c| word_count(c)).collect();

    let result_sets: Vec<HashSet<usize>> = compressor_results
        .iter()
        .map(|r| r.iter().copied().collect())
        .collect();
    let intersection: HashSet<usize> = result_sets
        .iter()
        .skip(1)
        .fold(result_sets[0].clone(), |acc, set| {
            acc.intersection(set).copied().collect()
        });
    let union: HashSet<usize> = result_sets.iter().fold(HashSet::new(), |mut acc, set| {
        acc.extend(set.iter().copied());
        acc
    });

    let total_words =
        |indices: &HashSet<usize>| -> usize { indices.iter().map(|&i| words_in_chunks[i]).sum() };
    let total_words_in_intersection = total_words(&intersection);
    let total_words_in_union = total_words(&union);

    if total_words_in_intersection > max_output_words {
        // First compressor's ordering decides relevance; stop (do not
        // skip ahead) at the first chunk that does not fit.
        let mut seen: HashSet<usize> = HashSet::new();
        let mut current_words = 0usize;
        let mut selected: Vec<usize> = Vec::new();
        for &chunk_idx in &compressor_results[0] {
            if !intersection.contains(&chunk_idx) || !seen.insert(chunk_idx) {
                continue;
            }
            if current_words + words_in_chunks[chunk_idx] <= max_output_words {
                selected.push(chunk_idx);
                current_words += words_in_chunks[chunk_idx];
            } else {
                break;
            }
        }
        selected.sort_unstable();
        return Ok(selected);
    }

    if total_words_in_union > max_output_words {
        let mut selected: Vec<usize> = intersection.iter().copied().collect();
        let mut current_words = total_words_in_intersection;

        // First position of each index in each result, as Python's
        // `list.index` finds the first occurrence.
        let positions: Vec<HashMap<usize, usize>> = compressor_results
            .iter()
            .map(|result| {
                let mut map = HashMap::new();
                for (pos, &idx) in result.iter().enumerate() {
                    map.entry(idx).or_insert(pos);
                }
                map
            })
            .collect();

        let mut remaining: Vec<usize> = union.difference(&intersection).copied().collect();
        remaining.sort_by_key(|&idx| {
            let rank_sum: usize = compressor_results
                .iter()
                .zip(&positions)
                .map(|(result, pos)| pos.get(&idx).copied().unwrap_or(result.len() + 1))
                .sum();
            (rank_sum, idx)
        });

        for chunk_idx in remaining {
            if current_words + words_in_chunks[chunk_idx] <= max_output_words {
                selected.push(chunk_idx);
                current_words += words_in_chunks[chunk_idx];
            } else {
                break;
            }
        }
        selected.sort_unstable();
        return Ok(selected);
    }

    let mut selected: Vec<usize> = union.into_iter().collect();
    selected.sort_unstable();
    Ok(selected)
}

/// Select chunks within `max_output_words` and join them with `"\n"` in
/// document order, matching the Python return value.
pub fn select_chunks(
    chunks: &[String],
    compressor_results: &[Vec<usize>],
    max_output_words: usize,
) -> Result<String, CompressError> {
    let indices = select_indices(chunks, compressor_results, max_output_words)?;
    Ok(indices
        .iter()
        .map(|&i| chunks[i].as_str())
        .collect::<Vec<_>>()
        .join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic() -> Vec<String> {
        // Word counts 1, 2, 3, 4, 5, 6 for indices 0..=5.
        vec![
            "a".into(),
            "b b".into(),
            "c c c".into(),
            "d d d d".into(),
            "e e e e e".into(),
            "f f f f f f".into(),
        ]
    }

    fn sample() -> Vec<String> {
        [
            "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
        ]
        .iter()
        .map(|word| format!("This is the {word} paragraph of the sample text."))
        .collect()
    }

    #[test]
    fn fitting_union_returns_document_order() {
        let chunks = synthetic();
        let results = vec![vec![2, 0], vec![1]];
        assert_eq!(
            select_indices(&chunks, &results, 100).unwrap(),
            vec![0, 1, 2]
        );
        assert_eq!(
            select_chunks(&chunks, &results, 100).unwrap(),
            "a\nb b\nc c c"
        );
        // Python golden: small union scenario keeps chunks 0..=3.
        let chunks = sample();
        let results = vec![vec![0, 2], vec![1, 3]];
        assert_eq!(
            select_indices(&chunks, &results, 10000).unwrap(),
            vec![0, 1, 2, 3]
        );
    }

    #[test]
    fn oversized_intersection_uses_first_compressor_order_and_breaks() {
        // Intersection {0,2,3} costs 8 words > budget 5. First compressor
        // order is 2,3,0: take 2 (3 words), then 3 does not fit (4) and
        // selection stops instead of skipping ahead to 0, which would fit.
        let chunks = synthetic();
        let results = vec![vec![2, 3, 0], vec![0, 3, 2]];
        assert_eq!(select_indices(&chunks, &results, 5).unwrap(), vec![2]);

        // Python golden: intersection scenario keeps the first two chunks.
        let chunks = sample();
        let results = vec![vec![0, 1, 2, 3, 4], vec![2, 0, 1, 5, 6]];
        assert_eq!(
            select_chunks(&chunks, &results, 19).unwrap(),
            "This is the first paragraph of the sample text.\n\
             This is the second paragraph of the sample text."
        );
    }

    #[test]
    fn oversized_union_ranks_remaining_and_breaks() {
        let chunks = synthetic();
        // Intersection {0} (1 word). Remaining ranks (summed positions):
        // 2->5, 3->5, 4->6, 5->6, so order 2,3,4,5; budget 8 admits
        // 0+2+3 (1+3+4 words) and stops at 4.
        let results = vec![vec![0, 2, 5], vec![0, 3, 4]];
        assert_eq!(select_indices(&chunks, &results, 8).unwrap(), vec![0, 2, 3]);

        // Python golden: union scenario keeps chunks 0 and 1.
        let chunks = sample();
        let results = vec![vec![0, 1, 3, 5], vec![0, 2, 4, 6]];
        assert_eq!(select_indices(&chunks, &results, 19).unwrap(), vec![0, 1]);
    }

    #[test]
    fn oversized_union_ties_break_by_original_index() {
        let chunks = synthetic();
        // Rank sums: 5->3, 0->4, 4->3, 1->4. Sorted by (rank, index):
        // 4, 5, 0, 1. Budget 11 admits 4 (5 words) and 5 (6 words), then
        // stops at 0. Final indices come back in document order.
        let results = vec![vec![5, 0], vec![4, 1]];
        assert_eq!(select_indices(&chunks, &results, 11).unwrap(), vec![4, 5]);

        // Python golden: disagreeing compressors keep chunks 0 and 3
        // (tied rank sums 4 for both 0 and 3; 0 is considered first).
        let chunks = sample();
        let results = vec![vec![0, 1, 2], vec![3, 4, 5]];
        assert_eq!(select_indices(&chunks, &results, 18).unwrap(), vec![0, 3]);
        assert_eq!(
            select_chunks(&chunks, &results, 18).unwrap(),
            "This is the first paragraph of the sample text.\n\
             This is the fourth paragraph of the sample text."
        );
    }

    #[test]
    fn empty_and_duplicate_results() {
        let chunks = synthetic();
        assert_eq!(
            select_indices(&chunks, &[], 100).unwrap(),
            Vec::<usize>::new()
        );
        assert_eq!(select_chunks(&chunks, &[], 100).unwrap(), "");
        let results = vec![Vec::new(), Vec::new()];
        assert_eq!(select_chunks(&chunks, &results, 100).unwrap(), "");
        // Duplicates within a result collapse like Python sets.
        let results = vec![vec![0, 0, 2], vec![2, 1, 1]];
        assert_eq!(
            select_indices(&chunks, &results, 100).unwrap(),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn out_of_range_index_is_reported() {
        let chunks = synthetic();
        let results = vec![vec![0, 99]];
        assert_eq!(
            select_indices(&chunks, &results, 100),
            Err(CompressError::IndexOutOfRange {
                index: 99,
                num_chunks: 6,
            })
        );
    }
}
