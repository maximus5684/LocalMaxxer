//! CPU reference for prepared-input NemoChonk sparse multi-query attention.
//!
//! The pinned `llamacpp-model.cpp` (`build_indexer_top_k`, `build_mqa`)
//! separates the lightning indexer from actual attention, scales the index
//! weights by `1/sqrt(index_width * index_heads)`, and uses a causal mask.
//! `params.json` describes 4 index heads of width 128, top-k 2048, and 16
//! actual query heads of width 256 with one shared KV head. This reference
//! accepts smaller nonzero dimensions as well, with equal actual K/V widths.
//! The pinned model file calls `ggml_lightning_indexer` and `ggml_top_k`;
//! their kernel bodies are absent from the references. The DSA score uses
//! ReLU on each head's dot product before weighting and summing the heads.
//! Floating-point reductions use f64 for a scalar mathematical reference.
//!
//! Inputs represent one query and a contiguous, zero-based single-sequence
//! cache. Projection, normalization, quantization and cache management belong
//! to the caller. The output is the concatenated head readout before projection.

use std::fmt;

/// Nonzero dimensions of the prepared indexer and actual MQA.
#[derive(Debug, Clone, Copy)]
pub struct AttentionShape {
    pub index_heads: usize,
    pub index_width: usize,
    pub query_heads: usize,
    pub head_width: usize,
    pub top_k: usize,
}

/// All buffers are contiguous f32, with the last dimension varying fastest.
#[derive(Debug, Clone, Copy)]
pub struct PreparedAttention<'a> {
    /// Number of cached positions, including the query's own position.
    pub context_len: usize,
    /// Zero-based position in the cache. Only positions `0..=query_position`
    /// are causally visible, even if the supplied cache includes later rows.
    pub query_position: usize,
    /// Prepared index query `[index_heads, index_width]`.
    pub index_query: &'a [f32],
    /// Prepared shared index key `[context_len, index_width]`.
    pub index_keys: &'a [f32],
    /// Prepared signed weights `[index_heads]`, with the indexer's scale
    /// already applied (as in `build_indexer_top_k`).
    pub index_head_weights: &'a [f32],
    /// Prepared actual query `[query_heads, head_width]`, before QK scaling.
    pub query: &'a [f32],
    /// Actual shared key `[context_len, head_width]`.
    pub keys: &'a [f32],
    /// Actual shared value `[context_len, head_width]`.
    pub values: &'a [f32],
}

#[derive(Debug, PartialEq)]
pub struct AttentionOutput {
    /// Index scores in token-position order for the causal prefix. `None`
    /// when all visible keys fit within top-k and scoring can be skipped.
    pub index_scores: Option<Vec<f64>>,
    /// Positions shared by all actual query heads. Sparse selection is in
    /// descending score order, with smaller position first for exact ties.
    /// The dense case returns positions in increasing order.
    pub selected_positions: Vec<usize>,
    /// Concatenated head readouts `[query_heads, head_width]`.
    pub values: Vec<f32>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum AttentionError {
    ZeroDimension {
        dimension: &'static str,
    },
    SizeOverflow {
        buffer: &'static str,
    },
    LengthMismatch {
        buffer: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidPosition {
        position: usize,
        context_len: usize,
    },
    NonFinite {
        buffer: &'static str,
        element: usize,
    },
}

impl fmt::Display for AttentionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension { dimension } => write!(f, "{dimension} must be nonzero"),
            Self::SizeOverflow { buffer } => write!(f, "{buffer} element count overflows usize"),
            Self::LengthMismatch {
                buffer,
                expected,
                actual,
            } => {
                write!(f, "{buffer} requires {expected} elements, got {actual}")
            }
            Self::InvalidPosition {
                position,
                context_len,
            } => {
                write!(
                    f,
                    "query position {position} is outside context length {context_len}"
                )
            }
            Self::NonFinite { buffer, element } => write!(f, "{buffer}[{element}] must be finite"),
        }
    }
}

impl std::error::Error for AttentionError {}

/// Score visible index keys as `sum_h weight[h] * max(0, dot(q[h], k))`.
/// Select `min(top_k, query_position + 1)` causal positions. The query's own
/// position participates in the same ranking as every earlier position.
/// Lower-position tie breaking is a deterministic local choice, since the
/// pinned `ggml_top_k` call does not establish its tie order.
///
/// For each actual head independently, compute the softmax of its selected
/// actual QK dots divided by `sqrt(head_width)`, then reduce the corresponding
/// actual values. The index scores determine membership only.
///
/// All buffers must match the declared shape exactly, and each query buffer
/// and visible cache prefix must contain finite values, even in the dense
/// case. Future cache rows are never read. Products, sums and max-shifted
/// softmax use f64 so finite f32 inputs do not overflow intermediate products
/// or the weighted value reduction.
pub fn indexed_attention(
    shape: AttentionShape,
    input: PreparedAttention<'_>,
) -> Result<AttentionOutput, AttentionError> {
    validate(shape, input)?;
    let visible = input.query_position + 1;
    let mut selected_positions: Vec<_> = (0..visible).collect();
    let index_scores = if visible > shape.top_k {
        let scores: Vec<_> = input.index_keys[..visible * shape.index_width]
            .chunks_exact(shape.index_width)
            .map(|key| index_score(input.index_query, key, input.index_head_weights))
            .collect();
        selected_positions.sort_unstable_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .expect("index scores are finite")
                .then_with(|| a.cmp(&b))
        });
        selected_positions.truncate(shape.top_k);
        Some(scores)
    } else {
        None
    };

    let mut values = Vec::with_capacity(input.query.len());
    let scale = 1.0 / (shape.head_width as f64).sqrt();
    for query in input.query.chunks_exact(shape.head_width) {
        let mut logits: Vec<_> = selected_positions
            .iter()
            .map(|&position| {
                let start = position * shape.head_width;
                scale * dot(query, &input.keys[start..start + shape.head_width])
            })
            .collect();
        let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for logit in &mut logits {
            *logit = (*logit - max_logit).exp();
        }
        let normalizer: f64 = logits.iter().sum();
        for column in 0..shape.head_width {
            let weighted_sum: f64 = selected_positions
                .iter()
                .zip(&logits)
                .map(|(&position, &weight)| {
                    weight * f64::from(input.values[position * shape.head_width + column])
                })
                .sum();
            values.push((weighted_sum / normalizer) as f32);
        }
    }
    Ok(AttentionOutput {
        index_scores,
        selected_positions,
        values,
    })
}

fn validate(shape: AttentionShape, input: PreparedAttention<'_>) -> Result<(), AttentionError> {
    for (dimension, size) in [
        ("index_heads", shape.index_heads),
        ("index_width", shape.index_width),
        ("query_heads", shape.query_heads),
        ("head_width", shape.head_width),
        ("top_k", shape.top_k),
        ("context_len", input.context_len),
    ] {
        if size == 0 {
            return Err(AttentionError::ZeroDimension { dimension });
        }
    }
    if input.query_position >= input.context_len {
        return Err(AttentionError::InvalidPosition {
            position: input.query_position,
            context_len: input.context_len,
        });
    }

    let elements = |buffer, rows: usize, columns| {
        rows.checked_mul(columns)
            .ok_or(AttentionError::SizeOverflow { buffer })
    };
    let index_query = elements("index_query", shape.index_heads, shape.index_width)?;
    let index_keys = elements("index_keys", input.context_len, shape.index_width)?;
    let query = elements("query", shape.query_heads, shape.head_width)?;
    let keys = elements("keys", input.context_len, shape.head_width)?;
    let visible = input.query_position + 1;
    for (buffer, expected, visible_elements, data) in [
        ("index_query", index_query, index_query, input.index_query),
        (
            "index_keys",
            index_keys,
            visible * shape.index_width,
            input.index_keys,
        ),
        (
            "index_head_weights",
            shape.index_heads,
            shape.index_heads,
            input.index_head_weights,
        ),
        ("query", query, query, input.query),
        ("keys", keys, visible * shape.head_width, input.keys),
        ("values", keys, visible * shape.head_width, input.values),
    ] {
        if data.len() != expected {
            return Err(AttentionError::LengthMismatch {
                buffer,
                expected,
                actual: data.len(),
            });
        }
        if let Some(element) = data[..visible_elements].iter().position(|v| !v.is_finite()) {
            return Err(AttentionError::NonFinite { buffer, element });
        }
    }
    Ok(())
}

fn index_score(query: &[f32], key: &[f32], weights: &[f32]) -> f64 {
    query
        .chunks_exact(key.len())
        .zip(weights)
        .map(|(head, &weight)| f64::from(weight) * dot(head, key).max(0.0))
        .sum()
}

fn dot(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: AttentionShape = AttentionShape {
        index_heads: 2,
        index_width: 2,
        query_heads: 2,
        head_width: 4,
        top_k: 2,
    };

    const INPUT: PreparedAttention<'static> = PreparedAttention {
        context_len: 5,
        query_position: 3,
        index_query: &[1.0, -1.0, 1.0, 1.0],
        index_keys: &[4.0, -4.0, 1.0, 2.0, 2.0, 1.0, -2.0, -2.0, 100.0, 100.0],
        index_head_weights: &[0.5, 2.0],
        query: &[
            2.0 * std::f32::consts::LN_2,
            0.0,
            0.0,
            0.0,
            0.0,
            2.0 * std::f32::consts::LN_2,
            0.0,
            0.0,
        ],
        keys: &[
            100.0, 100.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 100.0, 100.0, 0.0, 0.0,
            1000.0, 1000.0, 0.0, 0.0,
        ],
        values: &[
            90.0, 90.0, 90.0, 90.0, 3.0, 6.0, 9.0, 12.0, 12.0, 0.0, -3.0, 6.0, 70.0, 70.0, 70.0,
            70.0, 1000.0, 1000.0, 1000.0, 1000.0,
        ],
    };

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!(
                (a - b).abs() < 1e-6,
                "actual {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn weighted_relu_scores_select_tokens_for_separate_actual_query_heads() {
        // Dots for the two index heads at positions 0..3 are (8, 0),
        // (-1, 3), (1, 3), (0, -4). ReLU then weights 1/2 and 2 give
        // 4, 6, 6.5, 0. Unweighted ReLU would select positions 0 and 2.
        let result = indexed_attention(SHAPE, INPUT).unwrap();
        assert_eq!(result.index_scores, Some(vec![4.0, 6.0, 6.5, 0.0]));
        assert_eq!(result.selected_positions, [2, 1]);
        // Actual head 0 has scaled logits ln(2) at position 1 and 0 at 2;
        // head 1 has these reversed. Hence their V mixtures are (2 V1+V2)/3
        // and (V1+2 V2)/3. Positions 0, 3 and future 4 have no contribution.
        assert_close(&result.values, &[6.0, 4.0, 5.0, 10.0, 9.0, 2.0, 1.0, 8.0]);
    }

    #[test]
    fn signed_weights_follow_activation_without_clamping_final_scores() {
        let result = indexed_attention(
            SHAPE,
            PreparedAttention {
                index_head_weights: &[-1.0, 2.0],
                ..INPUT
            },
        )
        .unwrap();
        assert_eq!(result.index_scores, Some(vec![-8.0, 6.0, 5.0, 0.0]));
        assert_eq!(result.selected_positions, [1, 2]);
    }

    #[test]
    fn short_and_equal_causal_context_include_every_visible_key() {
        let first = indexed_attention(
            SHAPE,
            PreparedAttention {
                query_position: 0,
                ..INPUT
            },
        )
        .unwrap();
        assert_eq!(first.index_scores, None);
        assert_eq!(first.selected_positions, [0]);
        assert_eq!(first.values, [90.0; 8]);

        let equal = indexed_attention(
            SHAPE,
            PreparedAttention {
                query_position: 1,
                query: &[0.0; 8],
                ..INPUT
            },
        )
        .unwrap();
        assert_eq!(equal.index_scores, None);
        assert_eq!(equal.selected_positions, [0, 1]);
        assert_eq!(
            equal.values,
            [46.5, 48.0, 49.5, 51.0, 46.5, 48.0, 49.5, 51.0]
        );

        let oversized_top_k = indexed_attention(
            AttentionShape { top_k: 10, ..SHAPE },
            PreparedAttention {
                query: &[0.0; 8],
                ..INPUT
            },
        )
        .unwrap();
        assert_eq!(oversized_top_k.index_scores, None);
        assert_eq!(oversized_top_k.selected_positions, [0, 1, 2, 3]);
        assert_eq!(
            oversized_top_k.values,
            [43.75, 41.5, 41.5, 44.5, 43.75, 41.5, 41.5, 44.5]
        );
    }

    #[test]
    fn cutoff_ties_depend_on_position_and_never_include_future() {
        let result = indexed_attention(
            SHAPE,
            PreparedAttention {
                index_head_weights: &[0.0, 0.0],
                ..INPUT
            },
        )
        .unwrap();
        assert_eq!(result.index_scores, Some(vec![0.0; 4]));
        assert_eq!(result.selected_positions, [0, 1]);

        let single = indexed_attention(AttentionShape { top_k: 1, ..SHAPE }, INPUT).unwrap();
        assert_eq!(single.selected_positions, [2]);
        assert_eq!(single.values, [12.0, 0.0, -3.0, 6.0, 12.0, 0.0, -3.0, 6.0]);
    }

    #[test]
    fn large_finite_products_and_softmax_reductions_stay_finite() {
        let m = f32::MAX;
        let result = indexed_attention(
            AttentionShape {
                index_heads: 1,
                index_width: 1,
                query_heads: 1,
                head_width: 1,
                top_k: 2,
            },
            PreparedAttention {
                context_len: 3,
                query_position: 2,
                index_query: &[m],
                index_keys: &[m, m / 2.0, 0.0],
                index_head_weights: &[m],
                query: &[m],
                keys: &[-m, m, m],
                values: &[-m, m, 0.0],
            },
        )
        .unwrap();
        let scores = result.index_scores.unwrap();
        assert!(scores[0].is_finite() && scores[0] > f64::from(m));
        assert_eq!(scores[0], 2.0 * scores[1]);
        assert_eq!(result.selected_positions, [0, 1]);
        assert_eq!(result.values, [m]);

        let result = indexed_attention(
            AttentionShape {
                index_heads: 1,
                index_width: 1,
                query_heads: 1,
                head_width: 1,
                top_k: 2,
            },
            PreparedAttention {
                context_len: 2,
                query_position: 1,
                index_query: &[m],
                index_keys: &[m, m],
                index_head_weights: &[m],
                query: &[m],
                keys: &[m, m],
                values: &[m, m],
            },
        )
        .unwrap();
        assert_eq!(result.values, [m]);
    }

    #[test]
    fn rejects_invalid_dimensions_positions_and_buffer_lengths() {
        for (shape, dimension) in [
            (
                AttentionShape {
                    index_heads: 0,
                    ..SHAPE
                },
                "index_heads",
            ),
            (
                AttentionShape {
                    index_width: 0,
                    ..SHAPE
                },
                "index_width",
            ),
            (
                AttentionShape {
                    query_heads: 0,
                    ..SHAPE
                },
                "query_heads",
            ),
            (
                AttentionShape {
                    head_width: 0,
                    ..SHAPE
                },
                "head_width",
            ),
            (AttentionShape { top_k: 0, ..SHAPE }, "top_k"),
        ] {
            assert_eq!(
                indexed_attention(shape, INPUT),
                Err(AttentionError::ZeroDimension { dimension })
            );
        }
        assert_eq!(
            indexed_attention(
                SHAPE,
                PreparedAttention {
                    context_len: 0,
                    ..INPUT
                }
            ),
            Err(AttentionError::ZeroDimension {
                dimension: "context_len"
            })
        );
        assert_eq!(
            indexed_attention(
                SHAPE,
                PreparedAttention {
                    query_position: 5,
                    ..INPUT
                }
            ),
            Err(AttentionError::InvalidPosition {
                position: 5,
                context_len: 5
            })
        );
        assert_eq!(
            indexed_attention(
                AttentionShape {
                    index_heads: usize::MAX,
                    ..SHAPE
                },
                INPUT
            ),
            Err(AttentionError::SizeOverflow {
                buffer: "index_query"
            })
        );

        for (input, buffer, expected) in [
            (
                PreparedAttention {
                    index_query: &[],
                    ..INPUT
                },
                "index_query",
                4,
            ),
            (
                PreparedAttention {
                    index_keys: &[],
                    ..INPUT
                },
                "index_keys",
                10,
            ),
            (
                PreparedAttention {
                    index_head_weights: &[],
                    ..INPUT
                },
                "index_head_weights",
                2,
            ),
            (
                PreparedAttention {
                    query: &[],
                    ..INPUT
                },
                "query",
                8,
            ),
            (PreparedAttention { keys: &[], ..INPUT }, "keys", 20),
            (
                PreparedAttention {
                    values: &[],
                    ..INPUT
                },
                "values",
                20,
            ),
        ] {
            assert_eq!(
                indexed_attention(SHAPE, input),
                Err(AttentionError::LengthMismatch {
                    buffer,
                    expected,
                    actual: 0
                })
            );
        }
    }

    #[test]
    fn rejects_nonfinite_visible_data_and_ignores_future_rows() {
        assert_eq!(
            indexed_attention(
                SHAPE,
                PreparedAttention {
                    index_head_weights: &[f32::NAN, 2.0],
                    ..INPUT
                }
            ),
            Err(AttentionError::NonFinite {
                buffer: "index_head_weights",
                element: 0
            })
        );
        let mut keys = INPUT.keys.to_vec();
        keys[4] = f32::INFINITY;
        assert_eq!(
            indexed_attention(
                SHAPE,
                PreparedAttention {
                    keys: &keys,
                    ..INPUT
                }
            ),
            Err(AttentionError::NonFinite {
                buffer: "keys",
                element: 4
            })
        );

        let mut index_keys = INPUT.index_keys.to_vec();
        index_keys[8] = f32::NAN;
        keys[4] = INPUT.keys[4];
        keys[16] = f32::INFINITY;
        let mut values = INPUT.values.to_vec();
        values[16] = f32::NAN;
        assert_eq!(
            indexed_attention(
                SHAPE,
                PreparedAttention {
                    index_keys: &index_keys,
                    keys: &keys,
                    values: &values,
                    ..INPUT
                }
            ),
            indexed_attention(SHAPE, INPUT)
        );
    }
}
