//! Scalar DeltaProduct recurrence for one prepared token of one NemoChonk head.
//!
//! Mathematical references: Caldera's `scan_rows` in [`ops.cu`] and Magnitude's
//! `delta_product_advance` recurrence in [`recurrent.seismic`], with rank-three
//! rectangular coverage in Magnitude's [`tests/nemochonk.rs`]. This implements
//! only the state update and pre-gate readout, not input preparation or the
//! downstream mixer. Scalar `f32` arithmetic is not a bitwise device reference.
//!
//! [`ops.cu`]: https://github.com/yassinsolim/caldera/blob/a25c022d30ffcfcccb799841810e47c09c207ef4/src/models/mistral5/kernels/ops.cu#L403-L468
//! [`recurrent.seismic`]: https://github.com/magnitudedev/magnitude/blob/4c7278c7613905b07f7d133cd89a98fe9f3ad002/inference/engine/kernels/kernels/recurrent.seismic#L1090-L1141
//! [`tests/nemochonk.rs`]: https://github.com/magnitudedev/magnitude/blob/4c7278c7613905b07f7d133cd89a98fe9f3ad002/inference/engine/kernels/tests/nemochonk.rs#L666-L676

use std::fmt;

/// Nonzero per-head dimensions. `rank` is the number of ordered innovations.
#[derive(Clone, Copy)]
pub struct HeadShape {
    pub key_width: usize,
    pub value_width: usize,
    pub rank: usize,
}

/// Token-local inputs; all slices are contiguous and unpadded.
#[derive(Clone, Copy)]
pub struct PreparedToken<'a> {
    /// Prepared query, length `key_width`.
    pub query: &'a [f32],
    /// Multiplier on the final readout only. Use `1.0` if folded into `query`.
    pub read_scale: f32,
    /// Normalized keys in rank order, `keys[rank_index * key_width + column]`.
    pub keys: &'a [f32],
    /// Prepared values in rank order, `values[rank_index * value_width + row]`.
    /// Values are not L2-normalized by the upstream recurrence.
    pub values: &'a [f32],
    /// One prepared innovation coefficient per rank, length `rank`.
    pub beta: &'a [f32],
    /// Prepared multiplicative factor, not a log decay. Applied once per token.
    pub decay: f32,
}

/// An invalid shape or buffer length for [`step_head`].
#[derive(Debug, PartialEq, Eq)]
pub enum ShapeError {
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
}

impl fmt::Display for ShapeError {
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
        }
    }
}

impl std::error::Error for ShapeError {}

/// Advance one head by one token and overwrite its `value_width` readout entries.
///
/// `state` is a row-major `[value_width, key_width]` matrix with element
/// `state[value_row * key_width + key_column]`. Start with zeros for a fresh
/// sequence and pass the updated state to the next token of the same layer and
/// head. The caller owns the state and can reuse the prepared input and readout
/// storage after this call; no state or input references are retained.
///
/// First scale the previous `S` by `decay`. For each rank `r` in increasing
/// order, form `u = beta[r] * (v_r - S k_r)` from the current state and apply
/// `S += u k_r^T`. Then write `read_scale * (S query)`; there is no gate or
/// output normalization here.
///
/// On a shape error neither mutable buffer is changed. The function validates
/// dimensions, not the caller's floating-point preparation (normalization,
/// coefficients, or finiteness).
pub fn step_head(
    shape: HeadShape,
    state: &mut [f32],
    token: PreparedToken<'_>,
    readout: &mut [f32],
) -> Result<(), ShapeError> {
    let HeadShape {
        key_width,
        value_width,
        rank,
    } = shape;
    for (dimension, size) in [
        ("key_width", key_width),
        ("value_width", value_width),
        ("rank", rank),
    ] {
        if size == 0 {
            return Err(ShapeError::ZeroDimension { dimension });
        }
    }

    let elements = |buffer, rows: usize, columns| {
        rows.checked_mul(columns)
            .ok_or(ShapeError::SizeOverflow { buffer })
    };
    for (buffer, expected, actual) in [
        (
            "state",
            elements("state", value_width, key_width)?,
            state.len(),
        ),
        ("query", key_width, token.query.len()),
        ("keys", elements("keys", rank, key_width)?, token.keys.len()),
        (
            "values",
            elements("values", rank, value_width)?,
            token.values.len(),
        ),
        ("beta", rank, token.beta.len()),
        ("readout", value_width, readout.len()),
    ] {
        if actual != expected {
            return Err(ShapeError::LengthMismatch {
                buffer,
                expected,
                actual,
            });
        }
    }

    for cell in state.iter_mut() {
        *cell *= token.decay;
    }
    for ((key, value), &beta) in token
        .keys
        .chunks_exact(key_width)
        .zip(token.values.chunks_exact(value_width))
        .zip(token.beta)
    {
        for (row, &target) in state.chunks_exact_mut(key_width).zip(value) {
            let innovation = beta * (target - dot(row, key));
            for (cell, &direction) in row.iter_mut().zip(key) {
                *cell += innovation * direction;
            }
        }
    }
    for (out, row) in readout.iter_mut().zip(state.chunks_exact(key_width)) {
        *out = token.read_scale * dot(row, token.query);
    }
    Ok(())
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .fold(0.0, |sum, (&a, &b)| sum + a * b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decays_once_then_applies_rank_three_in_order_before_readout() {
        let shape = HeadShape {
            key_width: 2,
            value_width: 1,
            rank: 3,
        };
        let mut state = [2.0, 4.0];
        let mut readout = [9.0];
        step_head(
            shape,
            &mut state,
            PreparedToken {
                query: &[0.6, -0.8],
                read_scale: 0.5,
                keys: &[1.0, 0.0, 0.6, 0.8, 1.0, 0.0],
                values: &[5.0, 5.4, 2.0],
                beta: &[0.5, 0.5, 0.25],
                decay: 0.5,
            },
            &mut readout,
        )
        .unwrap();

        // Hand calculation: decay leaves (1, 2), and the first rank moves x to 3.
        // The second rank predicts 3.4, so it adds one (0.6, 0.8). The last
        // rank moves x a quarter of the way from 3.6 to 2.0, giving (3.2, 2.8).
        // The scaled read then gives (1.92 - 2.24) / 2 = -0.16.
        assert!((state[0] - 3.2).abs() < 1e-6, "state: {state:?}");
        assert!((state[1] - 2.8).abs() < 1e-6, "state: {state:?}");
        assert!((readout[0] + 0.16).abs() < 1e-6, "readout: {readout:?}");
    }

    #[test]
    fn carries_rectangular_state_across_tokens() {
        let shape = HeadShape {
            key_width: 3,
            value_width: 2,
            rank: 3,
        };
        let mut state = [0.0; 6];
        let mut readout = [0.0; 2];
        step_head(
            shape,
            &mut state,
            PreparedToken {
                query: &[1.0, 0.0, 0.0],
                read_scale: 0.25,
                keys: &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                values: &[2.0, -4.0, 6.0, 8.0, 10.0, 12.0],
                beta: &[0.5, 0.5, 0.25],
                decay: 1.0,
            },
            &mut readout,
        )
        .unwrap();

        // The x column first becomes (1, -2), then moves a quarter of the way
        // to (10, 12). The y column gets half its values; z is untouched.
        assert_eq!(state, [3.25, 3.0, 0.0, 1.5, 4.0, 0.0]);
        assert_eq!(readout, [0.8125, 0.375]);

        step_head(
            shape,
            &mut state,
            PreparedToken {
                query: &[0.0, 0.0, -1.0],
                read_scale: 0.5,
                keys: &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                values: &[9.0, -2.0, 4.0, -8.0, -1.0, 5.0],
                beta: &[1.0, 0.5, 0.0],
                decay: 0.5,
            },
            &mut readout,
        )
        .unwrap();

        // The old x column is only halved; y is replaced and z moves halfway
        // toward its new values. The readout is -1/2 times the new z column.
        assert_eq!(state, [1.625, 9.0, 2.0, 0.75, -2.0, -4.0]);
        assert_eq!(readout, [-1.0, 2.0]);
    }

    #[test]
    fn rejects_values_packed_at_key_width_without_mutating_buffers() {
        let shape = HeadShape {
            key_width: 128,
            value_width: 64,
            rank: 3,
        };
        let mut state = [2.0; 64 * 128];
        let mut readout = [3.0; 64];
        assert_eq!(
            step_head(
                shape,
                &mut state,
                PreparedToken {
                    query: &[0.0; 128],
                    read_scale: 1.0,
                    keys: &[0.0; 3 * 128],
                    values: &[0.0; 3 * 128], // Wrong: values use width 64.
                    beta: &[0.5; 3],
                    decay: 0.5,
                },
                &mut readout
            ),
            Err(ShapeError::LengthMismatch {
                buffer: "values",
                expected: 3 * 64,
                actual: 3 * 128,
            })
        );
        assert_eq!(state, [2.0; 64 * 128]);
        assert_eq!(readout, [3.0; 64]);
    }

    #[test]
    fn rejects_zero_dimensions_and_overflow_before_touching_buffers() {
        let mut state = [2.0];
        let mut readout = [3.0];
        let token = PreparedToken {
            query: &[1.0],
            read_scale: 1.0,
            keys: &[1.0],
            values: &[1.0],
            beta: &[1.0],
            decay: 0.5,
        };
        assert_eq!(
            step_head(
                HeadShape {
                    key_width: 1,
                    value_width: 1,
                    rank: 0
                },
                &mut state,
                token,
                &mut readout
            ),
            Err(ShapeError::ZeroDimension { dimension: "rank" })
        );
        assert_eq!(
            step_head(
                HeadShape {
                    key_width: usize::MAX,
                    value_width: 2,
                    rank: 1
                },
                &mut state,
                token,
                &mut readout
            ),
            Err(ShapeError::SizeOverflow { buffer: "state" })
        );
        assert_eq!(state, [2.0]);
        assert_eq!(readout, [3.0]);
    }
}
