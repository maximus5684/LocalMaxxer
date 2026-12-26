//! Scalar one-token Nano Gated DeltaProduct layer, from projected GGUF rows.
//!
//! Follows llama.cpp's `llama_model_nemochonk::graph::build_gdp`; the recurrent
//! update uses the rectangular value-major state in `nemochonk_delta`.

use crate::nemochonk_delta::{step_head, HeadShape, PreparedToken, ShapeError};
use std::fmt;

const L2_EPSILON: f64 = 1e-6;

/// One token's raw projection results, before convolution or activation.
#[derive(Clone, Copy)]
pub struct ProjectedToken<'a> {
    /// Concatenated Q, K, V. Q is `[heads, key_width]`; K and V are
    /// `[rank, heads, key_width]` and `[rank, heads, value_width]` respectively.
    /// The last dimension is contiguous in each block.
    pub qkv: &'a [f32],
    /// `[heads]`, before adding `dt_bias` and softplus.
    pub alpha: &'a [f32],
    /// `[rank, heads]`, before sigmoid.
    pub beta: &'a [f32],
    /// `[heads, value_width]`, before SiLU.
    pub gate: &'a [f32],
}

/// Dequantized GGUF parameters of the same recurrent layer.
#[derive(Clone, Copy)]
pub struct GdpWeights<'a> {
    /// `[channels, taps]`, where `channels` is the length of `qkv`. Tap zero
    /// reads the oldest frame; tap `taps - 1` reads the current token.
    pub conv: &'a [f32],
    /// `[heads]`, the negative GGUF `ssm_a.weight` coefficients. Conversion
    /// from checkpoint A_log has already applied `-exp(A_log)`.
    pub ssm_a: &'a [f32],
    /// `[heads]`, added to the alpha projections.
    pub dt_bias: &'a [f32],
    /// `[heads, value_width]`, GGUF `ssm_norm.weight`.
    pub norm_scale: &'a [f32],
    /// Positive model RMS epsilon, used after gating. Q/K use the fixed
    /// GDN L2 epsilon of 1e-6. The released Nano has no decay clamp.
    pub rms_epsilon: f32,
}

#[derive(Debug, PartialEq, Eq)]
pub enum GdpError {
    Shape(ShapeError),
    InvalidRmsEpsilon,
    InvalidSsmA { head: usize },
    NonFinite { buffer: &'static str, index: usize },
    AllocationFailed { buffer: &'static str },
}

impl From<ShapeError> for GdpError {
    fn from(error: ShapeError) -> Self {
        Self::Shape(error)
    }
}

impl fmt::Display for GdpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(error) => error.fmt(f),
            Self::InvalidRmsEpsilon => write!(f, "GDP RMS epsilon must be finite and positive"),
            Self::InvalidSsmA { head } => write!(f, "GGUF ssm_a[{head}] must be negative"),
            Self::NonFinite { buffer, index } => write!(f, "{buffer}[{index}] must be finite"),
            Self::AllocationFailed { buffer } => write!(f, "could not allocate GDP {buffer}"),
        }
    }
}

impl std::error::Error for GdpError {}

/// Mutable state for a single session's single GDP layer. Use one instance per
/// layer and sequence, calling `step` in token order. A new instance has zero
/// convolution history and recurrent state. Scratch buffers are reused.
pub struct GdpState {
    heads: usize,
    shape: HeadShape,
    taps: usize,
    q_len: usize,
    k_len: usize,
    value_len: usize,
    conv_len: usize,
    state_per_head: usize,
    history: Vec<f32>,
    recurrent: Vec<f32>,
    mixed: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    betas: Vec<f32>,
}

impl GdpState {
    /// All dimensions must be nonzero. Nano uses `(24, 128, 64, 3, 4)`.
    pub fn new(
        heads: usize,
        key_width: usize,
        value_width: usize,
        rank: usize,
        taps: usize,
    ) -> Result<Self, GdpError> {
        for (dimension, size) in [
            ("heads", heads),
            ("key_width", key_width),
            ("value_width", value_width),
            ("rank", rank),
            ("taps", taps),
        ] {
            if size == 0 {
                return Err(ShapeError::ZeroDimension { dimension }.into());
            }
        }

        let q_len = elements("query", heads, key_width)?;
        let k_len = elements("keys", q_len, rank)?;
        let value_len = elements("readout", heads, value_width)?;
        let v_len = elements("values", value_len, rank)?;
        let channels = q_len
            .checked_add(k_len)
            .and_then(|len| len.checked_add(v_len))
            .ok_or(ShapeError::SizeOverflow { buffer: "qkv" })?;
        let conv_len = elements("conv", channels, taps)?;
        let state_per_head = elements("state per head", value_width, key_width)?;
        let state_len = elements("state", heads, state_per_head)?;

        Ok(Self {
            heads,
            shape: HeadShape {
                key_width,
                value_width,
                rank,
            },
            taps,
            q_len,
            k_len,
            value_len,
            conv_len,
            state_per_head,
            history: zeroed("history", channels * (taps - 1))?,
            recurrent: zeroed("state", state_len)?,
            mixed: zeroed("mixed", channels)?,
            keys: zeroed("head keys", k_len / heads)?,
            values: zeroed("head values", v_len / heads)?,
            betas: zeroed("head beta", rank)?,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.history.fill(0.0);
        self.recurrent.fill(0.0);
    }

    /// Advance one token, overwriting `out` (`heads * value_width` contiguous
    /// head-major values ready for `wo`). Every input slice must have its exact
    /// documented length and finite elements. Buffer and parameter errors are
    /// detected before changing history, recurrent state or output.
    pub fn step(
        &mut self,
        token: ProjectedToken<'_>,
        weights: GdpWeights<'_>,
        out: &mut [f32],
    ) -> Result<(), GdpError> {
        let HeadShape {
            key_width,
            value_width,
            rank,
        } = self.shape;
        validate_len("out", self.value_len, out.len())?;
        for (name, expected, slice) in [
            ("qkv", self.mixed.len(), token.qkv),
            ("alpha", self.heads, token.alpha),
            ("beta", self.heads * rank, token.beta),
            ("gate", self.value_len, token.gate),
            ("conv", self.conv_len, weights.conv),
            ("ssm_a", self.heads, weights.ssm_a),
            ("dt_bias", self.heads, weights.dt_bias),
            ("norm_scale", self.value_len, weights.norm_scale),
        ] {
            validate_len(name, expected, slice.len())?;
            if let Some(index) = slice.iter().position(|x| !x.is_finite()) {
                return Err(GdpError::NonFinite {
                    buffer: name,
                    index,
                });
            }
        }
        if !weights.rms_epsilon.is_finite() || weights.rms_epsilon <= 0.0 {
            return Err(GdpError::InvalidRmsEpsilon);
        }
        if let Some(head) = weights.ssm_a.iter().position(|&a| a >= 0.0) {
            return Err(GdpError::InvalidSsmA { head });
        }

        let past_taps = self.taps - 1;
        for (c, mixed) in self.mixed.iter_mut().enumerate() {
            let kernel = &weights.conv[c * self.taps..(c + 1) * self.taps];
            let past = &self.history[c * past_taps..(c + 1) * past_taps];
            let sum = past
                .iter()
                .zip(kernel)
                .fold(0.0, |sum, (&x, &w)| sum + x * w)
                + token.qkv[c] * kernel[past_taps];
            if !sum.is_finite() {
                return Err(GdpError::NonFinite {
                    buffer: "convolution",
                    index: c,
                });
            }
            *mixed = silu(sum);
        }
        if past_taps != 0 {
            for (past, &current) in self.history.chunks_exact_mut(past_taps).zip(token.qkv) {
                past.copy_within(1.., 0);
                past[past_taps - 1] = current;
            }
        }

        let (q, rest) = self.mixed.split_at_mut(self.q_len);
        let (k, v) = rest.split_at_mut(self.k_len);
        for row in q
            .chunks_exact_mut(key_width)
            .chain(k.chunks_exact_mut(key_width))
        {
            l2_normalize(row);
        }

        // The reference pads V to the key width for its square recurrent
        // kernel. Its attention read scale is therefore based on key_width.
        let read_scale = (key_width as f32).sqrt().recip();
        for head in 0..self.heads {
            for r in 0..rank {
                let i = r * self.heads + head;
                self.keys[r * key_width..(r + 1) * key_width]
                    .copy_from_slice(&k[i * key_width..(i + 1) * key_width]);
                self.values[r * value_width..(r + 1) * value_width]
                    .copy_from_slice(&v[i * value_width..(i + 1) * value_width]);
                self.betas[r] = sigmoid(token.beta[i]);
            }
            let decay =
                (softplus(token.alpha[head] + weights.dt_bias[head]) * weights.ssm_a[head]).exp();
            let head_out = &mut out[head * value_width..(head + 1) * value_width];
            step_head(
                self.shape,
                &mut self.recurrent[head * self.state_per_head..(head + 1) * self.state_per_head],
                PreparedToken {
                    query: &q[head * key_width..(head + 1) * key_width],
                    read_scale,
                    keys: &self.keys,
                    values: &self.values,
                    beta: &self.betas,
                    decay,
                },
                head_out,
            )?;

            let offset = head * value_width;
            let gate = &token.gate[offset..offset + value_width];
            let norm = &weights.norm_scale[offset..offset + value_width];
            for (value, &g) in head_out.iter_mut().zip(gate) {
                *value *= silu(g);
            }
            let sum_sq = squared_norm(head_out);
            let inverse_rms = (sum_sq / value_width as f64 + f64::from(weights.rms_epsilon))
                .sqrt()
                .recip() as f32;
            for (value, &scale) in head_out.iter_mut().zip(norm) {
                *value *= inverse_rms;
                *value *= scale;
            }
        }
        Ok(())
    }
}

fn elements(buffer: &'static str, rows: usize, columns: usize) -> Result<usize, ShapeError> {
    rows.checked_mul(columns)
        .filter(|&len| len <= isize::MAX as usize / std::mem::size_of::<f32>())
        .ok_or(ShapeError::SizeOverflow { buffer })
}

fn zeroed(buffer: &'static str, len: usize) -> Result<Vec<f32>, GdpError> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| GdpError::AllocationFailed { buffer })?;
    data.resize(len, 0.0);
    Ok(data)
}

fn validate_len(buffer: &'static str, expected: usize, actual: usize) -> Result<(), ShapeError> {
    if expected != actual {
        return Err(ShapeError::LengthMismatch {
            buffer,
            expected,
            actual,
        });
    }
    Ok(())
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let exp = x.exp();
        exp / (1.0 + exp)
    }
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn squared_norm(row: &[f32]) -> f64 {
    row.iter().map(|&x| f64::from(x).powi(2)).sum()
}

fn l2_normalize(row: &mut [f32]) {
    // build_gdn_l2_norm is RMS(eps / width) scaled by 1/sqrt(width),
    // equivalent to dividing by sqrt(sum(x^2) + eps), including near zero.
    let inv = (squared_norm(row) + L2_EPSILON).sqrt().recip() as f32;
    for x in row {
        *x *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f32, expected: f64) {
        assert!(
            (f64::from(actual) - expected).abs() < 2e-5,
            "got {actual}, expected {expected}"
        );
    }

    fn ref_silu(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    #[test]
    fn l2_epsilon_is_added_to_the_squared_norm() {
        let mut row = [0.0003, -0.0004];
        l2_normalize(&mut row);
        let denominator = (0.0003_f64.powi(2) + 0.0004_f64.powi(2) + 1e-6).sqrt();
        close(row[0], 0.0003 / denominator);
        close(row[1], -0.0004 / denominator);
        let mut zero = [0.0; 2];
        l2_normalize(&mut zero);
        assert_eq!(zero, [0.0; 2]);
    }

    #[test]
    fn convolution_carries_raw_history_in_oldest_to_current_tap_order() {
        let mut session = GdpState::new(1, 2, 1, 3, 4).unwrap();
        let mut qkv = [0.0; 11];
        let mut conv = [0.0; 44];
        // First V channel is after Q (2) and K (3*2).
        conv[32..36].copy_from_slice(&[1.0, 2.0, 4.0, 8.0]);
        let weights = GdpWeights {
            conv: &conv,
            ssm_a: &[-1.0],
            dt_bias: &[0.0],
            norm_scale: &[1.0],
            rms_epsilon: 1e-5,
        };
        let mut out = [0.0];
        for (value, convolution) in [
            (1.0, 8.0),
            (2.0, 20.0),
            (3.0, 34.0),
            (4.0, 49.0),
            (0.0, 24.0),
        ] {
            qkv[8] = value;
            session
                .step(
                    ProjectedToken {
                        qkv: &qkv,
                        alpha: &[0.0],
                        beta: &[0.0; 3],
                        gate: &[0.0],
                    },
                    weights,
                    &mut out,
                )
                .unwrap();
            close(session.mixed[8], ref_silu(convolution));
        }
    }

    #[test]
    fn rectangular_rank_three_sequence_matches_independent_scalar_reference() {
        const H: usize = 2;
        const D: usize = 3;
        const V: usize = 2;
        const R: usize = 3;
        const TAPS: usize = 4;
        const Q: usize = H * D;
        const K: usize = R * H * D;
        const CHANNELS: usize = Q + K + R * H * V;
        const EPS: f32 = 0.03;
        let mut session = GdpState::new(H, D, V, R, TAPS).unwrap();
        let conv: [f32; CHANNELS * TAPS] =
            std::array::from_fn(|i| ((i * 7 % 19) as f32 - 9.0) / 11.0);
        let a = [-0.75, -1.3];
        let dt = [0.15, -0.2];
        let norm = [1.2, -0.7, 0.6, 1.7];
        let weights = GdpWeights {
            conv: &conv,
            ssm_a: &a,
            dt_bias: &dt,
            norm_scale: &norm,
            rms_epsilon: EPS,
        };
        let frames: [[f32; CHANNELS]; 6] = std::array::from_fn(|t| {
            std::array::from_fn(|c| {
                let x = ((t * 13 + c * 7) % 23) as f32 / 8.0 - 1.3;
                // Exercise the additive L2 epsilon on very small Q and K.
                if t == 0 && c < Q + K {
                    x * 0.0001
                } else {
                    x
                }
            })
        });
        let mut state = [[[0.0_f64; D]; V]; H];
        let mut out = [0.0; H * V];
        let mut gate_order_distinguished = false;
        for t in 0..frames.len() {
            let alpha = [t as f32 * 0.14 - 0.3, 0.6 - t as f32 * 0.25];
            let beta = [0.2, -0.5, 0.9, 1.2, -0.3, 0.4];
            let gate = [0.5, -1.1, 1.3, 0.2 - 0.3 * t as f32];
            session
                .step(
                    ProjectedToken {
                        qkv: &frames[t],
                        alpha: &alpha,
                        beta: &beta,
                        gate: &gate,
                    },
                    weights,
                    &mut out,
                )
                .unwrap();

            // Independently convolve the entire sequence prefix, rather than using a cache.
            let mixed: [f64; CHANNELS] = std::array::from_fn(|c| {
                let mut sum = 0.0;
                for tap in 0..TAPS {
                    if let Some(past) = (t + tap + 1).checked_sub(TAPS) {
                        sum += f64::from(frames[past][c]) * f64::from(conv[c * TAPS + tap]);
                    }
                }
                ref_silu(sum)
            });
            let normalized = |offset: usize| -> [f64; D] {
                let ss: f64 = mixed[offset..offset + D].iter().map(|x| x * x).sum();
                std::array::from_fn(|i| mixed[offset + i] / (ss + 1e-6).sqrt())
            };
            for h in 0..H {
                let query = normalized(h * D);
                let decay =
                    ((1.0 + f64::from(alpha[h] + dt[h]).exp()).ln() * f64::from(a[h])).exp();
                for row in &mut state[h] {
                    for element in row {
                        *element *= decay;
                    }
                }
                for r in 0..R {
                    let key = normalized(Q + (r * H + h) * D);
                    let b = 1.0 / (1.0 + (-f64::from(beta[r * H + h])).exp());
                    for v in 0..V {
                        let value = mixed[Q + K + (r * H + h) * V + v];
                        let predicted: f64 = (0..D).map(|d| state[h][v][d] * key[d]).sum();
                        for d in 0..D {
                            state[h][v][d] += b * (value - predicted) * key[d];
                        }
                    }
                }
                let read: [f64; V] = std::array::from_fn(|v| {
                    (0..D).map(|d| state[h][v][d] * query[d]).sum::<f64>() / (D as f64).sqrt()
                });
                let gated: [f64; V] =
                    std::array::from_fn(|v| read[v] * ref_silu(f64::from(gate[h * V + v])));
                let rms =
                    (gated.iter().map(|x| x * x).sum::<f64>() / V as f64 + f64::from(EPS)).sqrt();
                let ungated_rms =
                    (read.iter().map(|x| x * x).sum::<f64>() / V as f64 + f64::from(EPS)).sqrt();
                for v in 0..V {
                    let expected = gated[v] / rms * f64::from(norm[h * V + v]);
                    close(out[h * V + v], expected);
                    let wrong_order = gated[v] / ungated_rms * f64::from(norm[h * V + v]);
                    gate_order_distinguished |= (expected - wrong_order).abs() > 0.001;
                    for d in 0..D {
                        close(session.recurrent[(h * V + v) * D + d], state[h][v][d]);
                    }
                }
            }
        }
        assert!(
            gate_order_distinguished,
            "golden case must distinguish gate placement"
        );
    }

    #[test]
    fn rejects_wrong_buffer_lengths_without_advancing_session() {
        let mut session = GdpState::new(2, 2, 1, 3, 4).unwrap();
        // Q=4, K=12, V=6; two heads of one value each.
        let token = ProjectedToken {
            qkv: &[0.5; 22],
            alpha: &[0.0; 2],
            beta: &[0.0; 6],
            gate: &[1.0; 2],
        };
        let weights = GdpWeights {
            conv: &[0.5; 88],
            ssm_a: &[-1.0; 2],
            dt_bias: &[0.0; 2],
            norm_scale: &[1.0; 2],
            rms_epsilon: 1e-5,
        };
        let mut out = [0.0; 2];
        session.step(token, weights, &mut out).unwrap();
        let history = session.history.clone();
        let recurrent = session.recurrent.clone();
        out = [5.0; 2];

        for (name, expected, actual, bad_token, bad_weights) in [
            (
                "qkv",
                22,
                21,
                ProjectedToken {
                    qkv: &[0.0; 21],
                    ..token
                },
                weights,
            ),
            (
                "alpha",
                2,
                3,
                ProjectedToken {
                    alpha: &[0.0; 3],
                    ..token
                },
                weights,
            ),
            (
                "beta",
                6,
                2,
                ProjectedToken {
                    beta: &[0.0; 2],
                    ..token
                },
                weights,
            ),
            (
                "gate",
                2,
                1,
                ProjectedToken {
                    gate: &[0.0; 1],
                    ..token
                },
                weights,
            ),
            (
                "conv",
                88,
                87,
                token,
                GdpWeights {
                    conv: &[0.0; 87],
                    ..weights
                },
            ),
            (
                "ssm_a",
                2,
                1,
                token,
                GdpWeights {
                    ssm_a: &[-1.0; 1],
                    ..weights
                },
            ),
            (
                "dt_bias",
                2,
                1,
                token,
                GdpWeights {
                    dt_bias: &[0.0; 1],
                    ..weights
                },
            ),
            (
                "norm_scale",
                2,
                1,
                token,
                GdpWeights {
                    norm_scale: &[1.0; 1],
                    ..weights
                },
            ),
        ] {
            assert_eq!(
                session.step(bad_token, bad_weights, &mut out),
                Err(ShapeError::LengthMismatch {
                    buffer: name,
                    expected,
                    actual,
                }
                .into())
            );
            assert_eq!(session.history, history);
            assert_eq!(session.recurrent, recurrent);
            assert_eq!(out, [5.0; 2]);
        }
        let mut wrong_out = [5.0; 3];
        assert_eq!(
            session.step(token, weights, &mut wrong_out),
            Err(ShapeError::LengthMismatch {
                buffer: "out",
                expected: 2,
                actual: 3,
            }
            .into())
        );
        assert_eq!(session.history, history);
        assert_eq!(session.recurrent, recurrent);
        assert_eq!(wrong_out, [5.0; 3]);

        // A retry is exactly the second valid step of an independent session.
        let mut fresh = GdpState::new(2, 2, 1, 3, 4).unwrap();
        let mut expected = [0.0; 2];
        fresh.step(token, weights, &mut expected).unwrap();
        fresh.step(token, weights, &mut expected).unwrap();
        session.step(token, weights, &mut out).unwrap();
        assert_eq!(out, expected);
        assert_eq!(session.history, fresh.history);
        assert_eq!(session.recurrent, fresh.recurrent);
    }

    #[test]
    fn single_tap_rejects_invalid_parameters_and_nonfinite_values() {
        let mut session = GdpState::new(1, 1, 1, 1, 1).unwrap();
        let token = ProjectedToken {
            qkv: &[1.0, 2.0, 3.0],
            alpha: &[100.0],
            beta: &[100.0],
            gate: &[1.0],
        };
        let weights = GdpWeights {
            conv: &[1.0; 3],
            ssm_a: &[-1.0],
            dt_bias: &[0.0],
            norm_scale: &[1.0],
            rms_epsilon: 1e-5,
        };
        let mut out = [0.0];
        session.step(token, weights, &mut out).unwrap();
        assert!(out[0].is_finite() && out[0] > 0.0);
        let recurrent = session.recurrent.clone();
        out = [7.0];
        assert_eq!(
            session.step(
                token,
                GdpWeights {
                    ssm_a: &[1.0],
                    ..weights
                },
                &mut out
            ),
            Err(GdpError::InvalidSsmA { head: 0 })
        );
        assert_eq!(
            session.step(
                token,
                GdpWeights {
                    rms_epsilon: f32::NAN,
                    ..weights
                },
                &mut out
            ),
            Err(GdpError::InvalidRmsEpsilon)
        );
        assert_eq!(
            session.step(
                ProjectedToken {
                    beta: &[f32::INFINITY],
                    ..token
                },
                weights,
                &mut out
            ),
            Err(GdpError::NonFinite {
                buffer: "beta",
                index: 0
            })
        );
        assert_eq!(
            session.step(
                ProjectedToken {
                    qkv: &[1.0, f32::MAX, 3.0],
                    ..token
                },
                GdpWeights {
                    conv: &[1.0, 2.0, 1.0],
                    ..weights
                },
                &mut out
            ),
            Err(GdpError::NonFinite {
                buffer: "convolution",
                index: 1
            })
        );
        assert_eq!(session.recurrent, recurrent);
        assert_eq!(out, [7.0]);
        assert!(session.history.is_empty());
    }

    #[test]
    fn rejects_zero_dimensions_and_element_count_overflow() {
        for (dims, dimension) in [
            ([0, 1, 1, 1, 1], "heads"),
            ([1, 0, 1, 1, 1], "key_width"),
            ([1, 1, 0, 1, 1], "value_width"),
            ([1, 1, 1, 0, 1], "rank"),
            ([1, 1, 1, 1, 0], "taps"),
        ] {
            let [heads, key, value, rank, taps] = dims;
            assert!(
                matches!(GdpState::new(heads, key, value, rank, taps), Err(GdpError::Shape(ShapeError::ZeroDimension { dimension: actual })) if actual == dimension)
            );
        }
        assert!(matches!(
            GdpState::new(1, usize::MAX, 1, 1, 1),
            Err(GdpError::Shape(ShapeError::SizeOverflow { .. }))
        ));
        assert!(matches!(
            GdpState::new(1, 1, 1, 1, usize::MAX),
            Err(GdpError::Shape(ShapeError::SizeOverflow { .. }))
        ));
    }
}
