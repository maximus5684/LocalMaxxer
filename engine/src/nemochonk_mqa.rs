//! Single-token CPU NemoChonk MQA for one layer and one sequence.
//!
//! Follows `build_mqa` and `build_indexer_top_k` in the pinned llama.cpp
//! NemoChonk graph. The input is the block's already RMS-normalized read.
//! The indexer has its own centered affine norms and shared key cache. The
//! actual attention has one shared K/V pair per token for all query heads.
//! Both paths use position-independent projections, as in that graph.

use crate::nemochonk_attention::{indexed_attention, AttentionShape, PreparedAttention};
use crate::nemochonk_weights::{CpuMatVec, MatVec, WeightStore};

/// The flat F32 caches for an MQA layer in a single session. A successful
/// step advances the implicit position by one; reset starts a new sequence.
pub struct MqaCache {
    layer: usize,
    shape: AttentionShape,
    input_width: usize,
    capacity: usize,
    epsilon: f32,
    index_keys: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl MqaCache {
    /// `epsilon` is the indexer's centered layer-normalization epsilon
    /// (`attention.layer_norm_epsilon`), and `capacity` is in tokens.
    /// Cache storage grows as tokens are admitted, up to the context limit.
    pub fn new(
        layer: usize,
        shape: AttentionShape,
        input_width: usize,
        capacity: usize,
        epsilon: f32,
    ) -> Result<Self, String> {
        for (name, size) in [
            ("input_width", input_width),
            ("capacity", capacity),
            ("index_heads", shape.index_heads),
            ("index_width", shape.index_width),
            ("query_heads", shape.query_heads),
            ("head_width", shape.head_width),
            ("top_k", shape.top_k),
        ] {
            if size == 0 {
                return Err(format!("MQA {name} must be nonzero"));
            }
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err("invalid MQA index layer norm epsilon".into());
        }
        for (rows, columns) in [
            (1, input_width),
            (shape.index_heads, shape.index_width),
            (shape.query_heads, shape.head_width),
            (capacity, shape.index_width),
            (capacity, shape.head_width),
        ] {
            if rows
                .checked_mul(columns)
                .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
                .is_none()
            {
                return Err("MQA buffer size overflow".into());
            }
        }
        Ok(Self {
            layer,
            shape,
            input_width,
            capacity,
            epsilon,
            index_keys: Vec::new(),
            keys: Vec::new(),
            values: Vec::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.index_keys.len() / self.shape.index_width
    }

    pub fn reset(&mut self) {
        self.index_keys.clear();
        self.keys.clear();
        self.values.clear();
    }

    /// Project the normalized block input, attend to the admitted prefix
    /// including this token, then apply `attn_output.weight`. A returned error
    /// leaves the previously admitted tokens intact. The session must supply
    /// the same model weights and successive inputs for this layer.
    pub fn step(&mut self, weights: &WeightStore, input: &[f32]) -> Result<Vec<f32>, String> {
        self.step_with_backend(weights, &mut CpuMatVec, input)
    }

    pub fn step_with_backend(
        &mut self,
        weights: &WeightStore,
        backend: &mut impl MatVec,
        input: &[f32],
    ) -> Result<Vec<f32>, String> {
        let position = self.len();
        if position >= self.capacity {
            return Err(format!(
                "blk.{}: MQA cache is full ({})",
                self.layer, self.capacity
            ));
        }
        if input.len() != self.input_width {
            return Err(format!("blk.{}: MQA input width mismatch", self.layer));
        }
        check_finite("MQA input", input)?;
        let shape = self.shape;
        let prefix = format!("blk.{}", self.layer);
        let query = project(
            weights,
            backend,
            &format!("{prefix}.attn_q.weight"),
            input,
            shape.query_heads * shape.head_width,
        )?;
        let key = project(
            weights,
            backend,
            &format!("{prefix}.attn_k.weight"),
            input,
            shape.head_width,
        )?;
        let value = project(
            weights,
            backend,
            &format!("{prefix}.attn_v.weight"),
            input,
            shape.head_width,
        )?;

        let index_key = project(
            weights,
            backend,
            &format!("{prefix}.indexer.attn_k.weight"),
            input,
            shape.index_width,
        )?;
        let index_key = normalize(
            weights,
            &format!("{prefix}.indexer.k_norm"),
            &index_key,
            self.epsilon,
        )?;

        // The reference graph always writes the index key. It skips the
        // index query and score weights while the causal prefix fits in top-k.
        // The prepared-attention API still requires correctly sized buffers.
        let index_query_width = shape.index_heads * shape.index_width;
        let (index_query, index_head_weights) = if position + 1 > shape.top_k {
            let normalized = normalize(
                weights,
                &format!("{prefix}.indexer.q_norm"),
                input,
                self.epsilon,
            )?;
            let query = project(
                weights,
                backend,
                &format!("{prefix}.indexer.attn_q_b.weight"),
                &normalized,
                index_query_width,
            )?;
            let mut head_weights = project(
                weights,
                backend,
                &format!("{prefix}.indexer.proj.weight"),
                input,
                shape.index_heads,
            )?;
            let scale = (index_query_width as f32).sqrt().recip();
            for weight in &mut head_weights {
                *weight *= scale;
            }
            (query, head_weights)
        } else {
            (zeros(index_query_width)?, zeros(shape.index_heads)?)
        };

        // Reserve all three rows before changing their lengths. The attention
        // and output projection can still fail, so roll back the provisional
        // append on error without copying the old context.
        for (cache, row) in [
            (&mut self.index_keys, &index_key),
            (&mut self.keys, &key),
            (&mut self.values, &value),
        ] {
            cache
                .try_reserve(row.len())
                .map_err(|e| format!("MQA cache allocation: {e}"))?;
        }
        self.index_keys.extend_from_slice(&index_key);
        self.keys.extend_from_slice(&key);
        self.values.extend_from_slice(&value);

        let result = indexed_attention(
            shape,
            PreparedAttention {
                context_len: position + 1,
                query_position: position,
                index_query: &index_query,
                index_keys: &self.index_keys,
                index_head_weights: &index_head_weights,
                query: &query,
                keys: &self.keys,
                values: &self.values,
            },
        )
        .map_err(|e| format!("{prefix}: MQA attention: {e}"))
        .and_then(|attention| {
            project(
                weights,
                backend,
                &format!("{prefix}.attn_output.weight"),
                &attention.values,
                self.input_width,
            )
        });
        if result.is_err() {
            self.index_keys.truncate(position * shape.index_width);
            self.keys.truncate(position * shape.head_width);
            self.values.truncate(position * shape.head_width);
        }
        result
    }
}

fn zeros(width: usize) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(width)
        .map_err(|e| format!("MQA scratch allocation: {e}"))?;
    out.resize(width, 0.0);
    Ok(out)
}

fn check_finite(name: &str, values: &[f32]) -> Result<(), String> {
    if let Some(i) = values.iter().position(|value| !value.is_finite()) {
        return Err(format!("{name}: non-finite value at {i}"));
    }
    Ok(())
}

fn project(
    weights: &WeightStore,
    backend: &mut impl MatVec,
    name: &str,
    input: &[f32],
    width: usize,
) -> Result<Vec<f32>, String> {
    let mut out = zeros(width)?;
    backend.mul(&weights.tensor(name)?, 0, input, &mut out)?;
    check_finite(name, &out)?;
    Ok(out)
}

fn normalize(
    weights: &WeightStore,
    name: &str,
    input: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>, String> {
    let mut weight = zeros(input.len())?;
    let mut bias = zeros(input.len())?;
    weights
        .tensor(&format!("{name}.weight"))?
        .row_into(0, 0, &mut weight)?;
    weights
        .tensor(&format!("{name}.bias"))?
        .row_into(0, 0, &mut bias)?;
    layer_norm(input, &weight, &bias, epsilon).map_err(|e| format!("{name}: {e}"))
}

/// Center by the mean, divide by the population standard deviation with
/// epsilon inside its square root, then apply per-channel weight and bias.
fn layer_norm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>, String> {
    if input.is_empty() || input.len() != weight.len() || input.len() != bias.len() {
        return Err("layer norm width mismatch".into());
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("invalid layer norm epsilon".into());
    }
    check_finite("layer norm input", input)?;
    check_finite("layer norm weight", weight)?;
    check_finite("layer norm bias", bias)?;
    let width = input.len() as f64;
    let mean = input.iter().map(|&v| f64::from(v)).sum::<f64>() / width;
    let variance = input
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / width;
    let scale = (variance + f64::from(epsilon)).sqrt().recip();
    let mut out = zeros(input.len())?;
    for (((dst, &x), &w), &b) in out.iter_mut().zip(input).zip(weight).zip(bias) {
        *dst = (((f64::from(x) - mean) * scale) * f64::from(w) + f64::from(b)) as f32;
    }
    check_finite("layer norm output", &out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const SHAPE: AttentionShape = AttentionShape {
        index_heads: 2,
        index_width: 2,
        query_heads: 2,
        head_width: 2,
        top_k: 2,
    };
    const EPSILON: f32 = 1.0 / 3.0;
    const FIRST: [f32; 3] = [1.0, 3.0, 2.0];
    const SECOND: [f32; 3] = [3.0, 1.0, 2.0];
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Fixture(PathBuf);

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn fixture(bad_output: bool) -> Fixture {
        // GGUF dimensions are [columns, rows], with one contiguous row per
        // destination component. Use a nonzero block number and distinct maps.
        let tensors: &[(&str, &[u64], &[f32])] = &[
            (
                "attn_q.weight",
                &[3, 4],
                &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            ),
            ("attn_k.weight", &[3, 2], &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            ("attn_v.weight", &[3, 2], &[0.0, 1.0, 0.0, 2.0, 0.0, 0.0]),
            (
                "attn_output.weight",
                &[4, 3],
                &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ),
            (
                "indexer.attn_k.weight",
                &[3, 2],
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ),
            ("indexer.k_norm.weight", &[2], &[2.0, 1.0]),
            ("indexer.k_norm.bias", &[2], &[-0.25, 0.25]),
            ("indexer.q_norm.weight", &[3], &[2.0, 3.0, 1.0]),
            ("indexer.q_norm.bias", &[3], &[1.0, -1.0, 1.0]),
            (
                "indexer.attn_q_b.weight",
                &[3, 4],
                &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ),
            (
                "indexer.proj.weight",
                &[3, 2],
                &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ),
        ];
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend((tensors.len() as u64).to_le_bytes());
        bytes.extend(0_u64.to_le_bytes());
        let mut data = Vec::new();
        for &(suffix, dims, values) in tensors {
            let name = format!("blk.7.{suffix}");
            bytes.extend((name.len() as u64).to_le_bytes());
            bytes.extend(name.as_bytes());
            bytes.extend((dims.len() as u32).to_le_bytes());
            for &dim in dims {
                bytes.extend(dim.to_le_bytes());
            }
            bytes.extend(0_u32.to_le_bytes()); // F32
            data.resize(data.len().div_ceil(32) * 32, 0);
            bytes.extend((data.len() as u64).to_le_bytes());
            assert_eq!(dims.iter().product::<u64>() as usize, values.len());
            for &value in values {
                let value = if bad_output && suffix == "attn_output.weight" {
                    f32::NAN
                } else {
                    value
                };
                data.extend(value.to_le_bytes());
            }
        }
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        bytes.extend(data);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("lmx-nemochonk-mqa-{}-{n}.gguf", std::process::id()));
        std::fs::File::create_new(&path)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        Fixture(path)
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!(
                (a - b).abs() < 1e-5,
                "actual {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn centered_layer_norm_uses_population_variance_weight_and_bias() {
        // Mean 4, variance 8/3, denominator sqrt(8/3 + 4/3) = 2.
        let out = layer_norm(
            &[2.0, 4.0, 6.0],
            &[3.0, 2.0, 4.0],
            &[1.0, -1.0, 2.0],
            4.0 / 3.0,
        )
        .unwrap();
        assert_close(&out, &[-2.0, -1.0, 6.0]);
        let out = layer_norm(&[7.0; 3], &[3.0, 2.0, 4.0], &[1.0, -1.0, 2.0], EPSILON).unwrap();
        assert_close(&out, &[1.0, -1.0, 2.0]);
        assert!(layer_norm(&[1.0], &[1.0], &[0.0], 0.0).is_err());
        assert!(layer_norm(&[1.0], &[1.0], &[], EPSILON).is_err());
    }

    #[test]
    fn projects_distinct_queries_and_shared_cache_then_output_matrix() {
        let file = fixture(false);
        let weights = WeightStore::open(&file.0).unwrap();
        let mut cache = MqaCache::new(7, SHAPE, 3, 2, EPSILON).unwrap();
        assert_eq!(cache.len(), 0);
        assert_close(&cache.step(&weights, &FIRST).unwrap(), &[5.0, 2.0, 3.0]);
        // Actual head 0 favors the first key with logit difference 6/sqrt(2).
        // Head 1 sees equal logits, so the output mixes two different readouts.
        let p = 1.0 / (1.0 + (-6.0_f32 / 2.0_f32.sqrt()).exp());
        assert_close(
            &cache.step(&weights, &SECOND).unwrap(),
            &[5.0 + 2.0 * p, 6.0 - 4.0 * p, 2.0],
        );
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.keys, [3.0, 2.0, 1.0, 2.0]);
        assert_eq!(cache.values, [3.0, 2.0, 1.0, 6.0]);
        let a = 3.0_f32.sqrt() / 2.0;
        assert_close(
            &cache.index_keys,
            &[-2.0 * a - 0.25, a + 0.25, 2.0 * a - 0.25, -a + 0.25],
        );
        assert!(cache.step(&weights, &SECOND).is_err());
        assert_eq!(cache.len(), 2);
        cache.reset();
        assert_eq!(cache.len(), 0);
        assert!(cache.keys.is_empty() && cache.values.is_empty() && cache.index_keys.is_empty());
        assert_close(&cache.step(&weights, &SECOND).unwrap(), &[7.0, 6.0, 1.0]);
    }

    #[test]
    fn sparse_indexer_uses_centered_affine_q_and_raw_input_head_projection() {
        let file = fixture(false);
        let weights = WeightStore::open(&file.0).unwrap();
        let mut cache =
            MqaCache::new(7, AttentionShape { top_k: 1, ..SHAPE }, 3, 3, EPSILON).unwrap();
        cache.step(&weights, &FIRST).unwrap();
        // SECOND's affine-normalized index Q is [3,-4,1], projected to
        // heads [3,1] and [-4,1]. Raw head scales are [3,2]/sqrt(4).
        // First index key gives a positive dot only for head 1; second key
        // gives a positive dot only for head 0. The first score wins.
        // Omitting Q normalization or projecting scales from normalized Q
        // instead would select the second row, whose V differs.
        assert_close(&cache.step(&weights, &SECOND).unwrap(), &[5.0, 2.0, 3.0]);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn failed_output_projection_rolls_back_every_cached_row_and_can_retry() {
        let good_file = fixture(false);
        let bad_file = fixture(true);
        let good = WeightStore::open(&good_file.0).unwrap();
        let bad = WeightStore::open(&bad_file.0).unwrap();
        let mut cache = MqaCache::new(7, SHAPE, 3, 2, EPSILON).unwrap();
        cache.step(&good, &FIRST).unwrap();
        let previous = (
            cache.keys.clone(),
            cache.values.clone(),
            cache.index_keys.clone(),
        );
        let error = cache.step(&bad, &SECOND).unwrap_err();
        assert!(error.contains("attn_output.weight"), "{error}");
        assert_eq!(cache.len(), 1);
        assert_eq!(
            (&cache.keys, &cache.values, &cache.index_keys),
            (&previous.0, &previous.1, &previous.2)
        );
        assert!(cache.step(&good, &[f32::NAN, 1.0, 2.0]).is_err());
        assert!(cache.step(&good, &[1.0, 2.0]).is_err());
        assert_eq!(cache.len(), 1);
        let p = 1.0 / (1.0 + (-6.0_f32 / 2.0_f32.sqrt()).exp());
        assert_close(
            &cache.step(&good, &SECOND).unwrap(),
            &[5.0 + 2.0 * p, 6.0 - 4.0 * p, 2.0],
        );
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn rejects_invalid_cache_configuration() {
        assert!(MqaCache::new(7, SHAPE, 3, 0, EPSILON).is_err());
        assert!(MqaCache::new(7, SHAPE, 0, 2, EPSILON).is_err());
        assert!(MqaCache::new(7, SHAPE, 3, 2, f32::NAN).is_err());
        assert!(MqaCache::new(7, AttentionShape { top_k: 0, ..SHAPE }, 3, 2, EPSILON).is_err());
        assert!(MqaCache::new(
            7,
            AttentionShape {
                query_heads: usize::MAX,
                ..SHAPE
            },
            3,
            2,
            EPSILON
        )
        .is_err());
        assert!(MqaCache::new(7, SHAPE, 3, usize::MAX, EPSILON).is_err());
    }
}
