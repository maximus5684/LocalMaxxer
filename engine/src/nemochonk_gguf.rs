//! NemoChonk text-trunk topology and weight-directory admission.
//!
//! `Topology::from_metadata` is also useful for inspecting a header, including
//! an incomplete download. `TextTrunk::admit` is the weight admission boundary.
//! It requires a complete `gguf::Model` and checks every weight against the
//! physical-block topology. The admitted references retain their owning shard.
//!
//! This schema follows the pinned llama.cpp NemoChonk converter/loader and
//! Nano Q2_K directory. Its routing is normalized sigmoid with score-space
//! bias, its FFN activation is squared ReLU with a tanh clamp of 16, and its
//! SDSA attention is MQA without RoPE. MTP/draft, projector/vision, logit-space
//! bias, unnormalized routing, grouped experts, and decay clamps are outside
//! this initial text-trunk admission. Directory admission does not establish
//! executable inference support or inspect tensor values.

use crate::gguf::{Gguf, Model, TensorInfo, Value};
use std::collections::{HashMap, HashSet};

pub const ARCHITECTURE: &str = "nemochonk";
pub const HOUSEHOLDER_COUNT: usize = 3;
pub const RELU_CLAMP: f32 = 16.0;
pub const GDP_L2_NORM_EPSILON: f32 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    Gdp,
    Sdsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense { width: usize },
    Experts { width: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layer {
    /// Physical GGUF block index, also used in `blk.{index}.*` tensor names.
    pub index: usize,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpShape {
    pub heads: usize,
    pub key_head_width: usize,
    pub value_head_width: usize,
    pub conv_kernel: usize,
    pub rank: usize,
    /// Projection widths after the converter's update-major reorder.
    pub query_width: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub gate_width: usize,
    pub beta_width: usize,
    pub conv_channels: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdsaShape {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub query_width: usize,
    pub indexer_heads: usize,
    pub indexer_head_width: usize,
    pub indexer_query_width: usize,
    pub indexer_top_k: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeShape {
    pub experts: usize,
    pub experts_used: usize,
    pub shared_experts: usize,
    pub latent_width: usize,
    pub routed_scale: f32,
}

#[derive(Debug)]
pub struct Topology {
    pub embedding_width: usize,
    pub vocabulary_size: usize,
    pub context_length: usize,
    pub residual_streams: usize,
    pub rms_epsilon: f32,
    pub indexer_norm_epsilon: f32,
    pub gdp: GdpShape,
    pub sdsa: SdsaShape,
    /// Routing semantics are fixed to score-space, normalized sigmoid.
    pub moe: MoeShape,
    pub layers: Vec<Layer>,
}

fn unique_metadata(meta: &Gguf) -> Result<(), String> {
    let mut keys = HashSet::new();
    for (key, _) in &meta.kv {
        if !keys.insert(key.as_str()) {
            return Err(format!("duplicate GGUF metadata key {key}"));
        }
    }
    Ok(())
}

fn check_model_kind(meta: &Gguf) -> Result<(), String> {
    if meta.str("general.architecture") != Some(ARCHITECTURE) {
        return Err("expected general.architecture = nemochonk (text trunk)".into());
    }
    if let Some(kind) = meta.get("general.type") {
        if kind.as_str() != Some("model") {
            return Err(
                "NemoChonk requires general.type = model; sidecars/projectors are unsupported"
                    .into(),
            );
        }
    }
    Ok(())
}

// Keep individual widths representable by signed 32-bit kernel dimensions.
// Reject booleans, floats, negative integers, and truncating conversions.
fn dimension(value: &Value, key: &str) -> Result<usize, String> {
    if let Some(n) = value.as_i64() {
        if (0..=i64::from(i32::MAX)).contains(&n) {
            return Ok(n as usize);
        }
    }
    Err(format!(
        "metadata {key}: expected nonnegative integer <= i32::MAX"
    ))
}

fn width_product(a: usize, b: usize, name: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .filter(|&n| n <= i32::MAX as usize)
        .ok_or_else(|| format!("{name} width overflows signed 32-bit dimensions"))
}

struct Metadata<'a>(&'a Gguf);

impl Metadata<'_> {
    fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(&format!("nemochonk.{key}"))
    }

    fn required(&self, key: &str) -> Result<&Value, String> {
        self.get(key)
            .ok_or_else(|| format!("missing metadata nemochonk.{key}"))
    }

    fn positive(&self, key: &str) -> Result<usize, String> {
        let n = dimension(self.required(key)?, key)?;
        if n == 0 {
            return Err(format!("metadata nemochonk.{key} must be positive"));
        }
        Ok(n)
    }

    fn per_layer(&self, key: &str, count: usize) -> Result<Vec<usize>, String> {
        let values = self
            .required(key)?
            .as_arr()
            .ok_or_else(|| format!("metadata nemochonk.{key} must be a per-block integer array"))?;
        if values.len() != count {
            return Err(format!(
                "metadata nemochonk.{key}: expected {count} physical blocks, got {}",
                values.len()
            ));
        }
        values.iter().map(|v| dimension(v, key)).collect()
    }

    fn positive_float(&self, key: &str) -> Result<f32, String> {
        let value = self.required(key)?;
        let n = match value {
            Value::F32(n) => *n,
            Value::F64(n) => *n as f32,
            _ => return Err(format!("metadata nemochonk.{key} must be a float")),
        };
        if !n.is_finite() || n <= 0.0 {
            return Err(format!(
                "metadata nemochonk.{key} must be finite and positive"
            ));
        }
        Ok(n)
    }

    fn optional_fixed(&self, key: &str, expected: usize) -> Result<(), String> {
        if let Some(value) = self.get(key) {
            if dimension(value, key)? != expected {
                return Err(format!(
                    "unsupported metadata nemochonk.{key}: expected {expected}"
                ));
            }
        }
        Ok(())
    }
}

impl Topology {
    /// Validate the Nano text-trunk metadata and derive all kernel dimensions.
    /// The input need only contain metadata and may be an incomplete GGUF.
    pub fn from_metadata(meta: &Gguf) -> Result<Self, String> {
        unique_metadata(meta)?;
        check_model_kind(meta)?;
        let m = Metadata(meta);
        m.optional_fixed("nextn_predict_layers", 0)?;
        m.optional_fixed("expert_group_count", 1)?;
        m.optional_fixed("expert_group_used_count", 1)?;
        if let Some(value) = m.get("ssm.decay_min") {
            if !matches!(value, Value::F32(n) if *n == 0.0)
                && !matches!(value, Value::F64(n) if *n == 0.0)
            {
                return Err("unsupported NemoChonk SSM decay clamp".into());
            }
        }
        if m.required("router_bias_space")?.as_str() != Some("score")
            || !matches!(m.required("expert_weights_norm")?, Value::Bool(true))
            || m.positive("expert_gating_func")? != 2
        {
            return Err("NemoChonk requires score-space normalized sigmoid routing".into());
        }

        let count = m.positive("block_count")?;
        let kv = m.per_layer("attention.head_count_kv", count)?;
        let dense = m.per_layer("feed_forward_length", count)?;
        let expert = m.per_layer("expert_feed_forward_length", count)?;
        let layers = kv
            .into_iter()
            .zip(dense)
            .zip(expert)
            .enumerate()
            .map(|(index, ((kv, dense), expert))| {
                let mixer = match kv {
                    0 => MixerKind::Gdp,
                    1 => MixerKind::Sdsa,
                    _ => {
                        return Err(format!(
                            "block {index}: expected 0 (GDP) or 1 (SDSA) KV heads, got {kv}"
                        ))
                    }
                };
                let ffn = match (dense, expert) {
                    (0, 0) => FfnKind::None,
                    (width, 0) => FfnKind::Dense { width },
                    (0, width) => FfnKind::Experts { width },
                    _ => {
                        return Err(format!(
                            "block {index}: both dense and expert FFN widths are nonzero"
                        ))
                    }
                };
                Ok(Layer { index, mixer, ffn })
            })
            .collect::<Result<Vec<_>, String>>()?;

        let embedding_width = m.positive("embedding_length")?;
        let vocabulary_size = m.positive("vocab_size")?;
        if let Some(tokens) = meta.get("tokenizer.ggml.tokens") {
            if tokens.as_arr().map(|a| a.len()) != Some(vocabulary_size) {
                return Err(
                    "tokenizer.ggml.tokens length disagrees with nemochonk.vocab_size".into(),
                );
            }
        }
        let context_length = m.positive("context_length")?;
        let residual_streams = m.positive("hyper_connection.count")?;
        let heads = m.positive("ssm.group_count")?;
        let key_head_width = m.positive("ssm.state_size")?;
        let gate_width = m.positive("ssm.inner_size")?;
        let conv_kernel = m.positive("ssm.conv_kernel")?;
        let time_step_rank = m.positive("ssm.time_step_rank")?;
        // Same kernel capability constraints as the reference loader.
        if heads > 256
            || key_head_width != 128
            || gate_width != 64 * heads
            || time_step_rank != heads
            || conv_kernel != 4
            || residual_streams != 3
        {
            return Err("unsupported NemoChonk GDP or residual-stream dimensions".into());
        }
        let query_width = key_head_width * heads;
        let key_width = query_width * HOUSEHOLDER_COUNT;
        let value_width = gate_width * HOUSEHOLDER_COUNT;
        let gdp = GdpShape {
            heads,
            key_head_width,
            value_head_width: gate_width / heads,
            conv_kernel,
            rank: HOUSEHOLDER_COUNT,
            query_width,
            key_width,
            value_width,
            gate_width,
            beta_width: heads * HOUSEHOLDER_COUNT,
            conv_channels: query_width + key_width + value_width,
        };

        let query_heads = m.positive("attention.head_count")?;
        let head_width = m.positive("attention.key_length")?;
        let value_head_width = m.positive("attention.value_length")?;
        if head_width != value_head_width {
            return Err("NemoChonk SDSA requires equal key and value head widths".into());
        }
        let indexer_heads = m.positive("attention.indexer.head_count")?;
        let indexer_head_width = m.positive("attention.indexer.key_length")?;
        let sdsa = SdsaShape {
            query_heads,
            kv_heads: 1,
            head_width,
            query_width: width_product(query_heads, head_width, "SDSA query")?,
            indexer_heads,
            indexer_head_width,
            indexer_query_width: width_product(
                indexer_heads,
                indexer_head_width,
                "SDSA indexer query",
            )?,
            indexer_top_k: m.positive("attention.indexer.top_k")?,
        };
        let moe = MoeShape {
            experts: m.positive("expert_count")?,
            experts_used: m.positive("expert_used_count")?,
            shared_experts: m.positive("expert_shared_count")?,
            latent_width: m.positive("moe_latent_size")?,
            routed_scale: m.positive_float("expert_weights_scale")?,
        };
        if moe.experts_used > moe.experts || moe.shared_experts != 1 {
            return Err("unsupported NemoChonk expert counts".into());
        }
        let topology = Self {
            embedding_width,
            vocabulary_size,
            context_length,
            residual_streams,
            rms_epsilon: m.positive_float("attention.layer_norm_rms_epsilon")?,
            indexer_norm_epsilon: m.positive_float("attention.layer_norm_epsilon")?,
            gdp,
            sdsa,
            moe,
            layers,
        };
        // All expected tensors must have representable sizes, including when
        // dequantized to f32. No payload allocations are made here.
        topology.visit_weights(|name, dims, types| {
            dims.iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .filter(|&n| n <= isize::MAX as usize / std::mem::size_of::<f32>())
                .ok_or_else(|| format!("tensor {name}: dimensions overflow f32 storage"))?;
            if !types.iter().any(|&ty| {
                crate::gguf::type_info(ty).is_some_and(|(_, block, _)| dims[0] as u64 % block == 0)
            }) {
                return Err(format!(
                    "tensor {name}: row width {} is incompatible with the supported storage types",
                    dims[0]
                ));
            }
            Ok(())
        })?;
        Ok(topology)
    }

    pub fn sublayer_count(&self) -> usize {
        self.layers.len()
            + self
                .layers
                .iter()
                .filter(|l| l.ffn != FfnKind::None)
                .count()
    }

    pub fn physical_block_count(&self) -> usize {
        self.layers.len()
    }

    // The pinned Q2_K artifact retains MXFP4 routed-up experts, Q8_0
    // projections, and F32/BF16 auxiliary tensors. The converter also emits
    // MXFP4 routed-down experts and explicitly supports F32 retention matrices.
    // These are storage-format checks, not a declaration of other quant packs.
    fn visit_weights(
        &self,
        mut visit: impl FnMut(&str, &[usize], &[u32]) -> Result<(), String>,
    ) -> Result<(), String> {
        const F32: &[u32] = &[0];
        const AUX: &[u32] = &[0, 30]; // F32, BF16
        const Q8: &[u32] = &[8];
        const MXFP4: &[u32] = &[39];
        const EXPERT_DOWN: &[u32] = &[10, 39]; // Q2_K, MXFP4
        let e = self.embedding_width;
        let s = self.residual_streams;
        let v = self.vocabulary_size;
        visit("token_embd.weight", &[e, v], Q8)?;
        visit("output.weight", &[e, v], Q8)?;
        visit("output_norm.weight", &[e], F32)?;
        visit("hc_head_read.weight", &[s], F32)?;
        for layer in &self.layers {
            let mut weight = |suffix: &str, dims: &[usize], types: &[u32]| {
                visit(&format!("blk.{}.{suffix}", layer.index), dims, types)
            };
            weight("attn_norm.weight", &[e], F32)?;
            weight("hc_attn_read.weight", &[s], F32)?;
            weight("hc_attn_write.weight", &[s], F32)?;
            weight("hc_attn_mix.weight", &[s, s], AUX)?;
            match layer.mixer {
                MixerKind::Gdp => {
                    let g = self.gdp;
                    weight("attn_q.weight", &[e, g.query_width], Q8)?;
                    weight("attn_k.weight", &[e, g.key_width], Q8)?;
                    weight("attn_v.weight", &[e, g.value_width], Q8)?;
                    weight("attn_output.weight", &[g.gate_width, e], Q8)?;
                    weight("attn_gate.weight", &[e, g.gate_width], Q8)?;
                    weight("ssm_conv1d.weight", &[g.conv_kernel, g.conv_channels], F32)?;
                    weight("ssm_alpha.weight", &[e, g.heads], Q8)?;
                    weight("ssm_beta.weight", &[e, g.beta_width], Q8)?;
                    weight("ssm_a.weight", &[g.heads], F32)?;
                    weight("ssm_dt.bias", &[g.heads], F32)?;
                    weight("ssm_norm.weight", &[g.gate_width], F32)?;
                }
                MixerKind::Sdsa => {
                    let a = self.sdsa;
                    weight("attn_q.weight", &[e, a.query_width], Q8)?;
                    weight("attn_k.weight", &[e, a.head_width], Q8)?;
                    weight("attn_v.weight", &[e, a.head_width], Q8)?;
                    weight("attn_output.weight", &[a.query_width, e], Q8)?;
                    weight("indexer.q_norm.weight", &[e], F32)?;
                    weight("indexer.q_norm.bias", &[e], F32)?;
                    weight("indexer.k_norm.weight", &[a.indexer_head_width], F32)?;
                    weight("indexer.k_norm.bias", &[a.indexer_head_width], F32)?;
                    weight("indexer.attn_q_b.weight", &[e, a.indexer_query_width], Q8)?;
                    weight("indexer.attn_k.weight", &[e, a.indexer_head_width], Q8)?;
                    weight("indexer.proj.weight", &[e, a.indexer_heads], AUX)?;
                }
            }
            if layer.ffn == FfnKind::None {
                continue;
            }
            weight("ffn_norm.weight", &[e], F32)?;
            weight("hc_ffn_read.weight", &[s], F32)?;
            weight("hc_ffn_write.weight", &[s], F32)?;
            weight("hc_ffn_mix.weight", &[s, s], AUX)?;
            match layer.ffn {
                FfnKind::None => unreachable!(),
                FfnKind::Dense { width: f } => {
                    weight("ffn_up.weight", &[e, f], Q8)?;
                    weight("ffn_down.weight", &[f, e], Q8)?;
                }
                FfnKind::Experts { width: f } => {
                    let n = self.moe.experts;
                    let d = self.moe.latent_width;
                    weight("hc_moe_read.weight", &[s], F32)?;
                    weight("ffn_pre_exp_norm.weight", &[e], F32)?;
                    weight("ffn_gate_inp.weight", &[e, n], F32)?;
                    weight("exp_probs_b.bias", &[n], F32)?;
                    weight("ffn_latent_down.weight", &[e, d], Q8)?;
                    weight("ffn_latent_up.weight", &[d, e], Q8)?;
                    weight("ffn_routed_norm.weight", &[d], F32)?;
                    weight("ffn_up_exps.weight", &[d, f, n], MXFP4)?;
                    weight("ffn_down_exps.weight", &[f, d, n], EXPERT_DOWN)?;
                    weight("ffn_up_shexp.weight", &[e, f], Q8)?;
                    weight("ffn_down_shexp.weight", &[f, e], Q8)?;
                }
            }
        }
        Ok(())
    }
}

/// Tensor directory entry and the exact LocalMaxxer shard owning its bytes.
#[derive(Debug, Clone, Copy)]
pub struct WeightRef<'a> {
    pub shard: &'a Gguf,
    pub tensor: &'a TensorInfo,
}

#[derive(Debug)]
pub struct TextTrunk<'a> {
    pub topology: Topology,
    weights: HashMap<&'a str, WeightRef<'a>>,
}

impl<'a> TextTrunk<'a> {
    /// Validate a parsed model and return its text topology and weight directory.
    /// No bytes are mmap'd or dequantized. Use the returned owner with each entry
    /// for subsequent weight access. Missing/truncated shards are rejected even
    /// when the metadata and all tensor directory entries are readable.
    pub fn admit(model: &'a Model) -> Result<Self, String> {
        let meta = model
            .shards
            .first()
            .ok_or("NemoChonk model has no shards")?;
        if let Some(path) = model.missing.first() {
            return Err(format!("missing GGUF shard {}", path.display()));
        }
        for shard in &model.shards {
            if !shard.complete {
                return Err(format!("incomplete GGUF shard {}", shard.path.display()));
            }
        }
        let topology = Topology::from_metadata(meta)?;
        validate_shards(model)?;
        let mut entries = HashMap::new();
        for (shard, tensor) in model.tensors() {
            let entry = WeightRef { shard, tensor };
            if entries.insert(tensor.name.as_str(), entry).is_some() {
                return Err(format!("duplicate GGUF tensor {}", tensor.name));
            }
        }
        // GGUF file type 0 is an all-F32 export (also used by the parity
        // fixture). It still has to satisfy the same complete tensor schema.
        let all_f32 = meta.u64("general.file_type") == Some(0);
        let mut weights = HashMap::new();
        topology.visit_weights(|name, dims, types| {
            let entry = entries
                .remove(name)
                .ok_or_else(|| format!("missing NemoChonk tensor {name}"))?;
            check_weight(entry.tensor, dims, if all_f32 { &[0] } else { types })?;
            weights.insert(entry.tensor.name.as_str(), entry);
            Ok(())
        })?;
        if let Some(name) = entries.keys().min() {
            return Err(format!(
                "unexpected NemoChonk tensor {name}; only the text trunk is supported"
            ));
        }
        Ok(Self { topology, weights })
    }

    pub fn weight(&self, name: &str) -> Option<WeightRef<'a>> {
        self.weights.get(name).copied()
    }

    pub fn weight_count(&self) -> usize {
        self.weights.len()
    }

    pub fn weights(&self) -> impl Iterator<Item = WeightRef<'a>> + '_ {
        self.weights.values().copied()
    }
}

fn check_weight(tensor: &TensorInfo, dims: &[usize], types: &[u32]) -> Result<(), String> {
    // GGML permits omitted trailing singleton dimensions, and the pinned
    // directory explicitly stores four dimensions per tensor.
    if !(1..=4).contains(&tensor.dims.len())
        || (0..4).any(|i| {
            tensor.dims.get(i).copied().unwrap_or(1) != dims.get(i).copied().unwrap_or(1) as u64
        })
    {
        return Err(format!(
            "tensor {}: expected GGML shape {dims:?}, got {:?}",
            tensor.name, tensor.dims
        ));
    }
    if !types.contains(&tensor.ggml_type) {
        return Err(format!(
            "tensor {}: unsupported storage type {} ({})",
            tensor.name,
            tensor.ggml_type,
            tensor.type_name()
        ));
    }
    Ok(())
}

// Model::open performs discovery and Gguf::open validates offsets and sizes.
// Check declared split metadata when supplied, so a mislabeled/inconsistent
// shard set cannot pass based on tensor names alone. Subsequent shards may
// omit the main architecture metadata.
fn validate_shards(model: &Model) -> Result<(), String> {
    let tensor_count = model.tensors().count();
    let has_split_metadata = model.shards.iter().any(|s| {
        s.get("split.count").is_some()
            || s.get("split.no").is_some()
            || s.get("split.tensors.count").is_some()
    });
    for (index, shard) in model.shards.iter().enumerate() {
        if index != 0 {
            unique_metadata(shard)?;
            if shard.get("general.architecture").is_some() {
                check_model_kind(shard)?;
            }
            if let Some(kind) = shard.get("general.type") {
                if kind.as_str() != Some("model") {
                    return Err(format!("non-model GGUF shard {}", shard.path.display()));
                }
            }
        }
        if has_split_metadata {
            for (key, expected) in [
                ("split.count", model.shards.len()),
                ("split.no", index),
                ("split.tensors.count", tensor_count),
            ] {
                let value = shard
                    .get(key)
                    .ok_or_else(|| format!("shard {}: missing {key}", shard.path.display()))?;
                if dimension(value, key)? != expected {
                    return Err(format!(
                        "shard {}: inconsistent {key}, expected {expected}",
                        shard.path.display()
                    ));
                }
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    const PATTERN: &str =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    fn metadata() -> Gguf {
        let mut kv = vec![(
            "general.architecture".into(),
            Value::Str("nemochonk".into()),
        )];
        let mut heads = Vec::new();
        let mut dense = Vec::new();
        let mut expert = Vec::new();
        for symbol in PATTERN.bytes() {
            match symbol {
                b'M' | b'*' => {
                    heads.push(Value::I32(i32::from(symbol == b'*')));
                    dense.push(Value::I32(0));
                    expert.push(Value::I32(0));
                }
                b'-' => *dense.last_mut().unwrap() = Value::I32(12288),
                b'E' => *expert.last_mut().unwrap() = Value::I32(4096),
                _ => unreachable!(),
            }
        }
        for (key, val) in [
            ("block_count", Value::U32(40)),
            ("context_length", Value::U32(1048576)),
            ("embedding_length", Value::U32(3072)),
            ("vocab_size", Value::U32(262144)),
            ("attention.head_count", Value::U32(16)),
            ("attention.key_length", Value::U32(256)),
            ("attention.value_length", Value::U32(256)),
            ("attention.head_count_kv", Value::Arr(heads)),
            ("feed_forward_length", Value::Arr(dense)),
            ("expert_feed_forward_length", Value::Arr(expert)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("attention.layer_norm_epsilon", Value::F32(1e-6)),
            ("attention.indexer.head_count", Value::U32(4)),
            ("attention.indexer.key_length", Value::U32(128)),
            ("attention.indexer.top_k", Value::U32(2048)),
            ("ssm.group_count", Value::U32(24)),
            ("ssm.time_step_rank", Value::U32(24)),
            ("ssm.state_size", Value::U32(128)),
            ("ssm.inner_size", Value::U32(1536)),
            ("ssm.conv_kernel", Value::U32(4)),
            ("hyper_connection.count", Value::U32(3)),
            ("expert_count", Value::U32(512)),
            ("expert_used_count", Value::U32(10)),
            ("expert_shared_count", Value::U32(1)),
            ("expert_weights_scale", Value::F32(3.16)),
            ("expert_weights_norm", Value::Bool(true)),
            ("expert_gating_func", Value::U32(2)),
            ("router_bias_space", Value::Str("score".into())),
            ("moe_latent_size", Value::U32(768)),
        ] {
            kv.push((format!("nemochonk.{key}"), val));
        }
        Gguf {
            path: "test-nemochonk.gguf".into(),
            version: 3,
            kv,
            tensors: Vec::new(),
            data_offset: 0,
            file_len: 0,
            complete: true,
        }
    }

    fn replace(meta: &mut Gguf, key: &str, value: Value) {
        let key = format!("nemochonk.{key}");
        meta.kv.iter_mut().find(|(k, _)| k == &key).unwrap().1 = value;
    }

    #[test]
    fn physical_blocks_and_sublayers() {
        let topo = Topology::from_metadata(&metadata()).unwrap();
        assert_eq!(topo.physical_block_count(), 40);
        assert_eq!(topo.sublayer_count(), PATTERN.len());
        assert_eq!(topo.sublayer_count(), 72);
        assert_eq!(topo.layers[0].ffn, FfnKind::Dense { width: 12288 });
        assert_eq!(topo.layers[2].ffn, FfnKind::None);
        assert_eq!(
            topo.layers[3],
            Layer {
                index: 3,
                mixer: MixerKind::Sdsa,
                ffn: FfnKind::Experts { width: 4096 }
            }
        );
        assert_eq!(
            topo.layers
                .iter()
                .filter(|l| l.mixer == MixerKind::Gdp)
                .count(),
            32
        );
        assert_eq!(
            topo.layers
                .iter()
                .filter(|l| l.mixer == MixerKind::Sdsa)
                .count(),
            8
        );
        assert_eq!(topo.gdp.query_width, 3072);
        assert_eq!(topo.gdp.key_width, 9216);
        assert_eq!(topo.gdp.value_width, 4608);
        assert_eq!(topo.gdp.gate_width, 1536);
        assert_eq!(topo.gdp.conv_channels, 16896);
        assert_eq!(topo.gdp.beta_width, 72);
        assert_eq!(topo.sdsa.query_width, 4096);
        assert_eq!(topo.sdsa.indexer_query_width, 512);
        assert_eq!(topo.moe.latent_width, 768);
    }

    #[test]
    fn rejects_malformed_topology() {
        let mut meta = metadata();
        replace(&mut meta, "block_count", Value::U32(72));
        assert!(
            Topology::from_metadata(&meta).is_err(),
            "sublayer count accepted as block count"
        );
        let mut meta = metadata();
        replace(
            &mut meta,
            "attention.head_count_kv",
            Value::Arr(vec![Value::I32(2); 40]),
        );
        assert!(
            Topology::from_metadata(&meta).is_err(),
            "unsupported KV head count"
        );
        let mut meta = metadata();
        replace(
            &mut meta,
            "feed_forward_length",
            Value::Arr(vec![Value::I32(-1); 40]),
        );
        assert!(
            Topology::from_metadata(&meta).is_err(),
            "negative dense width"
        );
        let mut meta = metadata();
        replace(
            &mut meta,
            "expert_feed_forward_length",
            Value::Arr(vec![Value::I32(4096); 40]),
        );
        assert!(
            Topology::from_metadata(&meta).is_err(),
            "dense and expert FFN on one block"
        );
    }

    #[test]
    fn rejects_unsupported_metadata_and_invalid_widths() {
        for (key, value) in [
            ("attention.head_count_kv", Value::U32(1)),
            (
                "feed_forward_length",
                Value::Arr(vec![Value::Bool(false); 40]),
            ),
            ("embedding_length", Value::U32(0)),
            ("embedding_length", Value::U32(3073)),
            ("embedding_length", Value::U64(u64::MAX)),
            ("attention.head_count", Value::U32(i32::MAX as u32)),
            ("attention.value_length", Value::U32(128)),
            ("attention.indexer.top_k", Value::U32(0)),
            ("attention.layer_norm_epsilon", Value::F32(f32::NAN)),
            ("ssm.time_step_rank", Value::U32(23)),
            ("ssm.inner_size", Value::U32(1537)),
            ("hyper_connection.count", Value::U32(2)),
            ("expert_used_count", Value::U32(513)),
            ("expert_shared_count", Value::U32(2)),
            ("expert_weights_scale", Value::F32(f32::INFINITY)),
            ("expert_weights_norm", Value::Bool(false)),
            ("expert_gating_func", Value::U32(1)),
            ("router_bias_space", Value::Str("logit".into())),
        ] {
            let mut meta = metadata();
            replace(&mut meta, key, value);
            assert!(
                Topology::from_metadata(&meta).is_err(),
                "accepted malformed {key}"
            );
        }
        for (key, value) in [
            ("nemochonk.nextn_predict_layers", Value::U32(1)),
            ("nemochonk.expert_group_count", Value::U32(2)),
            ("nemochonk.ssm.decay_min", Value::F32(-8.0)),
            ("general.type", Value::Str("adapter".into())),
            ("nemochonk.block_count", Value::U32(40)), // duplicate
        ] {
            let mut meta = metadata();
            meta.kv.push((key.into(), value));
            assert!(
                Topology::from_metadata(&meta).is_err(),
                "accepted malformed {key}"
            );
        }
        let mut meta = metadata();
        meta.kv[0].1 = Value::Str("clip".into());
        assert!(Topology::from_metadata(&meta).is_err());
    }

    // Smaller, valid widths for actual parsed GGUF test files. The physical
    // blocks exercise GDP+dense, GDP-only, and SDSA+MoE respectively.
    fn small_metadata() -> Gguf {
        let mut meta = metadata();
        for (key, value) in [
            ("block_count", Value::U32(3)),
            ("embedding_length", Value::U32(32)),
            ("vocab_size", Value::U32(64)),
            ("attention.head_count", Value::U32(2)),
            ("attention.key_length", Value::U32(32)),
            ("attention.value_length", Value::U32(32)),
            (
                "attention.head_count_kv",
                Value::Arr(vec![Value::I32(0), Value::I32(0), Value::I32(1)]),
            ),
            (
                "feed_forward_length",
                Value::Arr(vec![Value::I32(32), Value::I32(0), Value::I32(0)]),
            ),
            (
                "expert_feed_forward_length",
                Value::Arr(vec![Value::I32(0), Value::I32(0), Value::I32(256)]),
            ),
            ("attention.indexer.head_count", Value::U32(1)),
            ("attention.indexer.key_length", Value::U32(32)),
            ("ssm.group_count", Value::U32(1)),
            ("ssm.time_step_rank", Value::U32(1)),
            ("ssm.inner_size", Value::U32(64)),
            ("expert_count", Value::U32(2)),
            ("expert_used_count", Value::U32(1)),
            ("moe_latent_size", Value::U32(32)),
        ] {
            replace(&mut meta, key, value);
        }
        meta
    }

    #[derive(Clone)]
    struct Spec {
        name: String,
        dims: Vec<u64>,
        ty: u32,
    }

    fn fixture_specs(meta: &Gguf) -> Vec<Spec> {
        let mut result = Vec::new();
        Topology::from_metadata(meta)
            .unwrap()
            .visit_weights(|name, dims, types| {
                let mut dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
                // Exercise both canonical and four-dimensional GGUF shapes.
                if result.len() % 2 == 0 {
                    dims.resize(4, 1);
                }
                result.push(Spec {
                    name: name.into(),
                    dims,
                    ty: if types == [0, 30] { 30 } else { types[0] },
                });
                Ok(())
            })
            .unwrap();
        result
    }

    fn write_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend((s.len() as u64).to_le_bytes());
        buf.extend(s.as_bytes());
    }

    // Test-only GGUF writer. Every fixture has an actual zero-filled payload;
    // production parsing and tensor sizes come from the shared GGUF reader.
    fn write_fixture(path: &std::path::Path, kv: &[(String, Value)], tensors: &[Spec]) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((tensors.len() as u64).to_le_bytes());
        bytes.extend((kv.len() as u64).to_le_bytes());
        for (key, value) in kv {
            write_string(&mut bytes, key);
            match value {
                Value::U32(n) => {
                    bytes.extend(4u32.to_le_bytes());
                    bytes.extend(n.to_le_bytes());
                }
                Value::F32(n) => {
                    bytes.extend(6u32.to_le_bytes());
                    bytes.extend(n.to_le_bytes());
                }
                Value::Bool(b) => {
                    bytes.extend(7u32.to_le_bytes());
                    bytes.push(u8::from(*b));
                }
                Value::Str(s) => {
                    bytes.extend(8u32.to_le_bytes());
                    write_string(&mut bytes, s);
                }
                Value::Arr(a) => {
                    bytes.extend(9u32.to_le_bytes());
                    bytes.extend(5u32.to_le_bytes());
                    bytes.extend((a.len() as u64).to_le_bytes());
                    for v in a {
                        let Value::I32(n) = v else {
                            panic!("fixture array must contain i32");
                        };
                        bytes.extend(n.to_le_bytes());
                    }
                }
                _ => panic!("unsupported fixture metadata type"),
            }
        }
        let mut end = 0u64;
        for t in tensors {
            let offset = end.div_ceil(32) * 32;
            write_string(&mut bytes, &t.name);
            bytes.extend((t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                bytes.extend(d.to_le_bytes());
            }
            bytes.extend(t.ty.to_le_bytes());
            bytes.extend(offset.to_le_bytes());
            let (_, block, size) = crate::gguf::type_info(t.ty).unwrap();
            assert_eq!(t.dims[0] % block, 0);
            end = offset + t.dims.iter().product::<u64>() / block * size;
        }
        bytes.resize(bytes.len().div_ceil(32) * 32 + end as usize, 0);
        std::fs::write(path, bytes).unwrap();
    }

    struct TestDir(std::path::PathBuf);

    impl TestDir {
        fn new() -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "nemochonk-gguf-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn admits_complete_split_directory_and_preserves_shard_owner() {
        let temp = TestDir::new();
        let paths = [
            temp.0.join("nano-00001-of-00002.gguf"),
            temp.0.join("nano-00002-of-00002.gguf"),
        ];
        let meta = small_metadata();
        let tensors = fixture_specs(&meta);
        let cut = tensors
            .iter()
            .position(|t| t.name == "blk.2.attn_norm.weight")
            .unwrap();
        for (i, (path, entries)) in paths
            .iter()
            .zip([&tensors[..cut], &tensors[cut..]])
            .enumerate()
        {
            let mut kv = if i == 0 { meta.kv.clone() } else { Vec::new() };
            kv.extend([
                ("split.no".into(), Value::U32(i as u32)),
                ("split.count".into(), Value::U32(2)),
                (
                    "split.tensors.count".into(),
                    Value::U32(tensors.len() as u32),
                ),
            ]);
            write_fixture(path, &kv, entries);
        }
        let model = Model::open(&paths[1]).unwrap();
        let admitted = TextTrunk::admit(&model).unwrap();
        assert_eq!(admitted.topology.physical_block_count(), 3);
        assert_eq!(admitted.topology.sublayer_count(), 5);
        assert_eq!(admitted.weight_count(), tensors.len());
        assert_eq!(admitted.weights().count(), tensors.len());
        assert_eq!(
            admitted.weight("token_embd.weight").unwrap().shard.path,
            paths[0]
        );
        let expert = admitted.weight("blk.2.ffn_down_exps.weight").unwrap();
        assert_eq!(expert.shard.path, paths[1]);
        assert_eq!(expert.tensor.ggml_type, 10);
        assert_eq!(
            admitted
                .weight("blk.2.ffn_up_exps.weight")
                .unwrap()
                .tensor
                .ggml_type,
            39
        );
        assert!(admitted.weight("blk.1.ffn_norm.weight").is_none());

        let mut kv = vec![
            ("split.no".into(), Value::U32(0)),
            ("split.count".into(), Value::U32(2)),
            (
                "split.tensors.count".into(),
                Value::U32(tensors.len() as u32),
            ),
        ];
        write_fixture(&paths[1], &kv, &tensors[cut..]);
        let model = Model::open(&paths[0]).unwrap();
        assert!(TextTrunk::admit(&model)
            .unwrap_err()
            .contains("inconsistent split.no"));

        kv[0].1 = Value::U32(1);
        let mut duplicate = tensors[cut..].to_vec();
        duplicate[0].name = tensors[0].name.clone();
        write_fixture(&paths[1], &kv, &duplicate);
        let model = Model::open(&paths[0]).unwrap();
        assert!(TextTrunk::admit(&model)
            .unwrap_err()
            .contains("duplicate GGUF tensor token_embd.weight"));

        write_fixture(&paths[1], &kv, &tensors[cut..]);

        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&paths[1])
            .unwrap();
        file.set_len(file.metadata().unwrap().len() - 1).unwrap();
        drop(file);
        let model = Model::open(&paths[0]).unwrap();
        assert!(!model.shards[1].complete);
        assert!(TextTrunk::admit(&model)
            .unwrap_err()
            .contains("incomplete GGUF shard"));
        std::fs::remove_file(&paths[1]).unwrap();
        let model = Model::open(&paths[0]).unwrap();
        assert!(TextTrunk::admit(&model)
            .unwrap_err()
            .contains("missing GGUF shard"));
    }

    #[test]
    fn rejects_invalid_weight_directories() {
        let temp = TestDir::new();
        let path = temp.0.join("nano.gguf");
        let meta = small_metadata();
        let valid = fixture_specs(&meta);
        let check = |tensors: &[Spec], message: &str| {
            write_fixture(&path, &meta.kv, tensors);
            let model = Model::open(&path).unwrap();
            assert!(model.shards[0].complete);
            let error = TextTrunk::admit(&model).unwrap_err();
            assert!(error.contains(message), "{error}");
        };

        let mut specs = valid.clone();
        specs.remove(0);
        check(&specs, "missing NemoChonk tensor token_embd.weight");
        let mut specs = valid.clone();
        specs.push(specs[0].clone());
        check(&specs, "duplicate GGUF tensor token_embd.weight");
        let mut specs = valid.clone();
        specs[0].dims.swap(0, 1); // same element count, transposed matrix
        check(&specs, "expected GGML shape");
        let mut specs = valid.clone();
        specs[0].ty = 1; // F16 is valid GGUF, outside the pinned storage profile
        check(&specs, "unsupported storage type");
        let mut specs = valid.clone();
        specs.push(Spec {
            name: "blk.1.ffn_norm.weight".into(),
            dims: vec![32],
            ty: 0,
        });
        check(&specs, "unexpected NemoChonk tensor blk.1.ffn_norm.weight");
        let mut specs = valid.clone();
        let expert = specs
            .iter_mut()
            .find(|t| t.name == "blk.2.ffn_down_exps.weight")
            .unwrap();
        expert.dims[2] = 3;
        check(&specs, "expected GGML shape");
        let mut specs = valid;
        specs.push(Spec {
            name: "mmproj.weight".into(),
            dims: vec![32],
            ty: 0,
        });
        check(&specs, "unexpected NemoChonk tensor mmproj.weight");
    }

    #[test]
    #[ignore = "requires the two pinned reference prefix parts concatenated at NEMOCHONK_TEST_PREFIX"]
    fn pinned_prefix_matches_directory_schema_but_cannot_be_admitted() {
        let path = std::env::var_os("NEMOCHONK_TEST_PREFIX").expect("set NEMOCHONK_TEST_PREFIX");
        let model = Model::open(path).unwrap();
        let meta = model.meta();
        assert_eq!(meta.data_offset, 19_266_304);
        assert_eq!(meta.tensors.len(), 1048);
        assert!(!meta.complete);
        let topo = Topology::from_metadata(meta).unwrap();
        assert_eq!(topo.physical_block_count(), 40);
        assert_eq!(topo.sublayer_count(), 72);
        let mut tensors: HashMap<_, _> =
            meta.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        assert_eq!(tensors.len(), 1048);
        topo.visit_weights(|name, dims, types| {
            check_weight(
                tensors
                    .remove(name)
                    .ok_or_else(|| format!("missing {name}"))?,
                dims,
                types,
            )
        })
        .unwrap();
        assert!(tensors.is_empty());
        assert!(TextTrunk::admit(&model)
            .unwrap_err()
            .contains("incomplete GGUF shard"));
    }
}
