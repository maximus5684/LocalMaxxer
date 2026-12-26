//! Single-sequence execution of an admitted Nano text trunk.

use crate::json::Json;
use crate::nemochonk_attention::AttentionShape;
use crate::nemochonk_ffn::{FfnWorkspace, Matrix, MoeShape};
use crate::nemochonk_gdp::{GdpState, GdpWeights, ProjectedToken};
use crate::nemochonk_gguf::{FfnKind, GdpShape, MixerKind, TextTrunk, Topology};
use crate::nemochonk_mqa::MqaCache;
use crate::nemochonk_residual::WideResidual;
use crate::nemochonk_weights::{CpuMatVec, MatVec, Tensor, WeightStore};
use std::path::Path;

enum Mixer {
    Gdp(GdpState),
    Sdsa(MqaCache),
}

/// The model weights, recurrent state and attention caches for one sequence.
/// A failed forward pass may have advanced some layers; discard that session.
pub struct Session<B = CpuMatVec> {
    weights: WeightStore,
    backend: B,
    topology: Topology,
    mixers: Vec<Mixer>,
    ffn: FfnWorkspace,
    capacity: usize,
    position: usize,
    poisoned: bool,
}

impl Session {
    pub fn open(path: &Path, capacity: usize) -> Result<Self, String> {
        Self::open_with_backend(path, capacity, |_, _| Ok(CpuMatVec))
    }
}

impl<B: MatVec> Session<B> {
    /// Construct a backend for this admitted weight store for the lifetime of
    /// the session. Backend placement must never outlive its source model.
    pub fn open_with_backend(
        path: &Path,
        capacity: usize,
        make_backend: impl FnOnce(&WeightStore, &Topology) -> Result<B, String>,
    ) -> Result<Self, String> {
        let weights = WeightStore::open(path)?;
        let trunk = TextTrunk::admit(weights.directory())?;
        if capacity == 0 || capacity > trunk.topology.context_length {
            return Err(format!(
                "NemoChonk context capacity {capacity} outside 1..={}",
                trunk.topology.context_length
            ));
        }
        // Confirm the admitted directory is usable by the actual CPU tensor
        // backend, including the exact row boundaries of each expert plane.
        for weight in trunk.weights() {
            weights.tensor(&weight.tensor.name)?;
        }
        let topology = trunk.topology;
        let g = topology.gdp;
        let a = topology.sdsa;
        let mut mixers = Vec::new();
        mixers
            .try_reserve_exact(topology.layers.len())
            .map_err(|e| format!("NemoChonk layer allocation: {e}"))?;
        for layer in &topology.layers {
            let mixer = match layer.mixer {
                MixerKind::Gdp => Mixer::Gdp(
                    GdpState::new(
                        g.heads,
                        g.key_head_width,
                        g.value_head_width,
                        g.rank,
                        g.conv_kernel,
                    )
                    .map_err(|e| e.to_string())?,
                ),
                MixerKind::Sdsa => Mixer::Sdsa(MqaCache::new(
                    layer.index,
                    AttentionShape {
                        index_heads: a.indexer_heads,
                        index_width: a.indexer_head_width,
                        query_heads: a.query_heads,
                        head_width: a.head_width,
                        top_k: a.indexer_top_k,
                    },
                    topology.embedding_width,
                    capacity,
                    topology.indexer_norm_epsilon,
                )?),
            };
            mixers.push(mixer);
        }
        let backend = make_backend(&weights, &topology)?;
        Ok(Self {
            weights,
            backend,
            topology,
            mixers,
            ffn: FfnWorkspace::default(),
            capacity,
            position: 0,
            poisoned: false,
        })
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn n_vocab(&self) -> usize {
        self.topology.vocabulary_size
    }

    /// Begin a different sequence without remapping weights or releasing the
    /// backend's resident planes. A backend/layer failure still requires reload.
    pub fn reset(&mut self) -> Result<(), String> {
        if self.poisoned {
            return Err("NemoChonk session is poisoned; unload and reload the model".into());
        }
        for mixer in &mut self.mixers {
            match mixer {
                Mixer::Gdp(state) => state.reset(),
                Mixer::Sdsa(cache) => cache.reset(),
            }
        }
        self.position = 0;
        Ok(())
    }

    fn validate_token(&self, token: u32) -> Result<(), String> {
        if token as usize >= self.n_vocab() {
            return Err(format!(
                "token ID {token} outside vocabulary of {}",
                self.n_vocab()
            ));
        }
        Ok(())
    }

    /// Return the logits after consuming exactly one token. Invalid IDs,
    /// context exhaustion and embedding preflight errors leave the session
    /// usable. Once layer execution begins, only a complete success permits
    /// the caller to advance again.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        self.step_with_logits(token, true)?.ok_or_else(|| "NemoChonk logits were not requested".into())
    }

    /// Consume one token, optionally skipping the output projection. This is
    /// used while pre-filling tokens whose logits cannot be sampled.
    pub fn step_with_logits(&mut self, token: u32, want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        if self.poisoned {
            return Err("NemoChonk session is poisoned; open a new session".into());
        }
        self.validate_token(token)?;
        if self.position >= self.capacity {
            return Err(format!("NemoChonk context is full ({})", self.capacity));
        }
        let mut embedding = zeros(self.topology.embedding_width)?;
        self.weights
            .tensor("token_embd.weight")?
            .row_into(0, token as usize, &mut embedding)?;
        finite("token embedding", &embedding)?;
        let mut residual = WideResidual::from_embedding(&embedding)?;

        let logits = self
            .forward(&mut residual, want_logits)
            .map_err(|e| format!("NemoChonk position {}: {e}", self.position))?;
        self.position += 1;
        self.poisoned = false;
        Ok(logits)
    }

    fn forward(&mut self, residual: &mut WideResidual, want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let t = &self.topology;
        let e = t.embedding_width;
        let eps = t.rms_epsilon;
        let mut input = zeros(e)?;
        let mut shortcut = zeros(e)?;
        let mut update = zeros(e)?;
        let mut logits = if want_logits { Some(zeros(t.vocabulary_size)?) } else { None };
        self.poisoned = true;
        for (layer, mixer) in t.layers.iter().zip(&mut self.mixers) {
            let block = BlockWeights {
                store: &self.weights,
                prefix: format!("blk.{}", layer.index),
            };
            let run = (|| -> Result<(), String> {
                block.read(
                    residual,
                    "hc_attn_read.weight",
                    "attn_norm.weight",
                    eps,
                    &mut input,
                )?;
                // Routed experts see the original streams, before the mixer
                // update. The shared expert receives the later FFN read.
                if matches!(layer.ffn, FfnKind::Experts { .. }) {
                    block.read(
                        residual,
                        "hc_moe_read.weight",
                        "ffn_pre_exp_norm.weight",
                        eps,
                        &mut shortcut,
                    )?;
                }
                match mixer {
                    Mixer::Gdp(state) => gdp_step(
                        &block,
                        &mut self.backend,
                        state,
                        t.gdp,
                        eps,
                        &input,
                        &mut update,
                    )?,
                    Mixer::Sdsa(cache) => {
                        update =
                            cache.step_with_backend(&self.weights, &mut self.backend, &input)?
                    }
                }
                block.write(residual, "attn", &update)?;

                if layer.ffn == FfnKind::None {
                    return Ok(());
                }
                block.read(
                    residual,
                    "hc_ffn_read.weight",
                    "ffn_norm.weight",
                    eps,
                    &mut input,
                )?;
                let mut linear = |matrix, x: &[f32], out: &mut [f32]| {
                    block.linear(&mut self.backend, matrix, x, out)
                };
                match layer.ffn {
                    FfnKind::None => unreachable!(),
                    FfnKind::Dense { width } => {
                        self.ffn.dense(e, width, &input, &mut update, &mut linear)
                    }
                    FfnKind::Experts { width } => {
                        let m = t.moe;
                        let bias = block.vector("exp_probs_b.bias", m.experts)?;
                        let norm = block.vector("ffn_routed_norm.weight", m.latent_width)?;
                        self.ffn.moe(
                            MoeShape {
                                model_width: e,
                                latent_width: m.latent_width,
                                expert_width: width,
                                shared_width: width,
                                expert_count: m.experts,
                                top_k: m.experts_used,
                            },
                            &shortcut,
                            &input,
                            &bias,
                            m.routed_scale,
                            &norm,
                            eps,
                            &mut update,
                            &mut linear,
                        )
                    }
                }
                .map_err(|err| format!("FFN: {err:?}"))?;
                block.write(residual, "ffn", &update)
            })();
            run.map_err(|err| format!("{}: {err}", block.prefix))?;
        }

        // The head has its own stream read and RMS weights.
        if !want_logits {
            return Ok(None);
        }
        let read = stream_vector(&self.weights.tensor("hc_head_read.weight")?)?;
        let norm = vector(&self.weights.tensor("output_norm.weight")?, e)?;
        residual.read_norm(&read, &norm, eps, &mut input)?;
        finite("output norm", &input)?;
        self.backend.mul(
            &self.weights.tensor("output.weight")?,
            0,
            &input,
            logits.as_mut().expect("requested logits"),
        )?;
        finite("output logits", logits.as_ref().expect("requested logits"))?;
        Ok(logits)
    }
}

fn zeros(len: usize) -> Result<Vec<f32>, String> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|e| format!("NemoChonk scratch allocation: {e}"))?;
    values.resize(len, 0.0);
    Ok(values)
}

fn finite(name: &str, values: &[f32]) -> Result<(), String> {
    if let Some(index) = values.iter().position(|x| !x.is_finite()) {
        return Err(format!("{name}: non-finite value at {index}"));
    }
    Ok(())
}

fn vector(tensor: &Tensor<'_>, len: usize) -> Result<Vec<f32>, String> {
    let mut values = zeros(len)?;
    tensor.row_into(0, 0, &mut values)?;
    finite("vector weight", &values)?;
    Ok(values)
}

fn stream_vector(tensor: &Tensor<'_>) -> Result<[f32; 3], String> {
    let mut values = [0.0; 3];
    tensor.row_into(0, 0, &mut values)?;
    finite("residual stream weight", &values)?;
    Ok(values)
}

struct BlockWeights<'a> {
    store: &'a WeightStore,
    prefix: String,
}

impl BlockWeights<'_> {
    fn tensor(&self, suffix: &str) -> Result<Tensor<'_>, String> {
        self.store.tensor(&format!("{}.{suffix}", self.prefix))
    }

    fn vector(&self, suffix: &str, width: usize) -> Result<Vec<f32>, String> {
        vector(&self.tensor(suffix)?, width).map_err(|e| format!("{suffix}: {e}"))
    }

    fn read(
        &self,
        residual: &WideResidual,
        read_name: &str,
        norm_name: &str,
        epsilon: f32,
        dst: &mut [f32],
    ) -> Result<(), String> {
        let read = stream_vector(&self.tensor(read_name)?)?;
        let norm = self.vector(norm_name, dst.len())?;
        residual.read_norm(&read, &norm, epsilon, dst)?;
        finite(norm_name, dst)
    }

    fn write(
        &self,
        residual: &mut WideResidual,
        stage: &str,
        update: &[f32],
    ) -> Result<(), String> {
        finite(stage, update)?;
        let write = stream_vector(&self.tensor(&format!("hc_{stage}_write.weight"))?)?;
        let tensor = self.tensor(&format!("hc_{stage}_mix.weight"))?;
        let mut mix = [[0.0; 3]; 3];
        for (row, dst) in mix.iter_mut().enumerate() {
            tensor.row_into(0, row, dst)?;
            finite("residual mix", dst)?;
        }
        residual.write(&mix, &write, update)?;
        Ok(())
    }

    fn project(
        &self,
        backend: &mut impl MatVec,
        suffix: &str,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        backend.mul(&self.tensor(suffix)?, 0, input, out)?;
        finite(suffix, out)
    }

    fn linear(
        &self,
        backend: &mut impl MatVec,
        matrix: Matrix,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let (suffix, plane) = match matrix {
            Matrix::DenseUp => ("ffn_up.weight", 0),
            Matrix::DenseDown => ("ffn_down.weight", 0),
            Matrix::Router => ("ffn_gate_inp.weight", 0),
            Matrix::LatentLower => ("ffn_latent_down.weight", 0),
            Matrix::LatentUpper => ("ffn_latent_up.weight", 0),
            Matrix::ExpertUp(id) => ("ffn_up_exps.weight", id),
            Matrix::ExpertDown(id) => ("ffn_down_exps.weight", id),
            Matrix::SharedUp => ("ffn_up_shexp.weight", 0),
            Matrix::SharedDown => ("ffn_down_shexp.weight", 0),
        };
        backend.mul(&self.tensor(suffix)?, plane, input, out)
    }
}

fn gdp_step(
    block: &BlockWeights<'_>,
    backend: &mut impl MatVec,
    state: &mut GdpState,
    g: GdpShape,
    epsilon: f32,
    input: &[f32],
    output: &mut [f32],
) -> Result<(), String> {
    let mut qkv = zeros(g.conv_channels)?;
    let (q, rest) = qkv.split_at_mut(g.query_width);
    let (k, v) = rest.split_at_mut(g.key_width);
    block.project(backend, "attn_q.weight", input, q)?;
    block.project(backend, "attn_k.weight", input, k)?;
    block.project(backend, "attn_v.weight", input, v)?;
    let mut alpha = zeros(g.heads)?;
    let mut beta = zeros(g.beta_width)?;
    let mut gate = zeros(g.gate_width)?;
    block.project(backend, "ssm_alpha.weight", input, &mut alpha)?;
    block.project(backend, "ssm_beta.weight", input, &mut beta)?;
    block.project(backend, "attn_gate.weight", input, &mut gate)?;

    let conv_tensor = block.tensor("ssm_conv1d.weight")?;
    let mut conv = zeros(g.conv_channels * g.conv_kernel)?;
    for (row, taps) in conv.chunks_exact_mut(g.conv_kernel).enumerate() {
        conv_tensor.row_into(0, row, taps)?;
    }
    let a = block.vector("ssm_a.weight", g.heads)?;
    let dt_bias = block.vector("ssm_dt.bias", g.heads)?;
    let norm = block.vector("ssm_norm.weight", g.gate_width)?;
    let mut out = zeros(g.gate_width)?;
    state
        .step(
            ProjectedToken {
                qkv: &qkv,
                alpha: &alpha,
                beta: &beta,
                gate: &gate,
            },
            GdpWeights {
                conv: &conv,
                ssm_a: &a,
                dt_bias: &dt_bias,
                norm_scale: &norm,
                rms_epsilon: epsilon,
            },
            &mut out,
        )
        .map_err(|err| err.to_string())?;
    block.project(backend, "attn_output.weight", &out, output)
}

/// Fixed-ID diagnostic. Validate the entire request before stepping and only
/// publish the JSON after every token has succeeded.
pub fn logits(path: &Path, ids: &[String]) -> Result<Json, String> {
    let tokens = parse_ids(ids)?;
    let mut session = Session::open(path, tokens.len())?;
    fixed_logits(&mut session, &tokens)
}

pub(crate) fn parse_ids(ids: &[String]) -> Result<Vec<u32>, String> {
    ids.iter()
        .map(|id| {
            id.parse::<u32>()
                .map_err(|_| format!("invalid token ID {id:?}"))
        })
        .collect()
}

pub(crate) fn fixed_logits(
    session: &mut Session<impl MatVec>,
    tokens: &[u32],
) -> Result<Json, String> {
    for &token in tokens {
        session.validate_token(token)?;
    }
    let mut rows = Vec::new();
    for (position, &token_id) in tokens.iter().enumerate() {
        let logits = session.step(token_id)?;
        rows.push(
            Json::obj()
                .set("position", position)
                .set("token_id", token_id)
                .set(
                    "logits",
                    logits.into_iter().map(Json::from).collect::<Vec<_>>(),
                ),
        );
    }
    Ok(Json::obj()
        .set("n_vocab", session.n_vocab())
        .set("rows", rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    const IDS: [u32; 19] = [
        1, 259, 102, 35, 103, 104, 105, 35, 106, 107, 108, 175, 91, 137, 76, 232, 1, 106, 154,
    ];

    #[test]
    #[ignore = "requires LMX_NEMOCHONK_REFERENCE_GGUF"]
    fn reset_discards_recurrence_and_attention_without_reloading_weights() {
        let file = reference_model();
        let mut reused = Session::open(&file, 2).unwrap();
        let mut fresh = Session::open(&file, 2).unwrap();
        reused.step(IDS[0]).unwrap();
        reused.step(IDS[1]).unwrap();
        assert!(reused.step(IDS[2]).is_err());
        reused.reset().unwrap();
        for token in &IDS[2..4] {
            assert_eq!(reused.step(*token).unwrap(), fresh.step(*token).unwrap());
        }
    }

    fn reference_model() -> PathBuf {
        std::env::var_os("LMX_NEMOCHONK_REFERENCE_GGUF")
            .expect("set LMX_NEMOCHONK_REFERENCE_GGUF to nemochonk-four-block.gguf")
            .into()
    }

    #[test]
    #[ignore = "requires LMX_NEMOCHONK_REFERENCE_GGUF and LMX_NEMOCHONK_REFERENCE_JSON"]
    fn four_block_logits_match_b13713() {
        let golden = std::env::var_os("LMX_NEMOCHONK_REFERENCE_JSON")
            .expect("set LMX_NEMOCHONK_REFERENCE_JSON to the independent CPU oracle");
        let oracle = crate::json::parse(&std::fs::read_to_string(golden).unwrap()).unwrap();
        let candidate = logits(&reference_model(), &IDS.map(|id| id.to_string())).unwrap();
        assert_eq!(oracle.num_of("n_vocab"), Some(260.0));
        assert_eq!(candidate.num_of("n_vocab"), Some(260.0));
        let expected_rows = oracle.get("rows").unwrap().as_arr().unwrap();
        let actual_rows = candidate.get("rows").unwrap().as_arr().unwrap();
        assert_eq!(expected_rows.len(), IDS.len());
        assert_eq!(actual_rows.len(), IDS.len());
        let mut max_abs = 0.0_f64;
        let mut stable_rows = 0;
        let mut mismatches = 0;
        for (position, ((expected, actual), token)) in
            expected_rows.iter().zip(actual_rows).zip(IDS).enumerate()
        {
            for row in [expected, actual] {
                assert_eq!(row.num_of("position"), Some(position as f64));
                assert_eq!(row.num_of("token_id"), Some(f64::from(token)));
            }
            let read_logits = |row: &Json| {
                let values = row.get("logits").unwrap().as_arr().unwrap();
                assert_eq!(values.len(), 260);
                values
                    .iter()
                    .map(|v| {
                        let value = v.as_f64().unwrap();
                        assert!(value.is_finite());
                        value
                    })
                    .collect::<Vec<_>>()
            };
            let expected = read_logits(expected);
            let actual = read_logits(actual);
            for (&a, &b) in actual.iter().zip(&expected) {
                max_abs = max_abs.max((a - b).abs());
            }
            let mut ranked: Vec<_> = (0..expected.len()).collect();
            ranked.sort_by(|&a, &b| expected[b].total_cmp(&expected[a]));
            if expected[ranked[0]] - expected[ranked[1]] > 2e-4 {
                stable_rows += 1;
                let argmax = (0..actual.len())
                    .max_by(|&a, &b| actual[a].total_cmp(&actual[b]))
                    .unwrap();
                mismatches += usize::from(argmax != ranked[0]);
            }
        }
        eprintln!(
            "compared 19 x 260 logits: max_abs={max_abs:.9e}, stable_rows={stable_rows}, mismatches={mismatches}"
        );
        assert_eq!(stable_rows, 19);
        assert_eq!(mismatches, 0);
        assert!(max_abs <= 1e-4, "max absolute error {max_abs}");
    }

    #[test]
    #[ignore = "requires LMX_NEMOCHONK_REFERENCE_GGUF synthetic fixture"]
    fn skipped_prefill_heads_preserve_final_logits_and_position() {
        let path = reference_model();
        let mut all_heads = Session::open(&path, IDS.len()).unwrap();
        let mut last_head = Session::open(&path, IDS.len()).unwrap();
        let mut expected = None;
        let mut actual = None;
        for (i, &token) in IDS.iter().enumerate() {
            expected = all_heads.step_with_logits(token, true).unwrap();
            actual = last_head.step_with_logits(token, i + 1 == IDS.len()).unwrap();
            if i + 1 != IDS.len() {
                assert!(actual.is_none(), "prefill position {i} produced logits");
            }
        }
        assert_eq!(last_head.position, IDS.len());
        assert_eq!(last_head.position, all_heads.position);
        assert_eq!(actual.unwrap(), expected.unwrap());
    }

    struct CorruptFixture(PathBuf);

    impl CorruptFixture {
        fn new(source: &Path, name: &str) -> Self {
            let g = crate::gguf::Gguf::open(source).unwrap();
            let tensor = g.tensors.iter().find(|t| t.name == name).unwrap();
            assert_eq!(tensor.ggml_type, 0);
            let offset = usize::try_from(g.data_offset + tensor.offset).unwrap();
            let mut bytes = std::fs::read(source).unwrap();
            bytes[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            let path = std::env::temp_dir().join(format!(
                "lmx-nemochonk-session-{}-{name}.gguf",
                std::process::id()
            ));
            std::fs::File::create_new(&path)
                .unwrap()
                .write_all(&bytes)
                .unwrap();
            Self(path)
        }
    }

    impl Drop for CorruptFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    #[ignore = "requires LMX_NEMOCHONK_REFERENCE_GGUF"]
    fn session_preflight_errors_are_recoverable_and_layer_failure_poisons() {
        let path = reference_model();
        assert!(Session::open(&path, 0).is_err());
        assert!(Session::open(&path, 257).is_err());
        let mut clean = Session::open(&path, 2).unwrap();
        let expected = [clean.step(1).unwrap(), clean.step(259).unwrap()];

        let embedding_fault = CorruptFixture::new(&path, "token_embd.weight");
        let mut session = Session::open(&embedding_fault.0, 2).unwrap();
        assert!(session
            .step(260)
            .unwrap_err()
            .contains("outside vocabulary"));
        assert!(session.step(0).unwrap_err().contains("non-finite"));
        assert_eq!(session.position, 0);
        assert!(!session.poisoned);
        assert_eq!(session.step(1).unwrap(), expected[0]);
        assert!(session.step(u32::MAX).is_err());
        assert_eq!(session.step(259).unwrap(), expected[1]);
        assert!(session.step(1).unwrap_err().contains("context is full"));
        assert_eq!(session.position, 2);
        assert!(!session.poisoned);
        // A request with a failure after its first token yields no JSON.
        assert!(logits(&embedding_fault.0, &["1".into(), "0".into()]).is_err());

        // The last block's shared FFN fails after its MQA cache has advanced.
        let layer_fault = CorruptFixture::new(&path, "blk.3.ffn_down_shexp.weight");
        let mut session = Session::open(&layer_fault.0, 2).unwrap();
        let error = session.step(1).unwrap_err();
        assert!(error.contains("blk.3") && error.contains("FFN"), "{error}");
        assert!(matches!(&session.mixers[3], Mixer::Sdsa(cache) if cache.len() == 1));
        assert_eq!(session.position, 0);
        assert!(session.poisoned);
        assert!(session.step(1).unwrap_err().contains("session is poisoned"));
    }
}
