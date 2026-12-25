#[derive(Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub arch: &'static str,
    pub name: &'static str,
    pub short: &'static str,
    pub maker: &'static str,
    pub released: &'static str,
    pub context: &'static str,
    pub blurb: &'static str,
    pub aa_index: Option<f64>,
    pub smarts: u8,
    pub expert_params: f64,
    pub expert_count: u32,
    pub routed_params_per_token: f64,
    pub body_params: f64,
    pub embed_params: f64,
    pub side_table_gb: f64,
    pub kv_gb_32k: f64,
    pub native_expert_bpw: Option<f64>,
    pub has_mtp: bool,
    pub phase: &'static str,
    pub layers: u32,
    pub variants: &'static [Variant],
    pub kv_kb_per_token: f64,
    pub max_context: u32,
}

#[derive(Clone, Copy)]
pub struct Variant {
    pub id: &'static str,
    pub label: &'static str,
    pub note: &'static str,
    pub expert_bpw: f64,
    pub body_bpw: f64,
    pub download_gb: f64,
    pub dir: &'static str,
    pub quality: u8,
}

pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: "qwen4-35b-a3b",
        arch: "qwen4exp",
        name: "Qwen4 35B-A3B",
        short: "Qwen 4",
        maker: "Qwen (Alibaba)",
        released: "2026-12-04",
        context: "1M tokens",
        blurb: "Newest Qwen. Best open model under 150B on the AA index. Text, code and agents.",
        aa_index: Some(25.0),
        smarts: 4,
        expert_params: 32.2e9,
        expert_count: 40 * 256,
        routed_params_per_token: 1.008e9,
        body_params: 1.95e9,
        embed_params: 0.51e9,
        side_table_gb: 11.0,
        kv_gb_32k: 0.45,
        native_expert_bpw: None,
        has_mtp: true,
        phase: "Phase 4",
        layers: 40,
        kv_kb_per_token: 11.5,
        max_context: 1 << 20,
        variants: &[
            Variant { id: "q4_k_m", label: "Standard 4-bit", note: "Q4_K_M from ggml-org", expert_bpw: 4.5, body_bpw: 8.7, download_gb: 32.9, dir: "ggml-org-Q4_K_M", quality: 3 },
            Variant { id: "ud_iq2_xxs", label: "Compact 2-bit", note: "UD-IQ2_XXS from Unsloth, made for 16 GB RAM", expert_bpw: 2.31, body_bpw: 8.5, download_gb: 23.4, dir: "unsloth-UD-IQ2_XXS", quality: 1 },
            Variant { id: "ud_q5_k_m", label: "High 5-bit", note: "UD-Q5_K_M from Unsloth, made for 32 GB RAM", expert_bpw: 5.6, body_bpw: 8.5, download_gb: 42.4, dir: "unsloth-UD-Q5_K_M", quality: 4 },
            Variant { id: "q8_0", label: "Near-lossless 8-bit", note: "Q8_0 from ggml-org, made for 64 GB RAM", expert_bpw: 8.5, body_bpw: 8.5, download_gb: 49.0, dir: "ggml-org-Q8_0", quality: 5 },
        ],
    },
    ModelSpec {
        id: "lfm2.5-8b-a1b",
        arch: "lfm2moe",
        name: "LFM2.5 8B-A1B",
        short: "LFM2.5",
        maker: "Liquid AI",
        released: "2026",
        context: "128K tokens",
        blurb: "Tiny and very fast. Fits small PCs, best for quick everyday tasks.",
        aa_index: None,
        smarts: 1,
        expert_params: 7.75e9,
        expert_count: 22 * 32,
        routed_params_per_token: 0.97e9,
        body_params: 0.5e9,
        embed_params: 0.26e9,
        side_table_gb: 0.0,
        kv_gb_32k: 0.4,
        native_expert_bpw: None,
        has_mtp: false,
        phase: "v1.x",
        layers: 24,
        kv_kb_per_token: 12.0,
        max_context: 128000,
        variants: &[],
    },
];

pub const NANO_ID: &str = "nemochonk-nano-95b-a7b";
pub const NANO_VARIANT: &str = "q2_k";
pub const NANO_DIR: &str = "ggml-org-Q2_K";
pub const NANO_BYTES: u64 = 44222280096;

// The legacy tuner estimates GPU expert-cache performance. Nano is a CPU
// text trunk, so offer it explicitly without ranking it by those estimates.
pub fn app_recommend(hw: &crate::hw::HwReport, bench: Option<&crate::hw::BenchReport>) -> crate::json::Json {
    use crate::json::Json;
    let mut plan = crate::tuner::recommend(hw, bench);
    let fits = hw.ram.total_bytes >= 60 * (1u64 << 30);
    // Eight SDSA layers keep F32 keys, values and index keys (256+256+128
    // floats per token); leave 8 GiB for the OS and other runtime storage.
    let cache_bytes_per_token = 8 * (256 + 256 + 128) * 4;
    let room = hw.ram.total_bytes.saturating_sub(NANO_BYTES + (8u64 << 30));
    let max_context = [4096u64, 8192, 16384, 32768, 65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576]
        .into_iter().filter(|n| *n <= room / cache_bytes_per_token).max().unwrap_or(4096);
    let nano = Json::obj()
        .set("id", NANO_ID)
        .set("arch", "nemochonk")
        .set("name", "NemoChonk Nano 95B-A7B Preview")
        .set("short", "NemoChonk Nano")
        .set("maker", "ggml-org (GGUF)")
        .set("released", "Preview")
        .set("context", "1M tokens")
        .set("blurb", "Native CPU text chat with Low, High and Max reasoning. Q2_K weights require a large RAM budget.")
        .set("aa_index", Option::<f64>::None)
        .set("available_in", "Preview")
        .set("runs", true)
        .set("tools", false)
        .set("vision", false)
        .set("mtp", false)
        .set("turbo", false)
        .set("fits", fits)
        .set("best", false)
        .set("fastest", false)
        .set("context_max_model", 1u64 << 20)
        .set("context_max", max_context)
        .set("kv_kb_per_token", cache_bytes_per_token as f64 / 1024.0)
        .set("variants", vec![Json::obj()
            .set("id", NANO_VARIANT)
            .set("label", "Q2_K · 2-bit")
            .set("download_gb", NANO_BYTES as f64 / 1e9)
            .set("fits", fits)
            .set("tok_s", Option::<f64>::None)]);
    if let Json::Obj(fields) = &mut plan {
        if let Some((_, Json::Arr(models))) = fields.iter_mut().find(|(key, _)| key == "models") {
            models.push(nano);
        }
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw::{self, ram::RamInfo};

    #[test]
    fn nano_is_an_optional_cpu_text_model() {
        for (ram_gib, fits) in [(32, false), (64, true)] {
            let bytes = ram_gib * (1u64 << 30);
            let hw = hw::HwReport {
                cpu: hw::cpu::probe(),
                ram: RamInfo { total_bytes: bytes, installed_bytes: bytes, avail_bytes: bytes, modules: Vec::new() },
                gpus: Vec::new(),
                gpu_error: None,
            };
            let legacy = crate::tuner::recommend(&hw, None);
            let plan = app_recommend(&hw, None);
            let models = plan.get("models").unwrap().as_arr().unwrap();
            assert_eq!(&models[..models.len() - 1], legacy.get("models").unwrap().as_arr().unwrap());
            let nano = models.last().unwrap();
            assert_eq!(nano.str_of("id"), Some(NANO_ID));
            assert_eq!(nano.bool_of("fits"), Some(fits));
            assert_eq!(nano.bool_of("runs"), Some(true));
            for key in ["best", "fastest", "tools", "vision", "mtp", "turbo"] {
                assert_eq!(nano.bool_of(key), Some(false));
            }
            assert!(nano.get("plan").is_none());
            let variant = &nano.get("variants").unwrap().as_arr().unwrap()[0];
            assert_eq!(variant.str_of("id"), Some(NANO_VARIANT));
            assert_eq!(variant.num_of("download_gb"), Some(NANO_BYTES as f64 / 1e9));
        }
    }
}

#[derive(Clone, Copy)]
pub struct Pack {
    pub id: &'static str,
    pub label: &'static str,
    pub hot_bpw: f64,
    pub cold_bpw: f64,
    pub body_bpw: f64,
    pub rank: u8,
    pub note: &'static str,
}

pub const PACKS: &[Pack] = &[
    Pack { id: "max", label: "Max", hot_bpw: 6.0, cold_bpw: 6.0, body_bpw: 6.5, rank: 4, note: "Near full precision" },
    Pack { id: "quality", label: "Quality", hot_bpw: 4.5, cold_bpw: 4.5, body_bpw: 5.5, rank: 3, note: "Standard 4-bit quality" },
    Pack { id: "balanced", label: "Balanced", hot_bpw: 4.5, cold_bpw: 3.5, body_bpw: 5.0, rank: 2, note: "Hot experts 4.5-bit, rare ones 3.5-bit" },
    Pack { id: "lite", label: "Lite", hot_bpw: 4.5, cold_bpw: 2.75, body_bpw: 5.0, rank: 1, note: "Built for 16GB RAM: rare experts squeezed hardest" },
    Pack { id: "tiny", label: "Tiny", hot_bpw: 3.0, cold_bpw: 2.25, body_bpw: 4.5, rank: 0, note: "Last resort for very small PCs; noticeable quality loss" },
];

pub const NATIVE_PACK: Pack = Pack { id: "native", label: "Native 4-bit", hot_bpw: 4.25, cold_bpw: 4.25, body_bpw: 5.5, rank: 3, note: "Official MXFP4 release" };
