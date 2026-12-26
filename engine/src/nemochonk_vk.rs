//! Vulkan projection backend for the native Nano graph. Recurrent state,
//! attention, routing, normalization and residual updates stay on the CPU.
//! A session owns one fixed weight arena and admits routed planes on second use.
//! Set LMX_NANO_VULKAN_EXPERT_BATCH=1 at engine launch to opt into resident up-waves.

use crate::gpu::{self, Gpu, GpuWeight};
use crate::json::Json;
use crate::nemochonk::{self, Session};
use crate::nemochonk_router::RoutedExpert;
use crate::nemochonk_weights::{MatVec, Tensor, WeightStore};
use ash::vk;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const ARENA_ALIGN: u64 = 256;
// Vulkan guarantees at least this many workgroups along x. The baseline
// kernels dispatch one workgroup per row, including for large vocabularies.
const ROWS_PER_DISPATCH: usize = 65_535;
const MAX_UP_WAVE: usize = 10;

fn up_wave_capacity(tensor: &Tensor<'_>, output_width: usize, staging_width: usize) -> usize {
    if tensor.columns() > staging_width {
        return 0;
    }
    // A single contiguous readback may reuse the upload's staging range
    // after its transfer reads; it need not fit alongside the activation.
    output_width.min(staging_width) / tensor.rows()
}

fn routed(name: &str) -> bool {
    name.ends_with(".ffn_up_exps.weight") || name.ends_with(".ffn_down_exps.weight")
}

fn projection(name: &str) -> bool {
    if name == "output.weight" {
        return true;
    }
    let Some(suffix) = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .map(|(_, suffix)| suffix)
    else {
        return false;
    };
    matches!(
        suffix,
        "attn_q.weight"
            | "attn_k.weight"
            | "attn_v.weight"
            | "attn_output.weight"
            | "attn_gate.weight"
            | "ssm_alpha.weight"
            | "ssm_beta.weight"
            | "indexer.attn_k.weight"
            | "indexer.attn_q_b.weight"
            | "indexer.proj.weight"
            | "ffn_up.weight"
            | "ffn_down.weight"
            | "ffn_gate_inp.weight"
            | "ffn_latent_down.weight"
            | "ffn_latent_up.weight"
            | "ffn_up_exps.weight"
            | "ffn_down_exps.weight"
            | "ffn_up_shexp.weight"
            | "ffn_down_shexp.weight"
    )
}

fn aligned(bytes: u64) -> Option<u64> {
    Some(bytes.checked_add(ARENA_ALIGN - 1)? & !(ARENA_ALIGN - 1))
}

/// Match the exact allocations made by gpu::upload_weight in matvec mode.
/// Q8_0 is split into packed i8 codes and F32-expanded original FP16 scales.
/// The other accepted formats keep their original bytes, including Q2_K and
/// MXFP4. Unsupported dimensions stay on the existing native CPU path.
fn plane_cost(tensor: &Tensor<'_>) -> Option<u64> {
    let cols = tensor.columns() as u64;
    let rows = tensor.rows() as u64;
    let elements = cols.checked_mul(rows)?;
    // Bound all shader uint index arithmetic, including loop increments.
    if elements > u64::from(u32::MAX) || cols > i32::MAX as u64 || rows > i32::MAX as u64 {
        return None;
    }
    match tensor.ty() {
        0 | 10 | 39 => aligned((tensor.row_bytes() as u64).checked_mul(rows)?),
        30 if cols % 2 == 0 => aligned(elements.checked_mul(2)?),
        8 if cols % 32 == 0 => aligned(elements)?.checked_add(aligned(elements / 32 * 4)?),
        _ => None,
    }
}

struct Candidate {
    name: String,
    planes: usize,
    bytes_per_plane: u64,
}

fn candidates(store: &WeightStore) -> Result<(Vec<Candidate>, usize, usize), String> {
    let mut candidates = Vec::new();
    let mut input_width = 0;
    let mut output_width = 0;
    for (_, info) in store
        .directory()
        .tensors()
        .filter(|(_, info)| projection(&info.name))
    {
        let tensor = store.tensor(&info.name)?;
        let Some(bytes_per_plane) = plane_cost(&tensor) else {
            continue;
        };
        input_width = input_width.max(tensor.columns());
        output_width = output_width.max(tensor.rows());
        candidates.push(Candidate {
            name: info.name.clone(),
            planes: tensor.planes(),
            bytes_per_plane,
        });
    }
    candidates.sort_by(|a, b| a.name.cmp(&b.name));
    Ok((candidates, input_width, output_width))
}

struct Plan {
    core: BTreeSet<String>,
    expert_remaining: u64,
    arena_bytes: u64,
}

impl Plan {
    fn new(candidates: &[Candidate], available: u64) -> Self {
        let capacity = available & !(ARENA_ALIGN - 1);
        let mut core = BTreeSet::new();
        let mut remaining = capacity;
        // Give vocabulary placement first priority. Keep roughly a quarter
        // of the remaining capacity for routed planes, subject to their size.
        if let Some(head) = candidates.iter().find(|c| c.name == "output.weight") {
            if head.bytes_per_plane <= remaining {
                core.insert(head.name.clone());
                remaining -= head.bytes_per_plane;
            }
        }
        let expert_total = candidates
            .iter()
            .filter(|c| routed(&c.name) && c.bytes_per_plane <= remaining)
            .fold(0u64, |total, c| {
                total.saturating_add(c.bytes_per_plane.saturating_mul(c.planes as u64))
            });
        let reserve = expert_total.min((remaining / 4) & !(ARENA_ALIGN - 1));
        for candidate in candidates
            .iter()
            .filter(|c| !routed(&c.name) && c.name != "output.weight")
        {
            if candidate.bytes_per_plane <= remaining - reserve {
                core.insert(candidate.name.clone());
                remaining -= candidate.bytes_per_plane;
            }
        }
        let expert_remaining = expert_total.min(remaining);
        Self {
            core,
            expert_remaining,
            arena_bytes: capacity - remaining + expert_remaining,
        }
    }

    // None defers an eligible routed plane until it has completed a CPU call.
    fn admit(&mut self, tensor: &Tensor<'_>, seen: bool) -> Result<Option<u64>, &'static str> {
        let bytes = plane_cost(tensor).ok_or("unsupported_format_or_shape")?;
        if routed(tensor.name()) {
            if bytes > self.expert_remaining {
                return Err("expert_budget");
            }
            if !seen {
                return Ok(None);
            }
            self.expert_remaining -= bytes;
            Ok(Some(bytes))
        } else if tensor.planes() == 1 && self.core.contains(tensor.name()) {
            Ok(Some(bytes))
        } else {
            Err("core_budget")
        }
    }
}

pub(crate) trait ProjectionDevice {
    type Weight;

    fn upload(&mut self, tensor: &Tensor<'_>, plane: usize) -> Result<Self::Weight, String>;
    fn multiply(
        &mut self,
        weight: &Self::Weight,
        tensor: &Tensor<'_>,
        plane: usize,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String>;

    fn up_wave_limit(&self, tensor: &Tensor<'_>) -> usize;

    /// One device submission with one shared input and consecutive,
    /// nonoverlapping rows per weight in `out`.
    fn multiply_batch(
        &mut self,
        weights: &[(&Self::Weight, usize)],
        tensor: &Tensor<'_>,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String>;
}

enum Placement<W> {
    Pending,
    Device { weight: W, bytes: u64 },
    Cpu { reason: &'static str },
}

struct Plane<W> {
    placement: Placement<W>,
    source_type: u32,
    device_calls: u64,
    cpu_calls: u64,
}

pub(crate) struct Hybrid<D: ProjectionDevice> {
    device: D,
    plan: Plan,
    planes: BTreeMap<(String, usize), Plane<D::Weight>>,
    device_calls: u64,
    cpu_calls: u64,
    resident_bytes: u64,
    packed_cpu_calls: u64,
    packed_cpu: bool,
    batch_expert_ups: bool,
}

impl<D: ProjectionDevice> Hybrid<D> {
    fn new(device: D, plan: Plan) -> Self {
        Self {
            device,
            plan,
            planes: BTreeMap::new(),
            device_calls: 0,
            cpu_calls: 0,
            resident_bytes: 0,
            packed_cpu_calls: 0,
            packed_cpu: std::env::var_os("LMX_NANO_EXACT_CPU").is_none(),
            batch_expert_ups: false,
        }
    }
}

impl<D: ProjectionDevice> MatVec for Hybrid<D> {
    fn mul(
        &mut self,
        tensor: &Tensor<'_>,
        plane: usize,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        tensor.validate_mul(plane, input, out)?;
        let key = (tensor.name().to_owned(), plane);
        let entry = self.planes.entry(key).or_insert_with(|| Plane {
            placement: Placement::Pending,
            source_type: tensor.ty(),
            device_calls: 0,
            cpu_calls: 0,
        });
        if matches!(entry.placement, Placement::Pending) {
            entry.placement = match self.plan.admit(tensor, entry.cpu_calls > 0) {
                Ok(Some(bytes)) => {
                    if bytes > self.plan.arena_bytes - self.resident_bytes {
                        return Err(
                            "NemoChonk Vulkan placement exceeded fixed arena capacity".into()
                        );
                    }
                    let weight = self.device.upload(tensor, plane)?;
                    self.resident_bytes += bytes;
                    Placement::Device { weight, bytes }
                }
                Ok(None) => Placement::Pending,
                Err(reason) => Placement::Cpu { reason },
            };
        }
        match &entry.placement {
            Placement::Device { weight, .. } => {
                self.device
                    .multiply(weight, tensor, plane, input, out)
                    .map_err(|e| format!("{} plane {plane}: {e}", tensor.name()))?;
                if out.iter().any(|v| !v.is_finite()) {
                    return Err(format!(
                        "{} plane {plane}: non-finite Vulkan matvec output",
                        tensor.name()
                    ));
                }
                self.device_calls += 1;
                entry.device_calls += 1;
            }
            Placement::Pending | Placement::Cpu { .. } => {
                if self.packed_cpu && routed(tensor.name()) && tensor.try_mul_packed_expert(plane, input, out)? {
                    self.packed_cpu_calls += 1;
                } else {
                    tensor.mul(plane, input, out)?;
                }
                self.cpu_calls += 1;
                entry.cpu_calls += 1;
            }
        }
        Ok(())
    }

    fn batches_expert_ups(&self) -> bool {
        self.batch_expert_ups
    }

    fn resident_expert_ups(
        &mut self,
        tensor: &Tensor<'_>,
        routes: &[RoutedExpert],
        input: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<usize, String> {
        if !self.batch_expert_ups || !tensor.name().ends_with(".ffn_up_exps.weight") {
            return Ok(0);
        }
        let limit = routes
            .len()
            .min(MAX_UP_WAVE)
            .min(self.device.up_wave_limit(tensor));
        if limit < 2 {
            return Ok(0);
        }
        let mut key = (tensor.name().to_owned(), routes[0].expert_id);
        let resident = |key: &(String, usize)| match &self.planes.get(key)?.placement {
            Placement::Device { weight, .. } => Some(weight),
            _ => None,
        };
        let Some(first) = resident(&key) else {
            return Ok(0);
        };
        let mut batch = [(first, key.1); MAX_UP_WAVE];
        let mut count = 1;
        for route in &routes[1..limit] {
            key.1 = route.expert_id;
            let Some(weight) = resident(&key) else {
                break;
            };
            batch[count] = (weight, key.1);
            count += 1;
        }
        // Never call admit or skip over a cold route. Its up/down pair still
        // runs through the original scalar path in route order.
        if count < 2 {
            return Ok(0);
        }
        let width = tensor
            .rows()
            .checked_mul(count)
            .ok_or("expert up-wave size overflow")?;
        out.try_reserve(width.saturating_sub(out.len()))
            .map_err(|e| format!("expert up-wave host scratch: {e}"))?;
        out.resize(width, f32::NAN);
        out.fill(f32::NAN);
        self.device
            .multiply_batch(&batch[..count], tensor, input, out)
            .map_err(|e| format!("{} resident up-wave: {e}", tensor.name()))?;
        for (route, output) in routes[..count].iter().zip(out.chunks_exact(tensor.rows())) {
            if output.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "{} plane {}: non-finite Vulkan matvec output",
                    tensor.name(),
                    route.expert_id
                ));
            }
        }
        for route in &routes[..count] {
            key.1 = route.expert_id;
            self.planes
                .get_mut(&key)
                .expect("batched plane was resident")
                .device_calls += 1;
        }
        self.device_calls += count as u64;
        Ok(count)
    }
}

pub(crate) struct VulkanDevice {
    gpu: Gpu,
    index: usize,
    budget: u64,
    input_addr: u64,
    input_buffer: vk::Buffer,
    input_width: usize,
    output_addr: u64,
    output_buffer: vk::Buffer,
    output_width: usize,
    dispatches: u64,
    up_wave_submissions: u64,
    up_wave_projections: u64,
}

// The device, mapped staging memory and command buffers are owned by this
// value. All access is exclusive and each matvec or up-wave waits before
// returning; no pointer to mapped memory escapes the Gpu.
unsafe impl Send for VulkanDevice {}

impl ProjectionDevice for VulkanDevice {
    type Weight = GpuWeight;

    fn upload(&mut self, tensor: &Tensor<'_>, plane: usize) -> Result<GpuWeight, String> {
        gpu::upload_weight(
            &mut self.gpu,
            tensor.ty(),
            tensor.rows(),
            tensor.columns(),
            tensor.row_bytes(),
            tensor.plane_bytes(plane)?,
        )
        .map_err(|e| format!("{} plane {plane}: Vulkan upload: {e}", tensor.name()))
    }

    fn multiply(
        &mut self,
        weight: &GpuWeight,
        _: &Tensor<'_>,
        plane: usize,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        self.run_matvecs(&[(weight, plane)], input, out)
    }

    fn up_wave_limit(&self, tensor: &Tensor<'_>) -> usize {
        up_wave_capacity(tensor, self.output_width, self.gpu.matvec_staging_width())
    }

    fn multiply_batch(
        &mut self,
        weights: &[(&GpuWeight, usize)],
        tensor: &Tensor<'_>,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if weights.len() < 2 || weights.len() > self.up_wave_limit(tensor) {
            return Err("Vulkan up-wave does not fit one submission".into());
        }
        self.run_matvecs(weights, input, out)?;
        self.up_wave_submissions += 1;
        self.up_wave_projections += weights.len() as u64;
        if self.up_wave_submissions == 1 {
            eprintln!(
                "lmx: Nano Vulkan first resident expert up-wave completed ({} projections, one submission)",
                weights.len()
            );
        }
        Ok(())
    }
}

impl VulkanDevice {
    fn run_matvecs(
        &mut self,
        weights: &[(&GpuWeight, usize)],
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let rows = weights[0].0.rows;
        if rows.checked_mul(weights.len()) != Some(out.len())
            || input.len() > self.input_width
            || out.len() > self.output_width
            || weights
                .iter()
                .any(|(weight, _)| weight.rows != rows || weight.cols != input.len())
        {
            return Err("Vulkan scratch or weight shape mismatch".into());
        }
        if input.iter().any(|v| !v.is_finite()) {
            return Err("non-finite Vulkan matvec input".into());
        }
        // f32 has no padding. Shader buffers hold native F32 activations.
        let bytes = unsafe {
            std::slice::from_raw_parts(input.as_ptr().cast::<u8>(), std::mem::size_of_val(input))
        };
        self.gpu.stage(self.input_buffer, 0, &[bytes])?;
        self.gpu.begin_checked()?;
        // Detect unwritten output rows even on the first dispatch, and never
        // count them as successful GPU work. The copy and fill precede mv.
        self.gpu.fill_u32(
            self.output_buffer,
            (out.len() * 4) as u64,
            f32::NAN.to_bits(),
        );
        self.gpu.barrier();
        for (slot, &(weight, _)) in weights.iter().enumerate() {
            for first in (0..rows).step_by(ROWS_PER_DISPATCH) {
                gpu::mv(
                    &mut self.gpu,
                    weight,
                    self.input_addr,
                    self.output_addr + ((slot * rows + first) * 4) as u64,
                    first,
                    (rows - first).min(ROWS_PER_DISPATCH),
                    false,
                    1.0,
                );
            }
        }
        self.gpu.download_f32_into(self.output_buffer, 0, out)?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err("Vulkan matvec returned non-finite or unwritten rows".into());
        }
        self.dispatches += (weights.len() * rows.div_ceil(ROWS_PER_DISPATCH)) as u64;
        Ok(())
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        if self.up_wave_submissions != 0 {
            eprintln!(
                "lmx: Nano Vulkan resident expert up-wave totals: {} submissions, {} projections",
                self.up_wave_submissions, self.up_wave_projections
            );
        }
    }
}

pub(crate) type VulkanBackend = Hybrid<VulkanDevice>;
pub(crate) type VulkanSession = Session<VulkanBackend>;

impl VulkanBackend {
    fn from_store(store: &WeightStore, index: usize, budget: u64) -> Result<Self, String> {
        let (candidates, input_width, output_width) = candidates(store)?;
        if candidates.is_empty() {
            return Err("NemoChonk model has no supported Vulkan projections".into());
        }
        let mut gpu = Gpu::new_matvec(index, budget)?;
        let (input_addr, input_buffer) = gpu.buffer(input_width as u64 * 4)?;
        let (output_addr, output_buffer) = gpu.buffer(output_width as u64 * 4)?;
        let plan = Plan::new(&candidates, budget - gpu.allocated_bytes());
        if plan.arena_bytes == 0 {
            return Err(
                "NemoChonk Vulkan budget has no room for weight planes after staging and scratch"
                    .into(),
            );
        }
        gpu.reserve_matvec_arena(plan.arena_bytes)?;
        let device = VulkanDevice {
            gpu,
            index,
            budget,
            input_addr,
            input_buffer,
            input_width,
            output_addr,
            output_buffer,
            output_width,
            dispatches: 0,
            up_wave_submissions: 0,
            up_wave_projections: 0,
        };
        let mut backend = Self::new(device, plan);
        backend.batch_expert_ups =
            std::env::var_os("LMX_NANO_VULKAN_EXPERT_BATCH").is_some_and(|v| v == "1");
        if backend.batch_expert_ups {
            eprintln!("lmx: Nano Vulkan resident expert up-wave batching enabled");
        }
        Ok(backend)
    }

    pub(crate) fn device_label(&self) -> &str {
        &self.device.gpu.name
    }

    pub(crate) fn generation_counts(&self) -> [u64; 4] {
        [self.device_calls, self.device.dispatches, self.cpu_calls, self.packed_cpu_calls]
    }

    pub fn report(&self) -> Json {
        let completed = self.has_device_work();
        let backend = if completed {
            "nemochonk_vulkan_hybrid"
        } else if self.cpu_calls > 0 {
            "nemochonk_cpu_matvec_only"
        } else {
            "nemochonk_vulkan_pending"
        };
        self.placement_report(
            Json::obj()
                .set("backend", backend)
                .set("gpu_work_completed", completed)
                .set("device", &self.device.gpu.name)
                .set("device_index", self.device.index)
                .set("budget_bytes", self.device.budget)
                .set(
                    "memory_budget_scope",
                    "explicit_vk_device_memory_including_staging_and_scratch",
                )
                .set(
                    "allocated_vulkan_memory_bytes",
                    self.device.gpu.allocated_bytes(),
                )
                .set("gpu_dispatches", self.device.dispatches)
                .set("resident_expert_up_batch_enabled", self.batch_expert_ups)
                .set(
                    "resident_expert_up_batch_submissions",
                    self.device.up_wave_submissions,
                )
                .set(
                    "resident_expert_up_batched_projections",
                    self.device.up_wave_projections,
                ),
        )
    }

    fn has_device_work(&self) -> bool {
        self.device_calls > 0 && self.device.dispatches > 0
    }
}

impl<D: ProjectionDevice> Hybrid<D> {
    fn placement_report(&self, report: Json) -> Json {
        let mut gpu_expert_calls = 0;
        let mut cpu_expert_calls = 0;
        let mut gpu_expert_planes = 0;
        let mut cpu_expert_planes = 0;
        let mut gpu_planes = 0;
        let mut gpu_vocab_calls = 0;
        let mut cpu_vocab_calls = 0;
        let mut placements = Vec::new();
        for ((name, plane), entry) in &self.planes {
            let source = crate::gguf::type_info(entry.source_type).map_or("unknown", |t| t.0);
            if routed(name) {
                gpu_expert_calls += entry.device_calls;
                cpu_expert_calls += entry.cpu_calls;
            }
            if name == "output.weight" {
                gpu_vocab_calls += entry.device_calls;
                cpu_vocab_calls += entry.cpu_calls;
            }
            let mut item = Json::obj()
                .set("tensor", name)
                .set("plane", *plane)
                .set("source_format", source)
                .set("matvec_calls", entry.device_calls + entry.cpu_calls)
                .set("gpu_matvec_calls", entry.device_calls)
                .set("cpu_matvec_calls", entry.cpu_calls);
            match &entry.placement {
                Placement::Device { bytes, .. } => {
                    gpu_planes += 1;
                    if routed(name) {
                        gpu_expert_planes += 1;
                    }
                    item = item
                        .set("placement", "vulkan")
                        .set("resident_bytes", *bytes)
                        .set(
                            "weight_encoding",
                            if entry.source_type == 8 {
                                "original_q8_codes_f32_scales"
                            } else {
                                "original_packed"
                            },
                        );
                }
                Placement::Pending | Placement::Cpu { .. } => {
                    if routed(name) {
                        cpu_expert_planes += 1;
                    }
                    let reason = match &entry.placement {
                        Placement::Cpu { reason } => *reason,
                        _ => "expert_first_touch",
                    };
                    item = item.set("placement", "cpu_native").set("reason", reason);
                }
            }
            placements.push(item);
        }
        report
            .set("weight_arena_bytes", self.plan.arena_bytes)
            .set("resident_weight_bytes", self.resident_bytes)
            .set("placement_policy", "fixed_arena_second_use_routed_planes")
            .set("gpu_matvec_calls", self.device_calls)
            .set("cpu_matvec_calls", self.cpu_calls)
            .set("packed_cpu_matvec_calls", self.packed_cpu_calls)
            .set("gpu_vocab_matvec_calls", gpu_vocab_calls)
            .set("cpu_vocab_matvec_calls", cpu_vocab_calls)
            .set("gpu_resident_planes", gpu_planes)
            .set("gpu_routed_planes", gpu_expert_planes)
            .set("cpu_native_routed_planes", cpu_expert_planes)
            .set("gpu_routed_matvec_calls", gpu_expert_calls)
            .set("cpu_native_routed_matvec_calls", cpu_expert_calls)
            .set("requantized_gpu_planes", 0)
            .set("placements", placements)
    }
}

/// Open a selectable native session. Known prompt IDs can be checked before
/// Vulkan initialization; incremental callers may supply an empty slice.
pub(crate) fn open(
    path: &Path,
    capacity: usize,
    device_index: usize,
    budget_bytes: u64,
    preflight_ids: &[u32],
) -> Result<VulkanSession, String> {
    if budget_bytes == 0 {
        return Err("NemoChonk Vulkan requires a nonzero memory budget in bytes".into());
    }
    if preflight_ids.len() > capacity {
        return Err("NemoChonk Vulkan prompt exceeds session capacity".into());
    }
    Session::open_with_backend(path, capacity, |store, topology| {
        for &token in preflight_ids {
            if token as usize >= topology.vocabulary_size {
                return Err(format!(
                    "token ID {token} outside vocabulary of {}",
                    topology.vocabulary_size
                ));
            }
        }
        VulkanBackend::from_store(store, device_index, budget_bytes)
    })
}

/// The diagnostic requires completed device matvecs and publishes placement
/// evidence alongside the same fixed-ID logits structure as the CPU CLI.
pub(crate) fn logits(
    path: &Path,
    device_index: usize,
    budget_bytes: u64,
    ids: &[String],
) -> Result<Json, String> {
    let tokens = nemochonk::parse_ids(ids)?;
    let mut session = open(path, tokens.len(), device_index, budget_bytes, &tokens)?;
    let result = nemochonk::fixed_logits(&mut session, &tokens)?;
    if !session.backend().has_device_work() {
        return Err("NemoChonk Vulkan diagnostic completed without valid GPU matvec work".into());
    }
    Ok(result.set("vulkan", session.backend().report()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::TensorInfo;

    #[derive(Default)]
    struct CpuDevice {
        uploads: Vec<(String, usize)>,
        calls: u64,
        batches: Vec<usize>,
        scratch: Option<(usize, usize)>,
        omit_batch_tail: bool,
        fail: bool,
    }

    impl ProjectionDevice for CpuDevice {
        type Weight = (String, usize);

        fn upload(&mut self, tensor: &Tensor<'_>, plane: usize) -> Result<Self::Weight, String> {
            if self.fail {
                return Err("injected upload failure".into());
            }
            assert_eq!(
                tensor.plane_bytes(plane)?.len(),
                tensor.row_bytes() * tensor.rows()
            );
            let weight = (tensor.name().to_owned(), plane);
            self.uploads.push(weight.clone());
            Ok(weight)
        }

        fn multiply(
            &mut self,
            weight: &Self::Weight,
            tensor: &Tensor<'_>,
            plane: usize,
            input: &[f32],
            out: &mut [f32],
        ) -> Result<(), String> {
            assert_eq!(weight, &(tensor.name().to_owned(), plane));
            self.calls += 1;
            tensor.mul(plane, input, out)
        }

        fn up_wave_limit(&self, tensor: &Tensor<'_>) -> usize {
            self.scratch.map_or(MAX_UP_WAVE, |(output, staging)| {
                up_wave_capacity(tensor, output, staging)
            })
        }

        fn multiply_batch(
            &mut self,
            weights: &[(&Self::Weight, usize)],
            tensor: &Tensor<'_>,
            input: &[f32],
            out: &mut [f32],
        ) -> Result<(), String> {
            assert!(weights.len() >= 2);
            assert_eq!(out.len(), weights.len() * tensor.rows());
            self.batches.push(weights.len());
            let write_count = weights.len() - usize::from(self.omit_batch_tail);
            for (&(weight, plane), output) in weights[..write_count]
                .iter()
                .zip(out.chunks_exact_mut(tensor.rows()))
            {
                assert_eq!(weight, &(tensor.name().to_owned(), plane));
                tensor.mul(plane, input, output)?;
            }
            Ok(())
        }
    }

    fn info(name: &str, ty: u32, cols: u64, rows: u64, planes: u64) -> TensorInfo {
        let (_, block, bytes) = crate::gguf::type_info(ty).unwrap();
        TensorInfo {
            name: name.into(),
            dims: vec![cols, rows, planes],
            ggml_type: ty,
            offset: 0,
            n_elements: cols * rows * planes,
            n_bytes: cols / block * bytes * rows * planes,
        }
    }

    #[test]
    fn up_wave_stops_at_cold_plane_and_does_not_count_incomplete_results() {
        let info = info("blk.0.ffn_up_exps.weight", 0, 2, 2, 5);
        let bytes: Vec<_> = (1..=20).flat_map(|x| (x as f32).to_le_bytes()).collect();
        let tensor = Tensor::new(&info, &bytes).unwrap();
        let candidate = Candidate {
            name: info.name.clone(),
            planes: 5,
            bytes_per_plane: 256,
        };
        let mut backend = Hybrid::new(CpuDevice::default(), Plan::new(&[candidate], 1280));
        backend.batch_expert_ups = true;
        let input = [2.0, -1.0];
        let mut scalar = [0.0; 2];
        for plane in [0, 1, 3, 4] {
            for _ in 0..2 {
                backend.mul(&tensor, plane, &input, &mut scalar).unwrap();
            }
        }
        let routes = [4, 0, 2, 1, 3].map(|expert_id| RoutedExpert { expert_id, weight: 0.2 });
        let mut out = Vec::new();
        // Each of these limits independently rules out a pair. Neither case
        // reaches the device batch entry point or consumes any placement.
        for (output, staging) in [(3, 10), (10, 3), (10, 1)] {
            backend.device.scratch = Some((output, staging));
            assert_eq!(backend.resident_expert_ups(&tensor, &routes, &input, &mut out).unwrap(), 0);
        }
        assert!(out.is_empty() && backend.device.batches.is_empty());
        backend.device.scratch = Some((10, 10));
        assert_eq!(backend.resident_expert_ups(&tensor, &routes, &input, &mut out).unwrap(), 2);
        assert_eq!(out, [16.0, 18.0, 0.0, 2.0]);
        assert_eq!(backend.device.batches, [2]);
        assert_eq!(backend.device_calls, 6);
        assert_eq!(backend.cpu_calls, 4);
        assert_eq!(backend.plan.expert_remaining, 256);
        assert!(!backend.planes.contains_key(&(info.name.clone(), 2)));
        backend.mul(&tensor, 2, &input, &mut scalar).unwrap();
        assert_eq!(scalar, [8.0, 10.0]);
        assert_eq!(backend.cpu_calls, 5);
        assert_eq!(backend.plan.expert_remaining, 256);
        backend.device.omit_batch_tail = true;
        let err = backend.resident_expert_ups(&tensor, &routes, &input, &mut out).unwrap_err();
        assert!(err.contains("plane 0: non-finite"), "{err}");
        assert_eq!(backend.device_calls, 6);
        assert_eq!(backend.device.uploads.len(), 4);
    }

    #[test]
    fn exact_packed_costs_include_each_aligned_allocation() {
        // Q8 codes and expanded scales are separately aligned; the original
        // packed Q2_K and MXFP4 only need one arena slice (MXFP4 tail padded).
        for (ty, cols, rows, expected) in [
            (0, 32, 3, Some(512)),
            (30, 32, 3, Some(256)),
            (30, 3, 2, None),
            (8, 32, 9, Some(768)),
            (10, 256, 4, Some(512)),
            (39, 32, 17, Some(512)),
        ] {
            let info = info("blk.0.ffn_up_exps.weight", ty, cols, rows, 3);
            let bytes = vec![0; info.n_bytes as usize];
            let tensor = Tensor::new(&info, &bytes).unwrap();
            assert_eq!(plane_cost(&tensor), expected, "type {ty}");
        }
    }

    #[test]
    fn fixed_budget_admits_second_touch_before_earlier_cold_planes() {
        let head_info = info("output.weight", 0, 2, 2, 1);
        let info = info("blk.0.ffn_up_exps.weight", 0, 2, 2, 3);
        let values = [1.0f32, 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.];
        let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        let tensor = Tensor::new(&info, &bytes).unwrap();
        let candidates = [
            Candidate {
                name: "output.weight".into(),
                planes: 1,
                bytes_per_plane: 256,
            },
            Candidate {
                name: "blk.0.attn_q.weight".into(),
                planes: 1,
                bytes_per_plane: 512,
            },
            Candidate {
                name: tensor.name().into(),
                planes: 3,
                bytes_per_plane: 256,
            },
        ];
        let plan = Plan::new(&candidates, 1025);
        assert_eq!(plan.arena_bytes, 1024);
        assert_eq!(plan.expert_remaining, 256);
        assert!(plan.core.contains("output.weight"));
        assert!(plan.core.contains("blk.0.attn_q.weight"));
        let mut backend = Hybrid::new(CpuDevice::default(), plan);
        let input = [2.0, -1.0];
        let mut out = [0.0; 2];
        let mut expected = [0.0; 2];

        // Core projections still upload on their very first call.
        let head = Tensor::new(&head_info, &bytes[..16]).unwrap();
        backend.mul(&head, 0, &input, &mut out).unwrap();
        assert_eq!(backend.device.uploads, vec![(head_info.name.clone(), 0)]);

        // First touches consume no expert space. Plane 1 is a one-off; the
        // second selection of plane 2 wins the slot, ahead of planes 1 and 0.
        for plane in [1, 0, 2] {
            tensor.mul(plane, &input, &mut expected).unwrap();
            backend.mul(&tensor, plane, &input, &mut out).unwrap();
            assert_eq!(out, expected);
            assert_eq!(backend.resident_bytes, 256);
            assert_eq!(backend.plan.expert_remaining, 256);
            assert_eq!(backend.device.uploads.len(), 1);
        }
        let report = backend.placement_report(Json::obj());
        assert_eq!(report.num_of("gpu_routed_planes"), Some(0.0));
        assert_eq!(report.num_of("cpu_native_routed_matvec_calls"), Some(3.0));

        for plane in [2, 0, 2, 0, 2, 2] {
            tensor.mul(plane, &input, &mut expected).unwrap();
            backend.mul(&tensor, plane, &input, &mut out).unwrap();
            assert_eq!(out, expected);
        }
        assert_eq!(
            backend.device.uploads,
            vec![(head_info.name, 0), (info.name.clone(), 2)]
        );
        assert_eq!(backend.device.calls, 5);
        assert_eq!(backend.device_calls, 5);
        assert_eq!(backend.cpu_calls, 5);
        assert_eq!(backend.resident_bytes, 512);
        assert_eq!(backend.plan.expert_remaining, 0);
        assert!(backend.mul(&tensor, 3, &input, &mut out).is_err());
        assert_eq!(backend.planes.len(), 4);

        let report = backend.placement_report(Json::obj());
        assert_eq!(report.num_of("gpu_vocab_matvec_calls"), Some(1.0));
        assert_eq!(report.num_of("gpu_routed_planes"), Some(1.0));
        assert_eq!(report.num_of("cpu_native_routed_planes"), Some(2.0));
        assert_eq!(report.num_of("gpu_routed_matvec_calls"), Some(4.0));
        assert_eq!(report.num_of("cpu_native_routed_matvec_calls"), Some(5.0));
        let placements = report.get("placements").unwrap().as_arr().unwrap();
        let hot = placements
            .iter()
            .find(|item| item.num_of("plane") == Some(2.0))
            .unwrap();
        assert_eq!(hot.str_of("placement"), Some("vulkan"));
        assert_eq!(hot.num_of("matvec_calls"), Some(5.0));
        assert_eq!(hot.num_of("cpu_matvec_calls"), Some(1.0));
        assert_eq!(hot.num_of("gpu_matvec_calls"), Some(4.0));
        assert!(matches!(
            backend.planes[&(info.name.clone(), 1)].placement,
            Placement::Pending
        ));
        assert!(matches!(
            backend.planes[&(info.name.clone(), 0)].placement,
            Placement::Cpu {
                reason: "expert_budget"
            }
        ));

        let mut cold = Hybrid::new(CpuDevice::default(), Plan::new(&candidates, 0));
        cold.mul(&tensor, 1, &input, &mut out).unwrap();
        tensor.mul(1, &input, &mut expected).unwrap();
        assert_eq!(out, expected);
        assert_eq!(cold.device_calls, 0);
        assert_eq!(cold.cpu_calls, 1);
        assert_eq!(cold.resident_bytes, 0);
        assert!(cold.device.uploads.is_empty());

        let mut failed = Hybrid::new(
            CpuDevice {
                fail: true,
                ..Default::default()
            },
            Plan::new(&candidates, 1024),
        );
        failed.mul(&tensor, 1, &input, &mut out).unwrap();
        assert_eq!(failed.plan.expert_remaining, 256);
        assert_eq!(
            failed.mul(&tensor, 1, &input, &mut out).unwrap_err(),
            "injected upload failure"
        );
        assert_eq!(failed.device_calls, 0);
        assert_eq!(failed.cpu_calls, 1);
        assert_eq!(failed.resident_bytes, 0);
        assert!(failed.device.uploads.is_empty());
    }

    #[test]
    fn packed_routed_planes_keep_their_native_values_on_cold_fallback() {
        let mut mx = vec![128u8];
        mx.extend([0x21; 16]); // E8M0 scale 1; low/high values 1, 2
        mx.push(129);
        mx.extend([0x9c; 16]); // E8M0 scale 2; low/high values -4, -1
        let mut q2 = Vec::new();
        for code in [0x55, 0xff] {
            q2.extend([0x21; 16]); // local scale 1, min 2
            q2.extend([code; 64]);
            q2.extend(0x4000_u16.to_le_bytes()); // d = 2
            q2.extend(0x3800_u16.to_le_bytes()); // dmin = 0.5
        }
        for (ty, cols, bytes, expected) in
            [(39, 32, mx, [48.0, -160.0]), (10, 256, q2, [256.0, 1280.0])]
        {
            let info = info("blk.0.ffn_down_exps.weight", ty, cols, 1, 2);
            let tensor = Tensor::new(&info, &bytes).unwrap();
            let candidates = [Candidate {
                name: info.name.clone(),
                planes: 2,
                bytes_per_plane: plane_cost(&tensor).unwrap(),
            }];
            let mut backend = Hybrid::new(CpuDevice::default(), Plan::new(&candidates, 256));
            let input = vec![1.0; cols as usize];
            for plane in [0, 1, 1, 0] {
                let mut out = [0.0];
                backend.mul(&tensor, plane, &input, &mut out).unwrap();
                assert_eq!(out, [expected[plane]]);
            }
            assert_eq!(backend.device.uploads, vec![(info.name.clone(), 1)]);
            assert_eq!(backend.device_calls, 1);
            assert_eq!(backend.cpu_calls, 3);
            assert_eq!(backend.resident_bytes, 256);
        }
    }

    #[test]
    fn missing_budget_fails_before_opening_a_model_or_device() {
        let error = logits(Path::new("missing.gguf"), 0, 0, &["1".into()]).unwrap_err();
        assert!(error.contains("nonzero memory budget"));
    }

    #[test]
    #[ignore = "requires LMX_NEMOCHONK_REFERENCE_GGUF"]
    fn injected_backend_runs_the_full_fixed_id_graph_and_mixed_placement() {
        let path =
            std::path::PathBuf::from(std::env::var_os("LMX_NEMOCHONK_REFERENCE_GGUF").unwrap());
        let tokens = [
            1, 259, 102, 35, 103, 104, 105, 35, 106, 107, 108, 175, 91, 137, 76, 232, 1, 106, 154,
        ];
        let mut cpu = Session::open(&path, tokens.len()).unwrap();
        let expected = nemochonk::fixed_logits(&mut cpu, &tokens).unwrap();
        let cap = 256 * 1024;
        let mut session = Session::open_with_backend(&path, tokens.len(), |store, _| {
            let (candidates, _, _) = candidates(store)?;
            Ok(Hybrid::new(
                CpuDevice::default(),
                Plan::new(&candidates, cap),
            ))
        })
        .unwrap();
        let actual = nemochonk::fixed_logits(&mut session, &tokens).unwrap();
        assert_eq!(actual, expected);
        let backend = session.backend();
        assert!(backend.device_calls > 0 && backend.cpu_calls > 0);
        assert!(
            backend.resident_bytes <= backend.plan.arena_bytes && backend.plan.arena_bytes <= cap
        );
        assert!(backend.planes.iter().any(|((name, _), entry)| routed(name)
            && entry.device_calls > 0
            && entry.cpu_calls == 1
            && matches!(entry.placement, Placement::Device { .. })));
        assert!(backend.planes.iter().any(|((name, _), entry)| routed(name)
            && matches!(entry.placement, Placement::Pending | Placement::Cpu { .. })));
        for name in [
            "output.weight",
            "blk.0.ssm_beta.weight",
            "blk.0.ffn_up.weight",
            "blk.3.attn_output.weight",
            "blk.3.indexer.attn_q_b.weight",
            "blk.3.ffn_gate_inp.weight",
            "blk.3.ffn_latent_down.weight",
            "blk.3.ffn_up_shexp.weight",
        ] {
            assert!(
                backend.planes.contains_key(&(name.to_owned(), 0)),
                "missing graph projection {name}"
            );
        }
        assert!(matches!(
            backend.planes[&("output.weight".into(), 0)].placement,
            Placement::Device { .. }
        ));
        eprintln!("CPU-injected backend: {} simulated device calls, {} native CPU calls, {} of {} planned arena bytes resident", backend.device_calls, backend.cpu_calls, backend.resident_bytes, backend.plan.arena_bytes);
    }

    #[test]
    #[ignore = "requires LMX_NEMOCHONK_REFERENCE_GGUF"]
    fn session_batches_resident_expert_ups_without_changing_logits_or_placement() {
        let path =
            std::path::PathBuf::from(std::env::var_os("LMX_NEMOCHONK_REFERENCE_GGUF").unwrap());
        let tokens = [
            1, 259, 102, 35, 103, 104, 105, 35, 106, 107, 108, 175, 91, 137, 76, 232, 1, 106, 154,
        ];
        for cap in [256 * 1024, 2 * 1024 * 1024] {
            let open_session = |batch_expert_ups| {
                Session::open_with_backend(&path, tokens.len(), |store, _| {
                    let (candidates, _, output_width) = candidates(store)?;
                    let device = CpuDevice {
                        scratch: Some((output_width, 8_192)),
                        ..CpuDevice::default()
                    };
                    let mut backend = Hybrid::new(device, Plan::new(&candidates, cap));
                    backend.batch_expert_ups = batch_expert_ups;
                    Ok(backend)
                })
                .unwrap()
            };
            let mut scalar = open_session(false);
            let mut candidate = open_session(true);
            let expected = nemochonk::fixed_logits(&mut scalar, &tokens).unwrap();
            let actual = nemochonk::fixed_logits(&mut candidate, &tokens).unwrap();
            assert_eq!(actual, expected);
            let (scalar, candidate) = (scalar.backend(), candidate.backend());
            assert_eq!(candidate.device.uploads, scalar.device.uploads);
            assert_eq!(
                candidate.placement_report(Json::obj()),
                scalar.placement_report(Json::obj())
            );
            assert_eq!(candidate.plan.expert_remaining, scalar.plan.expert_remaining);
            assert_eq!(scalar.device_calls, scalar.device.calls);
            let batched: usize = candidate.device.batches.iter().sum();
            assert_eq!(candidate.device_calls - candidate.device.calls, batched as u64);
            assert!(batched >= 2, "normal Session did not send resident expert ups to the batched device boundary at cap {cap}");
            eprintln!(
                "arena cap {cap}: {} injected batch submissions covered {batched} routed up projections",
                candidate.device.batches.len()
            );
        }
    }
}
