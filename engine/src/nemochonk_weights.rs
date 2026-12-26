//! Read-only tensor access and the NemoChonk projection interface.
use crate::nemochonk_router::RoutedExpert;
use crate::{gguf, kernels, os::MappedFile, quant};
use std::{collections::HashMap, path::Path};

pub struct WeightStore {
    directory: gguf::Model,
    maps: Vec<MappedFile>,
    index: HashMap<String, (usize, usize)>,
}

impl WeightStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        let directory = gguf::Model::open(path)?;
        if !directory.missing.is_empty() || directory.shards.iter().any(|s| !s.complete) {
            return Err("incomplete GGUF model or missing shard".into());
        }
        let mut index = HashMap::new();
        let mut maps = Vec::with_capacity(directory.shards.len());
        for (shard, entry) in directory.shards.iter().enumerate() {
            if entry.path.extension().is_some_and(|ext| ext == "part") {
                return Err("incomplete GGUF download (.part)".into());
            }
            let map = MappedFile::open(&entry.path)?;
            if u64::try_from(map.bytes().len()).ok() != Some(entry.file_len) {
                return Err(format!(
                    "{} changed size while opening",
                    entry.path.display()
                ));
            }
            for (i, tensor) in entry.tensors.iter().enumerate() {
                if index.insert(tensor.name.clone(), (shard, i)).is_some() {
                    return Err(format!("duplicate GGUF tensor {}", tensor.name));
                }
            }
            maps.push(map);
        }
        if index.is_empty() {
            return Err("GGUF has no weight tensors".into());
        }
        Ok(Self {
            directory,
            maps,
            index,
        })
    }

    pub fn directory(&self) -> &gguf::Model {
        &self.directory
    }

    pub fn tensor(&self, name: &str) -> Result<Tensor<'_>, String> {
        let &(shard, tensor) = self
            .index
            .get(name)
            .ok_or_else(|| format!("missing GGUF tensor {name}"))?;
        let shard_dir = &self.directory.shards[shard];
        let info = &shard_dir.tensors[tensor];
        let start = shard_dir
            .data_offset
            .checked_add(info.offset)
            .and_then(|v| usize::try_from(v).ok());
        let end = start.and_then(|start| start.checked_add(usize::try_from(info.n_bytes).ok()?));
        let bytes = start
            .zip(end)
            .and_then(|(start, end)| self.maps[shard].bytes().get(start..end))
            .ok_or_else(|| format!("{}: tensor data outside mapped file", info.name))?;
        Tensor::new(info, bytes)
    }
}

pub struct Tensor<'a> {
    name: &'a str,
    bytes: &'a [u8],
    ty: u32,
    columns: usize,
    rows: usize,
    planes: usize,
    row_bytes: usize,
}

/// The scalar graph owns all state. A backend may accelerate individual
/// matrix-vector products using an exact tensor plane from this weight store.
pub trait MatVec {
    fn mul(
        &mut self,
        tensor: &Tensor<'_>,
        plane: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String>;

    fn batches_expert_ups(&self) -> bool {
        false
    }

    /// Batch only a consecutive already-resident prefix from this tensor.
    /// Return zero to leave all projections to the original scalar order.
    fn resident_expert_ups(
        &mut self,
        _tensor: &Tensor<'_>,
        _routes: &[RoutedExpert],
        _input: &[f32],
        _out: &mut Vec<f32>,
    ) -> Result<usize, String> {
        Ok(0)
    }
}

pub struct CpuMatVec;

impl MatVec for CpuMatVec {
    fn mul(
        &mut self,
        tensor: &Tensor<'_>,
        plane: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        tensor.mul(plane, x, out)
    }
}

impl<'a> Tensor<'a> {
    pub(crate) fn new(info: &'a gguf::TensorInfo, bytes: &'a [u8]) -> Result<Self, String> {
        let dim = |i: usize| -> Option<usize> {
            usize::try_from(*info.dims.get(i).unwrap_or(&1))
                .ok()
                .filter(|&n| n > 0)
        };
        let shape = || format!("{}: unsupported tensor shape {:?}", info.name, info.dims);
        let (columns, rows, planes) = (
            dim(0).ok_or_else(shape)?,
            dim(1).ok_or_else(shape)?,
            dim(2).ok_or_else(shape)?,
        );
        if info
            .dims
            .get(3..)
            .is_some_and(|tail| tail.iter().any(|&d| d != 1))
        {
            return Err(shape());
        }
        let ty = info.ggml_type;
        let (_, blk, size) = gguf::type_info(ty)
            .filter(|_| quant::supported(ty))
            .ok_or_else(|| format!("{}: unsupported tensor type {ty}", info.name))?;
        let (blk, size) = (blk as usize, size as usize);
        let row_bytes = (columns / blk).checked_mul(size).ok_or_else(shape)?;
        if columns % blk != 0
            || row_bytes
                .checked_mul(rows)
                .and_then(|v| v.checked_mul(planes))
                != Some(bytes.len())
        {
            return Err(shape());
        }
        Ok(Self {
            name: &info.name,
            bytes,
            ty,
            columns,
            rows,
            planes,
            row_bytes,
        })
    }

    pub fn name(&self) -> &str {
        self.name
    }
    pub fn ty(&self) -> u32 {
        self.ty
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn planes(&self) -> usize {
        self.planes
    }
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn plane_bytes(&self, plane: usize) -> Result<&'a [u8], String> {
        if plane >= self.planes {
            return Err(format!("{}: plane index out of range", self.name));
        }
        let size = self.rows * self.row_bytes;
        let start = plane * size;
        Ok(&self.bytes[start..start + size])
    }

    pub fn validate_mul(&self, plane: usize, x: &[f32], out: &[f32]) -> Result<(), String> {
        if plane >= self.planes || x.len() != self.columns || out.len() != self.rows {
            return Err(format!(
                "{}: plane or matrix-vector shape mismatch",
                self.name
            ));
        }
        Ok(())
    }

    pub fn row_into(&self, plane: usize, row: usize, out: &mut [f32]) -> Result<(), String> {
        if plane >= self.planes || row >= self.rows || out.len() != self.columns {
            return Err(format!("{}: row or output shape mismatch", self.name));
        }
        let start = (plane * self.rows + row) * self.row_bytes;
        quant::dequantize(
            self.ty,
            &self.bytes[start..start + self.row_bytes],
            self.columns,
            out,
        )
    }

    /// Fast CPU fallback for a native packed routed plane, with no activation
    /// requantization. Other weights and CPUs keep the reference path.
    pub(crate) fn try_mul_packed_expert(&self, expert: usize, x: &[f32], out: &mut [f32]) -> Result<bool, String> {
        let dot = match self.ty {
            10 => kernels::dot_nano_q2k,
            39 => kernels::dot_nano_mxfp4,
            _ => return Ok(false),
        };
        if !kernels::supports_nd_packed_experts() {
            return Ok(false);
        }
        self.validate_mul(expert, x, out)?;
        let bytes = self.plane_bytes(expert)?;
        for (dst, row) in out.iter_mut().zip(bytes.chunks_exact(self.row_bytes)) {
            // Admitted quantized rows match the activation width; AVX2/FMA
            // support was checked above.
            *dst = unsafe { dot(row, x) };
        }
        Ok(true)
    }

    /// Matrix-vector multiplication for the chosen expert plane (0 for non-MoE).
    /// Exact reference: do not quantize the input activations for dot products.
    pub fn mul(&self, expert: usize, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        self.validate_mul(expert, x, out)?;
        let bytes = self.plane_bytes(expert)?;
        let mut scratch = Vec::new();
        for (dst, row) in out.iter_mut().zip(bytes.chunks_exact(self.row_bytes)) {
            *dst = kernels::dot_row(self.ty, row, x, None, &mut scratch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn fixture(truncated: bool) -> Fixture {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend(1_u64.to_le_bytes()); // one tensor
        bytes.extend(0_u64.to_le_bytes()); // no metadata required to test row walking
        bytes.extend(4_u64.to_le_bytes());
        bytes.extend(b"proj");
        bytes.extend(3_u32.to_le_bytes());
        for d in [2_u64, 2, 2] {
            bytes.extend(d.to_le_bytes());
        }
        bytes.extend(0_u32.to_le_bytes()); // F32
        bytes.extend(0_u64.to_le_bytes()); // first offset
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        for v in [1_f32, 2.0, -3.0, 4.0, 5.0, -1.0, 7.0, 2.0] {
            bytes.extend(v.to_le_bytes());
        }
        if truncated {
            bytes.pop();
        }
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "lmx-nemochonk-weights-{}-{n}.gguf",
            std::process::id()
        ));
        std::fs::File::create_new(&path)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        Fixture(path)
    }

    #[test]
    fn multiplies_from_the_requested_expert_plane() {
        let file = fixture(false);
        let store = WeightStore::open(&file.0).unwrap();
        assert_eq!(store.directory().shards.len(), 1);
        let tensor = store.tensor("proj").unwrap();
        let mut out = [0.0; 2];
        tensor.row_into(1, 1, &mut out).unwrap();
        assert_eq!(out, [7.0, 2.0]);
        tensor.mul(0, &[2.0, 3.0], &mut out).unwrap();
        assert_eq!(out, [8.0, 6.0]);
        tensor.mul(1, &[2.0, 3.0], &mut out).unwrap();
        assert_eq!(out, [7.0, 20.0]);
        assert!(tensor.mul(2, &[2.0, 3.0], &mut out).is_err());
        assert_eq!(out, [7.0, 20.0]);
    }

    #[test]
    fn packed_expert_fallback_matches_dequantized_reference() {
        if !crate::kernels::supports_nd_packed_experts() {
            return;
        }
        for (ty, block_cols, block_bytes) in [(10, 256, 84), (39, 32, 17)] {
            let cols = block_cols * 4;
            let bytes: Vec<u8> = (0..6 * block_bytes * 4).map(|i| {
                let offset = i % block_bytes;
                if ty == 10 && offset >= 80 {
                    [0x00, 0x2c, 0x00, 0x28][offset - 80]
                } else if ty == 39 && offset == 0 {
                    120 + (i / block_bytes % 10) as u8
                } else {
                    (i * 47 + 113 * (i / block_bytes) + 9) as u8
                }
            }).collect();
            let info = gguf::TensorInfo { name: "blk.0.ffn_up_exps.weight".into(), ggml_type: ty, dims: vec![cols as u64, 3, 2], offset: 0, n_elements: 6 * cols as u64, n_bytes: bytes.len() as u64 };
            let tensor = Tensor::new(&info, &bytes).unwrap();
            let input: Vec<f32> = (0..cols).map(|i| ((i * 23 % 61) as f32 - 27.) / 24.).collect();
            for plane in 0..2 {
                let mut expected = [0.; 3];
                let mut actual = [f32::NAN; 3];
                tensor.mul(plane, &input, &mut expected).unwrap();
                assert!(tensor.try_mul_packed_expert(plane, &input, &mut actual).unwrap());
                for (want, got) in expected.into_iter().zip(actual) {
                    assert!((want - got).abs() <= 5e-5 * want.abs().max(1.), "ty={ty}, plane={plane}, {want} vs {got}");
                }
            }
            assert!(tensor.try_mul_packed_expert(2, &input, &mut [0.; 3]).is_err());
        }
    }

    #[test]
    fn refuses_to_map_truncated_data() {
        let file = fixture(true);
        assert!(!gguf::Gguf::open(&file.0).unwrap().complete);
        let error = WeightStore::open(&file.0).err().unwrap();
        assert!(error.contains("incomplete"), "{error}");
    }
}
