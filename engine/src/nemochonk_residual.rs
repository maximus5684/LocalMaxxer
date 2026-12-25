//! CPU reference for the released Nano checkpoint's static residual streams.
//!
//! The trunk repeats an embedding across three streams. Each sublayer reads
//! a weighted stream sum followed by RMS normalization, then writes
//! `mix · previous_streams + write · update` simultaneously. MoE takes its
//! shortcut read before the corresponding attention write.

const STREAMS: usize = 3;

pub struct WideResidual {
    streams: [Vec<f32>; STREAMS],
    next: [Vec<f32>; STREAMS],
}

impl WideResidual {
    pub fn from_embedding(embedding: &[f32]) -> Result<Self, &'static str> {
        if embedding.is_empty() {
            return Err("empty embedding");
        }
        Ok(Self {
            streams: std::array::from_fn(|_| embedding.to_vec()),
            next: std::array::from_fn(|_| vec![0.0; embedding.len()]),
        })
    }

    pub fn read_norm(
        &self,
        read: &[f32; STREAMS],
        norm: &[f32],
        epsilon: f32,
        dst: &mut [f32],
    ) -> Result<(), &'static str> {
        let width = self.streams[0].len();
        if dst.len() != width || norm.len() != width {
            return Err("residual read width mismatch");
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err("invalid residual RMS epsilon");
        }
        let mut sum_sq = 0.0_f64;
        for (i, out) in dst.iter_mut().enumerate() {
            *out = read.iter().zip(&self.streams).map(|(w, v)| w * v[i]).sum();
            sum_sq += f64::from(*out).powi(2);
        }
        let inverse_rms = (sum_sq / width as f64 + f64::from(epsilon)).sqrt().recip() as f32;
        for (out, &w) in dst.iter_mut().zip(norm) {
            *out *= inverse_rms * w;
        }
        Ok(())
    }

    /// `mix[output_stream][input_stream]` matches the GGUF matrix's row order.
    pub fn write(
        &mut self,
        mix: &[[f32; STREAMS]; STREAMS],
        write: &[f32; STREAMS],
        update: &[f32],
    ) -> Result<(), &'static str> {
        if update.len() != self.streams[0].len() {
            return Err("residual write width mismatch");
        }
        for (j, next) in self.next.iter_mut().enumerate() {
            for (i, (out, &delta)) in next.iter_mut().zip(update).enumerate() {
                let old: f32 = mix[j]
                    .iter()
                    .zip(&self.streams)
                    .map(|(w, v)| w * v[i])
                    .sum();
                *out = old + write[j] * delta;
            }
        }
        std::mem::swap(&mut self.streams, &mut self.next);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY: [[f32; STREAMS]; STREAMS] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    #[test]
    fn starts_with_the_embedding_in_every_stream() {
        let state = WideResidual::from_embedding(&[2.0, -1.0]).unwrap();
        for read in IDENTITY {
            let mut out = [0.0; 2];
            // RMS denominator is sqrt((4+1)/2 + 1.5) = 2.
            state.read_norm(&read, &[1.0; 2], 1.5, &mut out).unwrap();
            assert_eq!(out, [1.0, -0.5]);
        }
    }

    #[test]
    fn reads_the_mixed_streams_then_applies_per_channel_rms_weights() {
        let mut state = WideResidual::from_embedding(&[2.0, -1.0]).unwrap();
        // Next streams are [6,-3], [8,7], and [-5,-3], all reading old streams.
        let mix = [[1.0, 2.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
        state.write(&mix, &[0.0, 2.0, -1.0], &[3.0, 4.0]).unwrap();
        let mut out = [0.0; 2];
        // [6,-3] + 2*[-5,-3] = [-4,-9]. Denominator is sqrt(48.5+0.5) = 7.
        state
            .read_norm(&[1.0, 0.0, 2.0], &[1.0, -2.0], 0.5, &mut out)
            .unwrap();
        assert!((out[0] - (-4.0 / 7.0)).abs() < 1e-6);
        assert!((out[1] - (18.0 / 7.0)).abs() < 1e-6);
        // The second write consumes the previous write's state, not the embedding.
        state
            .write(&IDENTITY, &[1.0, 0.0, 0.0], &[0.0, 1.0])
            .unwrap();
        state
            .read_norm(&[1.0, 0.0, 0.0], &[1.0; 2], 5.0, &mut out)
            .unwrap();
        assert!((out[0] - 1.2).abs() < 1e-6);
        assert!((out[1] - (-0.4)).abs() < 1e-6);
    }

    #[test]
    fn rejects_mismatched_update_without_changing_streams() {
        let mut state = WideResidual::from_embedding(&[2.0, -1.0]).unwrap();
        assert!(state.write(&IDENTITY, &[1.0; STREAMS], &[5.0]).is_err());
        let mut out = [0.0; 2];
        state
            .read_norm(&IDENTITY[0], &[1.0; 2], 1.5, &mut out)
            .unwrap();
        assert_eq!(out, [1.0, -0.5]);
    }
}
