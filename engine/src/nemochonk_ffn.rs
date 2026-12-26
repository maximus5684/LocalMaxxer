//! Scalar CPU composition of Nano's gateless dense and latent/shared FFNs.

use crate::nemochonk_router::{select_routed_experts, RoutedExpert, RouterError};

/// Identifies a matrix in the current block. Expert IDs are checkpoint IDs,
/// independent of the rank slots returned by the router.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matrix {
    DenseUp,
    DenseDown,
    Router,
    LatentLower,
    LatentUpper,
    ExpertUp(usize),
    ExpertDown(usize),
    SharedUp,
    SharedDown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeShape {
    pub model_width: usize,
    pub latent_width: usize,
    pub expert_width: usize,
    pub shared_width: usize,
    pub expert_count: usize,
    pub top_k: usize,
}

#[derive(Debug, PartialEq)]
pub enum FfnError<E> {
    InvalidShape,
    InvalidParameter,
    NonFinite,
    Allocation,
    Router(RouterError),
    Linear { matrix: Matrix, source: E },
}

pub(crate) trait FfnProjection<E> {
    fn project(&mut self, matrix: Matrix, input: &[f32], out: &mut [f32]) -> Result<(), E>;

    /// Optionally fill `out` with a prefix of already-resident expert ups in
    /// rank order. Zero leaves the next route entirely on the scalar path.
    fn resident_expert_ups(
        &mut self,
        _routes: &[RoutedExpert],
        _input: &[f32],
        _out: &mut Vec<f32>,
    ) -> Result<usize, E> {
        Ok(0)
    }
}

impl<E, F: FnMut(Matrix, &[f32], &mut [f32]) -> Result<(), E>> FfnProjection<E> for F {
    fn project(&mut self, matrix: Matrix, input: &[f32], out: &mut [f32]) -> Result<(), E> {
        self(matrix, input, out)
    }
}

/// Reusable, single-token scratch. Expert downs run one at a time; only a
/// backend using a resident up-wave grows the extra host scratch.
#[derive(Default)]
pub struct FfnWorkspace {
    logits: Vec<f32>,
    latent: Vec<f32>,
    combined: Vec<f32>,
    expert_output: Vec<f32>,
    expert_ups: Vec<f32>,
    hidden: Vec<f32>,
    result: Vec<f32>,
    shared: Vec<f32>,
}

fn resize<E>(buffer: &mut Vec<f32>, width: usize) -> Result<(), FfnError<E>> {
    if width > buffer.len() {
        buffer
            .try_reserve(width - buffer.len())
            .map_err(|_| FfnError::Allocation)?;
    }
    buffer.resize(width, 0.0);
    Ok(())
}

fn check_finite<E>(values: &[f32]) -> Result<(), FfnError<E>> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(FfnError::NonFinite)
    }
}

fn project<E>(
    linear: &mut impl FfnProjection<E>,
    matrix: Matrix,
    input: &[f32],
    output: &mut [f32],
) -> Result<(), FfnError<E>> {
    // Detect incomplete writes as well as nonfinite backend results.
    output.fill(f32::NAN);
    linear
        .project(matrix, input, output)
        .map_err(|source| FfnError::Linear { matrix, source })?;
    check_finite(output)
}

fn activate(hidden: &mut [f32]) {
    // Nano params and pinned llama.cpp b13713 use a tanh soft clamp of 16
    // before ReLU and square, matching Caldera's CPU native expert kernel.
    const CAP: f32 = 16.0;
    for value in hidden {
        let positive = (CAP * (*value / CAP).tanh()).max(0.0);
        *value = positive * positive;
    }
}

impl FfnWorkspace {
    /// Dense FFN on the normalized FFN input. Publishes output on success.
    pub(crate) fn dense<E>(
        &mut self,
        model_width: usize,
        hidden_width: usize,
        input: &[f32],
        output: &mut [f32],
        linear: &mut impl FfnProjection<E>,
    ) -> Result<(), FfnError<E>> {
        if model_width == 0
            || hidden_width == 0
            || input.len() != model_width
            || output.len() != model_width
        {
            return Err(FfnError::InvalidShape);
        }
        check_finite(input)?;
        resize(&mut self.hidden, hidden_width)?;
        resize(&mut self.result, model_width)?;
        project(linear, Matrix::DenseUp, input, &mut self.hidden)?;
        activate(&mut self.hidden);
        project(linear, Matrix::DenseDown, &self.hidden, &mut self.result)?;
        output.copy_from_slice(&self.result);
        Ok(())
    }

    /// Latent MoE on the normalized pre-attention shortcut and shared expert
    /// on the normalized post-attention FFN read. The caller supplies both
    /// reads, the router correction bias and the latent RMS weight/epsilon.
    /// Publishes the combined model-width output on success.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe<E>(
        &mut self,
        shape: MoeShape,
        shortcut: &[f32],
        shared_input: &[f32],
        correction_bias: &[f32],
        routed_scale: f32,
        latent_norm: &[f32],
        epsilon: f32,
        output: &mut [f32],
        linear: &mut impl FfnProjection<E>,
    ) -> Result<(), FfnError<E>> {
        let MoeShape {
            model_width,
            latent_width,
            expert_width,
            shared_width,
            expert_count,
            top_k,
        } = shape;
        if model_width == 0
            || latent_width == 0
            || expert_width == 0
            || shared_width == 0
            || top_k == 0
            || top_k > expert_count
            || shortcut.len() != model_width
            || shared_input.len() != model_width
            || output.len() != model_width
            || correction_bias.len() != expert_count
            || latent_norm.len() != latent_width
        {
            return Err(FfnError::InvalidShape);
        }
        if !epsilon.is_finite() || epsilon <= 0.0 || !routed_scale.is_finite() || routed_scale < 0.0
        {
            return Err(FfnError::InvalidParameter);
        }
        check_finite(shortcut)?;
        check_finite(shared_input)?;
        check_finite(correction_bias)?;
        check_finite(latent_norm)?;
        resize(&mut self.logits, expert_count)?;
        resize(&mut self.latent, latent_width)?;
        resize(&mut self.combined, latent_width)?;
        resize(&mut self.expert_output, latent_width)?;
        resize(&mut self.hidden, expert_width.max(shared_width))?;
        resize(&mut self.result, model_width)?;
        resize(&mut self.shared, model_width)?;

        project(linear, Matrix::Router, shortcut, &mut self.logits)?;
        let routes = select_routed_experts(&self.logits, correction_bias, top_k, routed_scale)
            .map_err(FfnError::Router)?;
        project(linear, Matrix::LatentLower, shortcut, &mut self.latent)?;
        self.combined.fill(0.0);
        let mut remaining = routes.as_slice();
        while let Some(first) = remaining.first() {
            let matrix = Matrix::ExpertUp(first.expert_id);
            let batched = if remaining.len() >= 2 {
                linear
                    .resident_expert_ups(remaining, &self.latent, &mut self.expert_ups)
                    .map_err(|source| FfnError::Linear { matrix, source })?
            } else {
                0
            };
            if batched > remaining.len()
                || (batched != 0 && batched.checked_mul(expert_width) != Some(self.expert_ups.len()))
            {
                return Err(FfnError::InvalidShape);
            }
            let count = batched.max(1);
            for (slot, route) in remaining[..count].iter().enumerate() {
                let hidden = if batched == 0 {
                    let hidden = &mut self.hidden[..expert_width];
                    project(linear, matrix, &self.latent, hidden)?;
                    hidden
                } else {
                    let hidden = &mut self.expert_ups[slot * expert_width..(slot + 1) * expert_width];
                    check_finite(hidden)?;
                    hidden
                };
                activate(hidden);
                project(
                    linear,
                    Matrix::ExpertDown(route.expert_id),
                    hidden,
                    &mut self.expert_output,
                )?;
                for (sum, &value) in self.combined.iter_mut().zip(&self.expert_output) {
                    *sum += route.weight * value;
                }
            }
            remaining = &remaining[count..];
        }
        check_finite(&self.combined)?;
        // Match the residual reference's wider accumulation for RMS reduction.
        let sum_sq: f64 = self.combined.iter().map(|&v| f64::from(v).powi(2)).sum();
        let inverse_rms = (sum_sq / latent_width as f64 + f64::from(epsilon))
            .sqrt()
            .recip() as f32;
        for (value, &weight) in self.combined.iter_mut().zip(latent_norm) {
            *value = (*value * inverse_rms) * weight;
        }
        check_finite(&self.combined)?;
        project(
            linear,
            Matrix::LatentUpper,
            &self.combined,
            &mut self.result,
        )?;

        let hidden = &mut self.hidden[..shared_width];
        project(linear, Matrix::SharedUp, shared_input, hidden)?;
        activate(hidden);
        project(linear, Matrix::SharedDown, hidden, &mut self.shared)?;
        for (value, &shared) in self.result.iter_mut().zip(&self.shared) {
            *value += shared;
        }
        check_finite(&self.result)?;
        output.copy_from_slice(&self.result);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 2e-5, "actual {a}, expected {e}");
        }
    }

    fn matvec(rows: &[&[f32]], input: &[f32], output: &mut [f32]) -> Result<(), &'static str> {
        assert_eq!(rows.len(), output.len());
        for (row, dst) in rows.iter().zip(output) {
            assert_eq!(row.len(), input.len());
            *dst = row.iter().zip(input).map(|(w, x)| w * x).sum();
        }
        Ok(())
    }

    #[test]
    fn dense_uses_tanh_soft_clamp_before_squaring() {
        let mut workspace = FfnWorkspace::default();
        let mut output = [0.0; 2];
        let mut linear = |matrix, input: &[f32], output: &mut [f32]| match matrix {
            Matrix::DenseUp => matvec(&[&[1., 0.], &[0., 1.], &[100., 0.]], input, output),
            Matrix::DenseDown => matvec(&[&[1., 2., 0.], &[0., 0., 1.]], input, output),
            _ => panic!("unexpected matrix {matrix:?}"),
        };
        // 16*tanh(ln(3)/2) = 8; the negative channel vanishes and the
        // saturated channel tends to 16 before squaring.
        workspace
            .dense(2, 3, &[8. * 3_f32.ln(), -9.], &mut output, &mut linear)
            .unwrap();
        close(&output, &[64., 256.]);
    }

    #[test]
    fn moe_uses_distinct_inputs_and_combines_before_rms() {
        let mut workspace = FfnWorkspace::default();
        let mut output = [0.0; 3];
        let mut visited = Vec::new();
        let mut linear = |matrix, input: &[f32], output: &mut [f32]| {
            visited.push(matrix);
            match matrix {
                Matrix::Router => matvec(
                    &[&[0., 0., 0.], &[0.125, 0., 0.], &[0.125, 0., 0.]],
                    input,
                    output,
                ),
                Matrix::LatentLower => matvec(&[&[1., 0., 0.], &[0., 1., 0.]], input, output),
                Matrix::ExpertUp(0) => matvec(&[&[1., 0.]], input, output),
                Matrix::ExpertUp(2) => matvec(&[&[0., -1.]], input, output),
                Matrix::ExpertDown(0) => matvec(&[&[1.], &[0.]], input, output),
                Matrix::ExpertDown(2) => matvec(&[&[0.], &[2.]], input, output),
                Matrix::LatentUpper => matvec(&[&[1., 2.], &[3., 1.], &[1., 0.]], input, output),
                Matrix::SharedUp => matvec(&[&[1., 0., 0.], &[0., 1., 0.]], input, output),
                Matrix::SharedDown => matvec(&[&[1., 0.5], &[1., -0.25], &[0., 0.]], input, output),
                _ => panic!("unexpected matrix {matrix:?}"),
            }
        };
        let shape = MoeShape {
            model_width: 3,
            latent_width: 2,
            expert_width: 1,
            shared_width: 2,
            expert_count: 3,
            top_k: 2,
        };
        let a = 8. * 3_f32.ln();
        for _ in 0..2 {
            workspace
                .moe(
                    shape,
                    &[a, -a, 3.],
                    &[-a, a, 4.],
                    &[0., -1., 0.],
                    2.5,
                    &[2., -1.],
                    4096.,
                    &mut output,
                    &mut linear,
                )
                .unwrap();
            // Router sigmoid scores [1/2, 3/4, 3/4] and bias select IDs 2,0 with
            // scaled weights 1.5,1. Expert outputs [0,128] and [64,0]
            // combine to [64,192]. RMS denominator is 64*sqrt(6).
            // Norm weights give [2,-3]/sqrt(6), upper gives [-4,3,2]/sqrt(6).
            // The shared path receives the other input and produces [32,-16,0].
            close(
                &output,
                &[
                    32. - 4. / 6_f32.sqrt(),
                    -16. + 3. / 6_f32.sqrt(),
                    2. / 6_f32.sqrt(),
                ],
            );
        }
        assert_eq!(
            visited
                .iter()
                .filter(|m| matches!(m, Matrix::ExpertUp(_) | Matrix::ExpertDown(_)))
                .count(),
            8
        );
    }

    #[test]
    fn invalid_dimensions_and_failed_projection_leave_output_untouched() {
        let mut workspace = FfnWorkspace::default();
        let mut output = [42.; 2];
        let mut unexpected = |_: Matrix, _: &[f32], _: &mut [f32]| -> Result<(), &'static str> {
            panic!("invalid dimensions must be rejected before projection")
        };
        assert_eq!(
            workspace.dense(2, 3, &[0.], &mut output, &mut unexpected),
            Err(FfnError::InvalidShape)
        );
        let shape = MoeShape {
            model_width: 2,
            latent_width: 1,
            expert_width: 3,
            shared_width: 4,
            expert_count: 2,
            top_k: 1,
        };
        assert_eq!(
            workspace.moe(
                shape,
                &[0.; 2],
                &[0.; 2],
                &[0.],
                1.,
                &[1.],
                1e-5,
                &mut output,
                &mut unexpected
            ),
            Err(FfnError::InvalidShape)
        );
        assert_eq!(
            workspace.moe(
                shape,
                &[0.; 2],
                &[0.; 2],
                &[0.; 2],
                1.,
                &[1.],
                0.,
                &mut output,
                &mut unexpected
            ),
            Err(FfnError::InvalidParameter)
        );
        let mut incomplete = |_: Matrix, _: &[f32], dst: &mut [f32]| -> Result<(), &'static str> {
            dst[0] = 0.;
            Ok(())
        };
        assert_eq!(
            workspace.dense(2, 3, &[0.; 2], &mut output, &mut incomplete),
            Err(FfnError::NonFinite)
        );
        let mut failed = |matrix, _: &[f32], dst: &mut [f32]| {
            if matrix == Matrix::DenseUp {
                dst.fill(0.);
                Ok(())
            } else {
                Err("backend failure")
            }
        };
        assert_eq!(
            workspace.dense(2, 3, &[0.; 2], &mut output, &mut failed),
            Err(FfnError::Linear {
                matrix: Matrix::DenseDown,
                source: "backend failure"
            })
        );
        assert_eq!(output, [42.; 2]);
    }
}
