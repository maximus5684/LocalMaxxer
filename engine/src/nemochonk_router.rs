//! Scalar reference for NemoChonk's logit-space correction bias. This is
//! Magnitude `routed_select` score mode 3 with sum normalization, not the
//! score-space bias used by the released Mistral 5 Nano Preview checkpoint.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutedExpert {
    pub expert_id: usize,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterError {
    LengthMismatch,
    InvalidTopK,
    InvalidRoutedScale,
    NonFiniteRankScore { expert_id: usize },
    ZeroWeightSum,
}

/// Selects `top_k` experts for one token from already-projected logits.
/// Rank is descending `logit + correction_bias`; weight is the unbiased
/// sigmoid divided by the selected sigmoids' sum, then multiplied by `routed_scale`.
///
/// Returns selections best-first, breaking ties by smaller zero-based expert ID.
/// This order and tie policy intentionally follow Caldera's selector, not
/// Magnitude's reverse rank slots and higher-ID tie break.
///
/// The two slices must have equal length, `top_k` must be in `1..=logits.len()`,
/// the biased scores must be finite, and `routed_scale` must be finite and
/// nonnegative. Returns an error if all selected sigmoid scores underflow to zero.
pub fn select_routed_experts(
    logits: &[f32],
    correction_bias: &[f32],
    top_k: usize,
    routed_scale: f32,
) -> Result<Vec<RoutedExpert>, RouterError> {
    if logits.len() != correction_bias.len() {
        return Err(RouterError::LengthMismatch);
    }
    if top_k == 0 || top_k > logits.len() {
        return Err(RouterError::InvalidTopK);
    }
    if !routed_scale.is_finite() || routed_scale < 0.0 {
        return Err(RouterError::InvalidRoutedScale);
    }

    let mut ranked = Vec::with_capacity(logits.len());
    for (expert_id, (&logit, &bias)) in logits.iter().zip(correction_bias).enumerate() {
        let score = logit + bias;
        // Also rejects nonfinite operands and overflow in their addition.
        if !score.is_finite() {
            return Err(RouterError::NonFiniteRankScore { expert_id });
        }
        ranked.push((expert_id, score));
    }
    ranked.sort_unstable_by(|&(a_id, a_score), &(b_id, b_score)| {
        b_score
            .partial_cmp(&a_score)
            .expect("rank scores are finite")
            .then_with(|| a_id.cmp(&b_id))
    });

    let mut selected: Vec<_> = ranked
        .into_iter()
        .take(top_k)
        .map(|(expert_id, _)| {
            let logit = logits[expert_id];
            let weight = if logit >= 0.0 {
                1.0 / (1.0 + (-logit).exp())
            } else {
                // Avoid overflowing exp(-logit) for a large negative logit.
                let exp = logit.exp();
                exp / (1.0 + exp)
            };
            RoutedExpert { expert_id, weight }
        })
        .collect();
    let sum: f32 = selected.iter().map(|route| route.weight).sum();
    if sum == 0.0 {
        return Err(RouterError::ZeroWeightSum);
    }
    for route in &mut selected {
        route.weight = (route.weight / sum) * routed_scale;
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(routes: &[RoutedExpert]) -> Vec<usize> {
        routes.iter().map(|route| route.expert_id).collect()
    }

    #[test]
    fn bias_reorders_selected_experts_without_changing_their_weights() {
        let ln_4 = 2.0 * std::f32::consts::LN_2;
        let logits = [0.0, -ln_4, ln_4];
        let with_bias = select_routed_experts(&logits, &[1.5, 2.0, 0.0], 2, 3.16).unwrap();
        let without_bias = select_routed_experts(&logits, &[0.0; 3], 2, 3.16).unwrap();

        // Sigmoid-space ranking would pick [1, 0], not [0, 2].
        assert_eq!(ids(&with_bias), [0, 2]);
        assert_eq!(ids(&without_bias), [2, 0]);
        // The selected raw logits give exact mathematical sigmoids 1/2 and 4/5.
        // The constants are those fractions divided by 13/10, then scaled by 3.16.
        assert!((with_bias[0].weight - 1.215_384_6).abs() < 1e-6);
        assert!((with_bias[1].weight - 1.944_615_4).abs() < 1e-6);
        assert_eq!(with_bias[0].weight, without_bias[1].weight);
        assert_eq!(with_bias[1].weight, without_bias[0].weight);
    }

    #[test]
    fn selects_ten_of_512_experts_including_high_ids() {
        let clear_winners = [511, 476, 401, 342, 256, 87, 399, 505, 480];
        let mut bias = [-4.0; 512];
        for (rank, id) in clear_winners.into_iter().enumerate() {
            bias[id] = 10.0 - rank as f32;
        }
        bias[509] = 1.0;
        bias[510] = 1.0; // Equal at the cutoff: the smaller ID takes the last slot.
        let routes = select_routed_experts(&[0.0; 512], &bias, 10, 3.16).unwrap();
        assert_eq!(
            ids(&routes),
            [511, 476, 401, 342, 256, 87, 399, 505, 480, 509]
        );
        for route in routes {
            assert!((route.weight - 0.316).abs() < 1e-6);
        }
    }

    #[test]
    fn rejects_a_missing_correction_bias() {
        assert_eq!(
            select_routed_experts(&[1.0, 2.0], &[0.0], 1, 1.0).unwrap_err(),
            RouterError::LengthMismatch,
        );
    }
}
