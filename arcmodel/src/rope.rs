//! ARC's rotary positions (`yarn-f4`), computed on the host in `f64`.
//!
//! Ported from `transformers` 5.26.0, `modeling_rope_utils.py`
//! (`_compute_yarn_parameters`, `yarn_get_mscale`) and `apply_rotary_pos_emb`
//! of `modeling_qwen3_5.py`, with ARC's settings. For text the three position
//! axes of its interleaved M-RoPE are all the token index, so one is enough.

use std::sync::Arc;

use cutile::api;
use cutile::prelude::*;
use tilekernels::rotate_pairs;

use crate::ModelError;

/// The width of an attention head.
pub const HEAD: usize = 256;
/// The columns of a head that turn: `partial_rotary_factor = 0.25`.
pub const ROTARY: usize = 64;
const HALF: usize = ROTARY / 2;

const THETA: f64 = 1e7;
const FACTOR: f64 = 4.0;
const ORIGINAL_MAX_POSITIONS: f64 = 262_144.0;
const BETA_FAST: f64 = 32.0;
const BETA_SLOW: f64 = 1.0;

/// What YaRN multiplies both cos and sin by: `0.1 ln(factor) + 1`.
pub fn attention_factor() -> f64 {
    0.1 * FACTOR.ln() + 1.0
}

/// The 32 inverse frequencies. Low ones keep their pretrained value, high
/// ones are divided by [`FACTOR`], and those between are blended.
pub fn inverse_frequencies() -> [f64; HALF] {
    let correction = |rotations: f64| {
        ROTARY as f64 * (ORIGINAL_MAX_POSITIONS / (rotations * std::f64::consts::TAU)).ln()
            / (2.0 * THETA.ln())
    };
    let low = correction(BETA_FAST).floor().max(0.0);
    let mut high = correction(BETA_SLOW).ceil().min(ROTARY as f64 - 1.0);
    if low == high {
        high += 0.001;
    }
    std::array::from_fn(|j| {
        let pretrained = THETA.powf(2.0 * j as f64 / ROTARY as f64);
        let keep = 1.0 - ((j as f64 - low) / (high - low)).clamp(0.0, 1.0);
        (1.0 / (FACTOR * pretrained)) * (1.0 - keep) + (1.0 / pretrained) * keep
    })
}

/// The reference's `cos` and `sin` for positions `0..tokens`, each
/// `[tokens, 64]`: the 32 angles twice over, times [`attention_factor`].
pub fn cos_sin(tokens: usize) -> (Vec<f32>, Vec<f32>) {
    let frequencies = inverse_frequencies();
    let factor = attention_factor();
    let mut cos = Vec::with_capacity(tokens * ROTARY);
    let mut sin = Vec::with_capacity(tokens * ROTARY);
    for t in 0..tokens {
        for d in 0..ROTARY {
            let angle = t as f64 * frequencies[d % HALF];
            cos.push((angle.cos() * factor) as f32);
            sin.push((angle.sin() * factor) as f32);
        }
    }
    (cos, sin)
}

/// The `[tokens, 256]` tables [`rotate_pairs`] takes. Columns past the
/// first 64 do not turn; the first 32 take `-sin` (the reference's
/// `rotate_half` negates the half it moves down).
fn tables(tokens: usize) -> (Vec<f32>, Vec<f32>) {
    let (cos, sin) = cos_sin(tokens);
    let mut full_cos = vec![1.0f32; tokens * HEAD];
    let mut full_sin = vec![0.0f32; tokens * HEAD];
    for t in 0..tokens {
        for d in 0..ROTARY {
            let sign = if d < HALF { -1.0 } else { 1.0 };
            full_cos[t * HEAD + d] = cos[t * ROTARY + d];
            full_sin[t * HEAD + d] = sign * sin[t * ROTARY + d];
        }
    }
    (full_cos, full_sin)
}

/// The tables on the device, for one sequence length.
pub(crate) struct Rope {
    cos: Tensor<f32>,
    sin: Tensor<f32>,
}

impl Rope {
    pub(crate) fn new(tokens: usize) -> Result<Self, ModelError> {
        let (cos, sin) = tables(tokens);
        let upload = |values: Vec<f32>| -> Result<Tensor<f32>, ModelError> {
            let flat = api::copy_host_vec_to_device(&Arc::new(values)).sync()?;
            Ok(flat.reshape(&[tokens, HEAD])?)
        };
        Ok(Rope {
            cos: upload(cos)?,
            sin: upload(sin)?,
        })
    }

    /// Turns every head of `x`, `[tokens, heads * 256]`.
    pub(crate) fn apply(&self, x: &Tensor<f32>) -> Result<Tensor<f32>, ModelError> {
        Ok(rotate_pairs(x, &self.cos, &self.sin, HALF)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_attention_factor_is_a_tenth_of_ln_4_plus_one() {
        assert!((attention_factor() - 1.138_629_436_111_989).abs() < 1e-15);
    }

    #[test]
    fn frequencies_are_kept_below_14_and_divided_by_4_from_22() {
        let f = inverse_frequencies();
        let pretrained = |j: usize| 1.0 / THETA.powf(j as f64 / 32.0);
        for (j, &got) in f.iter().enumerate() {
            let scale = match j {
                0..=14 => 1.0,
                22.. => 0.25,
                // The ramp from 14 to 22 blends the two linearly.
                _ => 1.0 - 0.75 * (j - 14) as f64 / 8.0,
            };
            let want = pretrained(j) * scale;
            assert!((got - want).abs() <= 1e-15 * want, "{j}: {got} {want}");
        }
        assert_eq!(f[0], 1.0);
    }

    #[test]
    fn position_zero_turns_nothing_and_scales_by_the_factor() {
        let (cos, sin) = cos_sin(1);
        assert!(cos.iter().all(|&c| c == attention_factor() as f32));
        assert!(sin.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn the_full_tables_negate_the_first_half_and_leave_the_rest_alone() {
        let (cos, sin) = cos_sin(3);
        let (full_cos, full_sin) = tables(3);
        let row = 2;
        for d in 0..HEAD {
            let (c, s) = (full_cos[row * HEAD + d], full_sin[row * HEAD + d]);
            if d >= ROTARY {
                assert_eq!((c, s), (1.0, 0.0), "{d}");
                continue;
            }
            let sign = if d < HALF { -1.0 } else { 1.0 };
            assert_eq!(c, cos[row * ROTARY + d], "{d}");
            assert_eq!(s, sign * sin[row * ROTARY + d], "{d}");
        }
    }
}
