//! ARC's rotary positions (`yarn-f4`), computed on the host in `f64`.
//!
//! Ported from `transformers` 5.26.0, `modeling_rope_utils.py`
//! (`_compute_yarn_parameters`, `yarn_get_mscale`) and `apply_rotary_pos_emb`
//! of `modeling_qwen3_5.py`, with ARC's settings, except for one thing:
//! the range of pairs YaRN blends over is 16 to 24, not the 14 to 22 that
//! `transformers` computes (see [`CORRECTION_POSITIONS`]). For text the three
//! position axes of its interleaved M-RoPE are all the token index, so one is
//! enough.

use std::sync::Arc;

use cutile::api;
use cutile::prelude::*;
use tilekernels::Queue;

use crate::ModelError;

/// The width of an attention head.
pub const HEAD: usize = 256;
/// The columns of a head that turn: `partial_rotary_factor = 0.25`.
pub const ROTARY: usize = 64;
const HALF: usize = ROTARY / 2;

const THETA: f64 = 1e7;
const FACTOR: f64 = 4.0;
const ORIGINAL_MAX_POSITIONS: f64 = 262_144.0;
/// The number of positions YaRN's correction range is computed from:
/// `262144 * 4`. This is the *positions factor* of ARC's M-RoPE, a different 4
/// from [`FACTOR`]. ARC's encoder was trained and served with it, which moves
/// the range from pairs 14 to 22 (what `transformers` computes, from
/// [`ORIGINAL_MAX_POSITIONS`]) to 16 to 24. Source: `vllm-arc`
/// (rayline-ai, a7128a1), `docs/vllm-internals.md` section 1 ("The ARC
/// encoder was trained and qualified with a positions factor of 4
/// (correction range (16, 24))"), and its table of the 32 frequencies in
/// `engine/startup.py`. The unit tests hold the formula to that table.
const CORRECTION_POSITIONS: f64 = ORIGINAL_MAX_POSITIONS * 4.0;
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
        ROTARY as f64 * (CORRECTION_POSITIONS / (rotations * std::f64::consts::TAU)).ln()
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

/// The length of a table of `tokens` rows of `width`.
fn table_len(tokens: usize, width: usize) -> Result<usize, ModelError> {
    tokens.checked_mul(width).ok_or_else(|| {
        ModelError::Input(format!(
            "a table of {tokens} rows of {width} is too large to address"
        ))
    })
}

/// The reference's `cos` and `sin` for positions `0..tokens`, each
/// `[tokens, 64]`: the 32 angles twice over, times [`attention_factor`].
/// Refuses a `tokens` whose table length overflows.
pub fn cos_sin(tokens: usize) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
    let len = table_len(tokens, ROTARY)?;
    let frequencies = inverse_frequencies();
    let factor = attention_factor();
    let mut cos = Vec::with_capacity(len);
    let mut sin = Vec::with_capacity(len);
    for t in 0..tokens {
        for d in 0..ROTARY {
            let angle = t as f64 * frequencies[d % HALF];
            cos.push((angle.cos() * factor) as f32);
            sin.push((angle.sin() * factor) as f32);
        }
    }
    Ok((cos, sin))
}

/// The `[tokens, 256]` tables [`rotate_pairs`] takes. Columns past the
/// first 64 do not turn; the first 32 take `-sin` (the reference's
/// `rotate_half` negates the half it moves down).
fn tables(tokens: usize) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
    let len = table_len(tokens, HEAD)?;
    let (cos, sin) = cos_sin(tokens)?;
    let mut full_cos = vec![1.0f32; len];
    let mut full_sin = vec![0.0f32; len];
    for t in 0..tokens {
        for d in 0..ROTARY {
            let sign = if d < HALF { -1.0 } else { 1.0 };
            full_cos[t * HEAD + d] = cos[t * ROTARY + d];
            full_sin[t * HEAD + d] = sign * sin[t * ROTARY + d];
        }
    }
    Ok((full_cos, full_sin))
}

/// The tables on the device, for one sequence length.
pub(crate) struct Rope {
    cos: Tensor<f32>,
    sin: Tensor<f32>,
}

impl Rope {
    pub(crate) fn new(tokens: usize) -> Result<Self, ModelError> {
        let (cos, sin) = tables(tokens)?;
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
    pub(crate) fn apply(
        &self,
        queue: &mut Queue<'_>,
        x: &Tensor<f32>,
    ) -> Result<Tensor<f32>, ModelError> {
        Ok(queue.rotate_pairs(x, &self.cos, &self.sin, HALF)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_attention_factor_is_a_tenth_of_ln_4_plus_one() {
        assert!((attention_factor() - 1.138_629_436_111_989).abs() < 1e-15);
    }

    /// Rayline's own table (`vllm-arc` a7128a1, `engine/startup.py`,
    /// `FORK_YARN_INV_FREQ`), as F32 bits: the inverse frequencies ARC's
    /// encoder was trained and served with.
    const PUBLISHED: [u32; 32] = [
        0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f,
        0x3cf11177, 0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed,
        0x3a6301e2, 0x3a092e02, 0x39a5cb60, 0x393597af, 0x38c4c478, 0x38525f36, 0x37dd1726,
        0x37632086, 0x36e20feb, 0x3656abae, 0x35bcb0c1, 0x35640cc6, 0x3509cf4a, 0x34a68e4c,
        0x34494c57, 0x33f3499d, 0x3393048e, 0x3331af44,
    ];

    #[test]
    fn the_frequencies_are_the_ones_arc_was_trained_with() {
        // One F32 step is 6e-8 to 1.2e-7 of the value; Rayline computed theirs
        // in F32, these in F64.
        let off: Vec<usize> = inverse_frequencies()
            .iter()
            .zip(PUBLISHED)
            .enumerate()
            .filter(|&(_, (&got, bits))| {
                let want = f64::from(f32::from_bits(bits));
                (got - want).abs() > 1.2e-7 * want
            })
            .map(|(j, _)| j)
            .collect();
        assert!(
            off.is_empty(),
            "pairs that differ from the published table: {off:?}"
        );
    }

    #[test]
    fn frequencies_are_kept_below_16_and_divided_by_4_from_24() {
        let f = inverse_frequencies();
        let pretrained = |j: usize| 1.0 / THETA.powf(j as f64 / 32.0);
        for (j, &got) in f.iter().enumerate() {
            let scale = match j {
                0..=16 => 1.0,
                24.. => 0.25,
                // The ramp from 16 to 24 blends the two linearly.
                _ => 1.0 - 0.75 * (j - 16) as f64 / 8.0,
            };
            let want = pretrained(j) * scale;
            assert!((got - want).abs() <= 1e-15 * want, "{j}: {got} {want}");
        }
        assert_eq!(f[0], 1.0);
    }

    #[test]
    fn position_zero_turns_nothing_and_scales_by_the_factor() {
        let (cos, sin) = cos_sin(1).expect("tables");
        assert!(cos.iter().all(|&c| c == attention_factor() as f32));
        assert!(sin.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn a_token_count_whose_table_size_overflows_is_refused() {
        // `tokens * 64` wraps around here.
        let result = cos_sin(usize::MAX / ROTARY + 1);
        assert!(matches!(result, Err(ModelError::Input(_))));
        // `tokens * 256` does, `tokens * 64` does not.
        let result = tables(usize::MAX / HEAD + 1);
        assert!(matches!(result, Err(ModelError::Input(_))));
    }

    #[test]
    fn the_full_tables_negate_the_first_half_and_leave_the_rest_alone() {
        let (cos, sin) = cos_sin(3).expect("tables");
        let (full_cos, full_sin) = tables(3).expect("tables");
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
