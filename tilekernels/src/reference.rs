//! CPU references: plain single-threaded loops over row-major slices,
//! accumulating in `f64`. They are the oracle for the kernel tests and the
//! naive baseline for the benchmark. The caller converts stored values to
//! `f64` first, so the reference sees exactly the values the device sees.
//!
//! Slice lengths that do not match the stated sizes are a bug in the caller
//! and panic.

/// Row-wise softmax of a `rows × cols` matrix. Subtracts the row maximum
/// before `exp`, like the kernel. A row that is all `-inf` is not defined.
pub fn softmax(x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(x.len(), rows * cols, "x is not rows × cols");
    let mut y = vec![0.0; x.len()];
    for (src, dst) in x
        .chunks_exact(cols.max(1))
        .zip(y.chunks_exact_mut(cols.max(1)))
    {
        let max = src.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = (v - max).exp();
            sum += *d;
        }
        for d in dst.iter_mut() {
            *d /= sum;
        }
    }
    y
}

/// `y[i][j] = x[i][j] / sqrt(mean_j(x[i][j]^2) + eps) * gain[j]`.
pub fn rmsnorm(x: &[f64], gain: &[f64], rows: usize, cols: usize, eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), rows * cols, "x is not rows × cols");
    assert_eq!(
        gain.len(),
        cols,
        "gain does not have one element per column"
    );
    let mut y = vec![0.0; x.len()];
    for (src, dst) in x
        .chunks_exact(cols.max(1))
        .zip(y.chunks_exact_mut(cols.max(1)))
    {
        let mean_square = src.iter().map(|v| v * v).sum::<f64>() / cols as f64;
        let inv = 1.0 / (mean_square + eps).sqrt();
        for ((d, &v), &g) in dst.iter_mut().zip(src).zip(gain) {
            *d = v * inv * g;
        }
    }
    y
}

/// `1 / (1 + exp(-x))`.
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn zip_map(a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    assert_eq!(a.len(), b.len(), "the operands differ in length");
    a.iter().zip(b).map(|(&a, &b)| f(a, b)).collect()
}

/// `y[i] = silu(gate[i]) * up[i]`, with `silu(x) = x * sigmoid(x)`.
pub fn silu_mul(gate: &[f64], up: &[f64]) -> Vec<f64> {
    zip_map(gate, up, |g, u| g * sigmoid(g) * u)
}

/// `y[i] = x[i] * sigmoid(gate[i])`.
pub fn sigmoid_mul(x: &[f64], gate: &[f64]) -> Vec<f64> {
    zip_map(x, gate, |x, g| x * sigmoid(g))
}

/// `y[i] = a[i] + b[i]`.
pub fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    zip_map(a, b, |a, b| a + b)
}

/// `y[i] = max(x[i], 0)`. A NaN stays NaN (unlike `f64::max`, which would
/// return 0): the kernel must not hide a bad value either.
pub fn relu(x: &[f64]) -> Vec<f64> {
    x.iter().map(|&v| if v <= 0.0 { 0.0 } else { v }).collect()
}

/// `y[i][j] = (x[i][j] - mean[j]) / scale[j]`: a standardization with one mean
/// and one scale per column. A zero scale gives infinity or NaN, as in the
/// kernel.
pub fn standardize(x: &[f64], mean: &[f64], scale: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(x.len(), rows * cols, "x is not rows × cols");
    assert_eq!(
        mean.len(),
        cols,
        "mean does not have one element per column"
    );
    assert_eq!(
        scale.len(),
        cols,
        "scale does not have one element per column"
    );
    let mut y = vec![0.0; x.len()];
    for (src, dst) in x
        .chunks_exact(cols.max(1))
        .zip(y.chunks_exact_mut(cols.max(1)))
    {
        for (((d, &v), &m), &s) in dst.iter_mut().zip(src).zip(mean).zip(scale) {
            *d = (v - m) / s;
        }
    }
    y
}

/// [`rmsnorm`] with the gain `1 + w`.
pub fn rmsnorm_zero_centered(x: &[f64], w: &[f64], rows: usize, cols: usize, eps: f64) -> Vec<f64> {
    let gain: Vec<f64> = w.iter().map(|w| 1.0 + w).collect();
    rmsnorm(x, &gain, rows, cols, eps)
}

/// Row by row, the `count` blocks of `width` columns of `x` (`[rows, cols]`)
/// that start at block `first` and are `step` blocks apart.
pub fn take_blocks(
    x: &[f64],
    rows: usize,
    cols: usize,
    width: usize,
    first: usize,
    step: usize,
    count: usize,
) -> Vec<f64> {
    assert_eq!(x.len(), rows * cols, "x is not rows × cols");
    let mut y = Vec::with_capacity(rows * count * width);
    for row in x.chunks_exact(cols) {
        for i in 0..count {
            let start = (first + i * step) * width;
            y.extend_from_slice(&row[start..start + width]);
        }
    }
    y
}

/// For `x` of `[rows, cols]` made of heads of `dim` columns, and `cos`, `sin`
/// of `[rows, dim]`:
/// `y[d] = x[d] * cos[d] + x[d ^ half] * sin[d]` within each head.
pub fn rotate_pairs(
    x: &[f64],
    cos: &[f64],
    sin: &[f64],
    rows: usize,
    cols: usize,
    dim: usize,
    half: usize,
) -> Vec<f64> {
    assert_eq!(x.len(), rows * cols, "x is not rows × cols");
    assert_eq!(cos.len(), rows * dim, "cos is not rows × dim");
    assert_eq!(sin.len(), rows * dim, "sin is not rows × dim");
    let mut y = vec![0.0; x.len()];
    for t in 0..rows {
        for col in 0..cols {
            let d = col % dim;
            let head = col - d;
            y[t * cols + col] = x[t * cols + col] * cos[t * dim + d]
                + x[t * cols + head + (d ^ half)] * sin[t * dim + d];
        }
    }
    y
}

/// Causal attention with grouped key/value heads. `q` is
/// `[tokens, heads * dim]`, `k` and `v` are `[tokens, kv_heads * dim]`, and
/// query head `h` reads key/value head `h / (heads / kv_heads)`:
/// `softmax_j<=i(q_i · k_j / sqrt(dim)) @ v`.
pub fn attention(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    tokens: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
) -> Vec<f64> {
    assert_eq!(q.len(), tokens * heads * dim);
    assert_eq!(k.len(), tokens * kv_heads * dim);
    assert_eq!(v.len(), tokens * kv_heads * dim);
    let group = heads / kv_heads;
    let scale = 1.0 / (dim as f64).sqrt();
    let mut y = vec![0.0; q.len()];
    for h in 0..heads {
        let kv = h / group;
        for i in 0..tokens {
            let query = &q[(i * heads + h) * dim..][..dim];
            let scores: Vec<f64> = (0..=i)
                .map(|j| {
                    let key = &k[(j * kv_heads + kv) * dim..][..dim];
                    query.iter().zip(key).map(|(a, b)| a * b).sum::<f64>() * scale
                })
                .collect();
            let weights = softmax(&scores, 1, scores.len());
            for (j, weight) in weights.iter().enumerate() {
                for d in 0..dim {
                    y[(i * heads + h) * dim + d] += weight * v[(j * kv_heads + kv) * dim + d];
                }
            }
        }
    }
    y
}

/// A causal depthwise convolution over the tokens, then SiLU. `x` is
/// `[tokens, channels]` and `w` `[channels, width]`, whose last column weighs
/// the current token; tokens before the first are zero.
pub fn causal_conv_silu(
    x: &[f64],
    w: &[f64],
    tokens: usize,
    channels: usize,
    width: usize,
) -> Vec<f64> {
    assert_eq!(x.len(), tokens * channels);
    assert_eq!(w.len(), channels * width);
    let mut y = vec![0.0; x.len()];
    for t in 0..tokens {
        for c in 0..channels {
            let sum: f64 = (0..width)
                .filter(|&j| t + j + 1 >= width)
                .map(|j| w[c * width + j] * x[(t + j + 1 - width) * channels + c])
                .sum();
            y[t * channels + c] = sum * sigmoid(sum);
        }
    }
    y
}

/// `exp(-exp(a_log[h]) * softplus(a[t][h] + dt_bias[h]))`, `[tokens, heads]`.
pub fn delta_decay(
    a: &[f64],
    a_log: &[f64],
    dt_bias: &[f64],
    tokens: usize,
    heads: usize,
) -> Vec<f64> {
    assert_eq!(a.len(), tokens * heads);
    assert_eq!(a_log.len(), heads);
    assert_eq!(dt_bias.len(), heads);
    a.iter()
        .enumerate()
        .map(|(i, &a)| {
            let h = i % heads;
            let x = a + dt_bias[h];
            let softplus = x.max(0.0) + (-x.abs()).exp().ln_1p();
            (-a_log[h].exp() * softplus).exp()
        })
        .collect()
}

/// `1 / (1 + exp(-x))`, elementwise.
pub fn sigmoids(x: &[f64]) -> Vec<f64> {
    x.iter().map(|&x| sigmoid(x)).collect()
}

/// The gated delta rule, token by token. `q`, `k`, `v` are
/// `[tokens, heads * dim]`, `decay` and `beta` `[tokens, heads]`. q and k are
/// divided by `sqrt(sum(x^2) + 1e-6)` and q then by `sqrt(dim)`; per head,
/// from `S = 0`: `S *= decay`, `S += k ((v - S^T k) beta)^T`,
/// `out = S^T q`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    decay: &[f64],
    beta: &[f64],
    tokens: usize,
    heads: usize,
    dim: usize,
) -> Vec<f64> {
    assert_eq!(q.len(), tokens * heads * dim);
    assert_eq!(k.len(), q.len());
    assert_eq!(v.len(), q.len());
    assert_eq!(decay.len(), tokens * heads);
    assert_eq!(beta.len(), tokens * heads);
    let unit = |x: &[f64]| -> Vec<f64> {
        let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
        x.iter().map(|v| v * inv).collect()
    };
    let mut y = vec![0.0; q.len()];
    for h in 0..heads {
        // state[i * dim + j]: key position i, value position j.
        let mut state = vec![0.0; dim * dim];
        for t in 0..tokens {
            let at = (t * heads + h) * dim;
            let key = unit(&k[at..at + dim]);
            let query = unit(&q[at..at + dim]);
            let value = &v[at..at + dim];
            let (d, b) = (decay[t * heads + h], beta[t * heads + h]);
            state.iter_mut().for_each(|s| *s *= d);
            let delta: Vec<f64> = (0..dim)
                .map(|j| {
                    let recalled: f64 = (0..dim).map(|i| key[i] * state[i * dim + j]).sum();
                    (value[j] - recalled) * b
                })
                .collect();
            for i in 0..dim {
                for j in 0..dim {
                    state[i * dim + j] += key[i] * delta[j];
                }
            }
            let scale = 1.0 / (dim as f64).sqrt();
            for j in 0..dim {
                y[at + j] = (0..dim)
                    .map(|i| query[i] * scale * state[i * dim + j])
                    .sum();
            }
        }
    }
    y
}

/// `out[i] = table[ids[i]]`, where `table` has `d` columns. A row of `zero`
/// for an id that is negative or not less than the number of table rows
/// (`table.len() / d`).
pub fn gather<T: Copy>(table: &[T], ids: &[i32], d: usize, zero: T) -> Vec<T> {
    assert!(d > 0, "d is 0");
    assert_eq!(table.len() % d, 0, "table is not a whole number of rows");
    let v = table.len() / d;
    let mut out = Vec::with_capacity(ids.len() * d);
    for &id in ids {
        match usize::try_from(id).ok().filter(|&row| row < v) {
            Some(row) => out.extend_from_slice(&table[row * d..(row + 1) * d]),
            None => out.extend(std::iter::repeat_n(zero, d)),
        }
    }
    out
}

/// `y[i][j] = sum_p x[i][p] * w[j][p] + bias[j]` for `x: m × k` and
/// `w: n × k` (one row per output), and with it
/// `scale[i][j] = sum_p |x[i][p] * w[j][p]| + |bias[j]|`, which the test
/// tolerance for a rounding error in the sum is proportional to.
pub fn linear(
    x: &[f64],
    w: &[f64],
    bias: Option<&[f64]>,
    m: usize,
    k: usize,
    n: usize,
) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(x.len(), m * k, "x is not m × k");
    assert_eq!(w.len(), n * k, "w is not n × k");
    if let Some(bias) = bias {
        assert_eq!(bias.len(), n, "bias does not have one element per output");
    }
    let mut y = vec![0.0; m * n];
    let mut scale = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            let mut abs = 0.0;
            for p in 0..k {
                let product = x[i * k + p] * w[j * k + p];
                sum += product;
                abs += product.abs();
            }
            let b = bias.map_or(0.0, |bias| bias[j]);
            y[i * n + j] = sum + b;
            scale[i * n + j] = abs + b.abs();
        }
    }
    (y, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: &[f64], want: &[f64], tolerance: f64) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= tolerance, "element {i}: got {g}, want {w}");
        }
    }

    #[test]
    fn silu_mul_of_zero_is_zero_and_of_ln3_is_three_quarters_of_ln3_times_up() {
        let l = 3f64.ln();
        close(&silu_mul(&[0.0, l], &[5.0, 4.0]), &[0.0, 3.0 * l], 1e-15);
    }

    #[test]
    fn silu_of_a_very_negative_value_is_zero_not_nan() {
        close(&silu_mul(&[-1e4], &[1.0]), &[0.0], 0.0);
    }

    #[test]
    fn sigmoid_mul_halves_at_zero_and_takes_three_quarters_at_ln3() {
        let y = sigmoid_mul(&[8.0, 8.0], &[0.0, 3f64.ln()]);
        close(&y, &[4.0, 6.0], 1e-15);
    }

    #[test]
    fn add_is_elementwise() {
        close(&add(&[1.0, -2.0], &[0.5, 2.0]), &[1.5, 0.0], 0.0);
    }

    #[test]
    fn relu_zeroes_what_is_not_positive_and_keeps_infinity() {
        let y = relu(&[-3.0, -0.0, 0.0, 2.5, f64::INFINITY, f64::NEG_INFINITY]);
        assert_eq!(y, [0.0, 0.0, 0.0, 2.5, f64::INFINITY, 0.0]);
    }

    #[test]
    fn relu_keeps_nan_where_f64_max_would_hide_it() {
        assert!(relu(&[f64::NAN])[0].is_nan());
        assert_eq!(f64::NAN.max(0.0), 0.0, "this is what the reference avoids");
    }

    #[test]
    fn standardize_subtracts_each_columns_mean_and_divides_by_its_scale() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y = standardize(&x, &[1.0, 2.0, 3.0], &[1.0, 2.0, 4.0], 2, 3);
        close(&y, &[0.0, 0.0, 0.0, 3.0, 1.5, 0.75], 0.0);
    }

    #[test]
    fn standardize_with_a_zero_scale_is_not_finite() {
        let y = standardize(&[1.0, 2.0], &[0.0, 2.0], &[0.0, 0.0], 1, 2);
        assert_eq!(y[0], f64::INFINITY);
        assert!(y[1].is_nan());
    }

    #[test]
    #[should_panic(expected = "mean does not have one element per column")]
    fn standardize_panics_on_a_mean_of_the_wrong_length() {
        standardize(&[1.0, 2.0], &[0.0], &[1.0, 1.0], 1, 2);
    }

    #[test]
    fn zero_centred_rmsnorm_multiplies_by_one_plus_the_weight() {
        let inv = 1.0 / 12.5f64.sqrt();
        let y = rmsnorm_zero_centered(&[3.0, 4.0], &[0.0, 1.0], 1, 2, 0.0);
        close(&y, &[3.0 * inv, 8.0 * inv], 1e-15);
    }

    #[test]
    fn take_blocks_picks_every_other_block() {
        // Two rows of four blocks of two columns.
        let x: Vec<f64> = (0..16).map(f64::from).collect();
        let y = take_blocks(&x, 2, 8, 2, 1, 2, 2);
        close(&y, &[2.0, 3.0, 6.0, 7.0, 10.0, 11.0, 14.0, 15.0], 0.0);
    }

    #[test]
    fn rotate_pairs_mixes_each_column_with_its_partner() {
        // One row, two heads of four columns, half = 2. cos 0 and sin 1
        // swaps the halves of each head.
        let x: Vec<f64> = (1..=8).map(f64::from).collect();
        let y = rotate_pairs(&x, &[0.0; 4], &[1.0; 4], 1, 8, 4, 2);
        close(&y, &[3.0, 4.0, 1.0, 2.0, 7.0, 8.0, 5.0, 6.0], 0.0);
    }

    #[test]
    fn attention_is_causal_and_averages_equal_scores() {
        // One head of dimension 1: q is 0, so every visible score is equal.
        let q = [0.0, 0.0, 0.0];
        let v = [3.0, 6.0, 30.0];
        let y = attention(&q, &[1.0; 3], &v, 3, 1, 1, 1);
        close(&y, &[3.0, 4.5, 13.0], 1e-12);
    }

    #[test]
    fn attention_query_heads_share_key_value_heads_in_order() {
        // Four query heads, two key/value heads, one token, dimension 1:
        // heads 0 and 1 read the first value, 2 and 3 the second.
        let y = attention(&[1.0; 4], &[1.0, 1.0], &[5.0, 7.0], 1, 4, 2, 1);
        close(&y, &[5.0, 5.0, 7.0, 7.0], 1e-12);
    }

    #[test]
    fn a_convolution_that_weighs_only_the_oldest_two_delays_by_one() {
        let x = [1.0, 2.0, 3.0];
        let silu = |v: f64| v * sigmoid(v);
        let now = causal_conv_silu(&x, &[0.0, 0.0, 0.0, 1.0], 3, 1, 4);
        close(&now, &[silu(1.0), silu(2.0), silu(3.0)], 1e-15);
        let late = causal_conv_silu(&x, &[0.0, 0.0, 1.0, 0.0], 3, 1, 4);
        close(&late, &[0.0, silu(1.0), silu(2.0)], 1e-15);
    }

    #[test]
    fn the_decay_for_all_zeros_is_a_half() {
        // softplus(0) = ln 2, and exp(-1 * ln 2) = 1/2.
        close(&delta_decay(&[0.0], &[0.0], &[0.0], 1, 1), &[0.5], 1e-15);
    }

    #[test]
    fn the_delta_rule_writes_decays_and_corrects() {
        // One head of dimension 1, so q and k normalise to (almost) 1.
        // Token 0: S = 0.5 * 2 = 1. Token 1: S = 0.5, then S += 3 - 0.5.
        let y = gated_delta(
            &[1.0, 1.0],
            &[1.0, 1.0],
            &[2.0, 3.0],
            &[1.0, 0.5],
            &[0.5, 1.0],
            2,
            1,
            1,
        );
        close(&y, &[1.0, 3.0], 1e-5);
    }

    #[test]
    fn softmax_of_zero_and_ln2_is_a_third_and_two_thirds() {
        let y = softmax(&[0.0, std::f64::consts::LN_2], 1, 2);
        close(&y, &[1.0 / 3.0, 2.0 / 3.0], 1e-15);
    }

    #[test]
    fn softmax_rows_are_independent_and_sum_to_one() {
        let y = softmax(&[1.0, 2.0, 3.0, 100.0, 100.0, 100.0], 2, 3);
        close(&y[3..], &[1.0 / 3.0; 3], 1e-15);
        for row in y.chunks(3) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        }
        close(&y[..1], &[1.0 / (1.0 + 1f64.exp() + 2f64.exp())], 1e-15);
    }

    #[test]
    fn softmax_does_not_overflow_on_large_values() {
        let y = softmax(&[1e4, 1e4 - 1.0, -1e4], 1, 3);
        let e = (-1f64).exp();
        close(&y, &[1.0 / (1.0 + e), e / (1.0 + e), 0.0], 1e-15);
    }

    #[test]
    fn softmax_gives_zero_to_minus_infinity() {
        let y = softmax(&[f64::NEG_INFINITY, 0.0, 0.0], 1, 3);
        assert_eq!(y, vec![0.0, 0.5, 0.5]);
        assert_eq!(softmax(&[7.0], 1, 1), vec![1.0]);
    }

    #[test]
    fn rmsnorm_of_3_and_4_divides_by_the_root_mean_square() {
        // mean square is (9 + 16) / 2 = 12.5
        let y = rmsnorm(&[3.0, 4.0], &[1.0, 1.0], 1, 2, 0.0);
        let rms = 12.5f64.sqrt();
        close(&y, &[3.0 / rms, 4.0 / rms], 1e-15);
    }

    #[test]
    fn rmsnorm_applies_the_gain_per_column_and_eps_to_the_mean() {
        let y = rmsnorm(&[3.0, 4.0], &[2.0, -1.0], 1, 2, 1.5);
        let rms = (12.5f64 + 1.5).sqrt(); // 14 ^ 0.5
        close(&y, &[6.0 / rms, -4.0 / rms], 1e-15);
    }

    #[test]
    fn rmsnorm_of_a_zero_row_is_zero_and_rows_are_independent() {
        let y = rmsnorm(&[0.0, 0.0, 3.0, 4.0], &[1.0, 1.0], 2, 2, 1e-6);
        assert_eq!(&y[..2], &[0.0, 0.0]);
        let rms = (12.5f64 + 1e-6).sqrt();
        close(&y[2..], &[3.0 / rms, 4.0 / rms], 1e-15);
    }

    #[test]
    fn gather_copies_rows_and_zeroes_ids_outside_the_table() {
        let table = [10, 11, 20, 21, 30, 31]; // 3 rows, d = 2
        let out = gather(&table, &[2, -1, 3, 0, 0, i32::MIN, i32::MAX], 2, 0);
        assert_eq!(out, vec![30, 31, 0, 0, 0, 0, 10, 11, 10, 11, 0, 0, 0, 0]);
    }

    #[test]
    fn gather_with_no_ids_is_empty_and_works_for_any_element() {
        assert!(gather(&[1.0f64, 2.0], &[], 2, 0.0).is_empty());
        assert_eq!(gather(&[1u8, 2, 3, 4], &[1, 1], 2, 9), vec![3, 4, 3, 4]);
    }

    // x = [[1, 2, 3], [4, 5, 6]], w = [[1, 0, -1], [2, 1, 0]], bias = [10, -1]
    const X: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    const W: [f64; 6] = [1.0, 0.0, -1.0, 2.0, 1.0, 0.0];

    #[test]
    fn linear_by_hand_without_a_bias() {
        // y[0][0] = 1 - 3 = -2        y[0][1] = 2 + 2 = 4
        // y[1][0] = 4 - 6 = -2        y[1][1] = 8 + 5 = 13
        let (y, scale) = linear(&X, &W, None, 2, 3, 2);
        assert_eq!(y, vec![-2.0, 4.0, -2.0, 13.0]);
        assert_eq!(scale, vec![4.0, 4.0, 10.0, 13.0]);
    }

    #[test]
    fn linear_by_hand_with_a_bias() {
        let (y, scale) = linear(&X, &W, Some(&[10.0, -1.0]), 2, 3, 2);
        assert_eq!(y, vec![8.0, 3.0, 8.0, 12.0]);
        assert_eq!(scale, vec![14.0, 5.0, 20.0, 14.0]);
    }

    #[test]
    fn linear_with_an_identity_weight_returns_x() {
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let (y, _) = linear(&X, &identity, None, 2, 3, 3);
        assert_eq!(y, X.to_vec());
    }

    #[test]
    #[should_panic(expected = "gain does not have one element per column")]
    fn a_wrong_length_panics() {
        rmsnorm(&[1.0, 2.0], &[1.0], 1, 2, 0.0);
    }
}
