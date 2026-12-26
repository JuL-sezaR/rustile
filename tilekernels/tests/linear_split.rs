//! `linear_bf16w_split`, the linear layer from three BF16 products, against the
//! CPU reference and beside `linear_bf16w`. All-positive rows are in
//! `same_sign.rs`. Needs a GPU.

mod common;

use common::{dev, host, rnd, to_f64s, worst};
use cutile::api;
use cutile::half::bf16;
use cutile::prelude::*;
use tilekernels::{KernelError, linear_bf16w, linear_bf16w_split, reference};

/// The worst error over the limit of the linear layer with F32 output,
/// `16 x 2^-24` of the sum of the magnitudes of the terms.
fn over_limit(got: &[f32], want: &[f64], scale: &[f64]) -> f64 {
    let factor = 16.0 * 2f64.powi(-24);
    assert_eq!(got.len(), want.len());
    worst(
        got.iter()
            .zip(want)
            .zip(scale)
            .map(|((&g, w), s)| (f64::from(g) - w).abs() / (factor * s + 1e-30)),
    )
}

fn halves(v: Vec<f32>) -> Vec<bf16> {
    v.into_iter().map(bf16::from_f32).collect()
}

fn positive(n: usize, seed: u64) -> Vec<f32> {
    rnd(n, seed).into_iter().map(|v| (1.0 - v) / 2.0).collect()
}

/// The split of `x: [m, k]` against `w: [n, k]`, read back.
fn split(x: &[f32], w: &[bf16], (m, k, n): (usize, usize, usize)) -> Vec<f32> {
    let x = dev(x.to_vec(), &[m, k]);
    let w = dev(w.to_vec(), &[n, k]);
    host(&linear_bf16w_split(&x, &w, None).expect("linear_bf16w_split"))
}

fn check(label: &str, xs: Vec<f32>, ws: Vec<bf16>, bs: Option<Vec<f32>>, m: usize, k: usize) {
    let n = ws.len() / k;
    let bias = bs.as_deref().map(to_f64s);
    let (want, scale) = reference::linear(&to_f64s(&xs), &to_f64s(&ws), bias.as_deref(), m, k, n);
    let x = dev(xs, &[m, k]);
    let w = dev(ws, &[n, k]);
    let b = bs.map(|b| dev(b, &[n]));
    let y = linear_bf16w_split(&x, &w, b.as_ref()).expect("linear_bf16w_split");
    assert_eq!(y.shape(), [m as i32, n as i32]);
    let ratio = over_limit(&host(&y), &want, &scale);
    println!("{label} {m}x{k}x{n}: worst error / limit {ratio:.3}");
    assert!(
        ratio <= 1.0,
        "{label} {m}x{k}x{n}: {ratio:.3} times the limit"
    );
}

#[test]
fn matches_the_reference_around_the_tiles_and_at_arcs_shapes() {
    // One element, the tiles and one past them on each side, a last K tile of
    // one, then ARC's row lengths and output widths.
    for (m, k, n) in [
        (1, 1, 1),
        (3, 16, 5),
        (7, 63, 70),
        (64, 32, 64),
        (65, 33, 65),
        (7, 64, 1),
        (1, 65, 70),
        (23, 1024, 3584),
        (23, 3584, 1024),
        (65, 2048, 1024),
        (65, 1024, 16),
        (23, 1024, 6144),
    ] {
        check("mixed", rnd(m * k, 1), halves(rnd(n * k, 2)), None, m, k);
        check(
            "with a bias",
            rnd(m * k, 1),
            halves(rnd(n * k, 2)),
            Some(rnd(n, 3)),
            m,
            k,
        );
    }
}

/// Rows whose errors do not cancel by luck.
#[test]
fn hard_rows_stay_within_the_limit() {
    let (m, n) = (65, 65);
    for k in [32, 1024, 2048, 3584] {
        let negative = positive(n * k, 2).into_iter().map(|v| -v).collect();
        check("negative", positive(m * k, 1), halves(negative), None, m, k);

        // The sum runs up to half the scale and back to exactly 0.
        let half = k / 2;
        let (mut x, mut w) = (positive(m * k, 1), halves(positive(n * k, 2)));
        for row in x.chunks_mut(k) {
            let (a, b) = row.split_at_mut(half);
            b.copy_from_slice(a);
        }
        for row in w.chunks_mut(k) {
            let (a, b) = row.split_at_mut(half);
            for (b, a) in b.iter_mut().zip(a) {
                *b = -*a;
            }
        }
        check("cancelling", x, w, None, m, k);

        // Magnitudes from 2^-10 to 2^10 in one row, one sign.
        let spread = positive(m * k, 1)
            .into_iter()
            .zip(rnd(m * k, 3))
            .map(|(v, e)| v * (e * 10.0).exp2())
            .collect();
        check("spread", spread, halves(positive(n * k, 2)), None, m, k);
    }
}

/// A row far longer than ARC's, where the running sum over the K tiles needs
/// its carried rounding error.
#[test]
fn a_very_long_same_sign_row_stays_within_the_limit() {
    let (m, k, n) = (33, 16384, 33);
    check(
        "positive",
        positive(m * k, 1),
        halves(positive(n * k, 2)),
        None,
        m,
        k,
    );
}

/// With the identity as `w` the output is `x1 + x2 + x3`, which is `x` again:
/// every bit of it has to have reached one of the three pieces.
#[test]
fn the_three_pieces_add_up_to_x() {
    let (m, k) = (19, 80);
    let mut values = vec![
        1.0f32 + 255.0 * f32::EPSILON,
        -(1.0 + 255.0 * f32::EPSILON),
        // Just below a power of two, every mantissa bit set.
        f32::from_bits(0x3FFF_FFFF),
        f32::from_bits(0xBF7F_FFFF),
        f32::from_bits(0x3F7F_8001),
        1e-30,
        -1e-30,
        2f32.powi(-100),
        f32::from(bf16::MAX),
        f32::MAX,
        -f32::MAX,
        0.0,
        3.0,
    ];
    // And random ones of at least 2^-100: exponent field 27 to 254.
    let random = rnd(2 * m * k, 9);
    while values.len() < m * k {
        let i = values.len();
        let bits = |v: f32| ((f64::from(v) + 1.0) * 8_388_608.0) as u32 & 0x00FF_FFFF;
        let mantissa = bits(random[2 * i]) & 0x007F_FFFF;
        let exponent = 27 + bits(random[2 * i + 1]) % 228;
        let sign = (bits(random[2 * i]) >> 23) << 31;
        values.push(f32::from_bits(sign | (exponent << 23) | mantissa));
    }
    let mut identity = vec![bf16::ZERO; k * k];
    for i in 0..k {
        identity[i * k + i] = bf16::ONE;
    }
    let y = split(&values, &identity, (m, k, k));
    let wrong: Vec<_> = values
        .iter()
        .zip(&y)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .collect();
    assert!(
        wrong.is_empty(),
        "{} of {} values changed, first {:?}",
        wrong.len(),
        values.len(),
        &wrong[..wrong.len().min(4)]
    );
}

/// Below `2^-110` the last pieces are finer than BF16 can hold, and the tensor
/// cores may flush subnormals; the floor of the limit is 1e-30.
#[test]
fn tiny_values_stay_within_the_floor_of_the_limit() {
    let k = 16;
    let tiny = [1e-38f32, -1e-38, 1e-41, f32::MIN_POSITIVE, 2f32.powi(-120)];
    let mut x = vec![0.0; k];
    x[..tiny.len()].copy_from_slice(&tiny);
    let mut identity = vec![bf16::ZERO; k * k];
    for i in 0..k {
        identity[i * k + i] = bf16::ONE;
    }
    for (x, y) in x.iter().zip(split(&x, &identity, (1, k, k))) {
        assert!(
            (f64::from(*x) - f64::from(y)).abs() <= 1e-30,
            "{x:e} -> {y:e}"
        );
    }
}

#[test]
fn inf_and_nan_inputs_come_out_as_in_linear_bf16w() {
    let (m, k, n) = (7, 40, 5);
    let mut x = rnd(m * k, 1);
    x[k + 3] = f32::INFINITY;
    x[2 * k + 35] = f32::NEG_INFINITY;
    x[3 * k] = f32::NAN;
    // A NaN whose payload is all in the bits that cutting clears.
    x[4 * k + 7] = f32::from_bits(0x7F80_0001);
    x[5 * k + 2] = f32::INFINITY;
    x[5 * k + 20] = f32::NEG_INFINITY;
    let mut w = halves(rnd(n * k, 2));
    // inf * 0 is NaN.
    w[..k].fill(bf16::ZERO);
    let (want, scale) = reference::linear(&to_f64s(&x), &to_f64s(&w), None, m, k, n);
    let got = split(&x, &w, (m, k, n));
    let today = host(&linear_bf16w(&dev(x, &[m, k]), &dev(w, &[n, k]), None).expect("today"));
    for (i, ((&g, &t), (&want, &scale))) in got
        .iter()
        .zip(&today)
        .zip(want.iter().zip(&scale))
        .enumerate()
    {
        let at = (i / n, i % n);
        if want.is_nan() {
            assert!(g.is_nan() && t.is_nan(), "{at:?}: {g}, today {t}, want NaN");
        } else if want.is_infinite() {
            assert!(
                f64::from(g) == want && f64::from(t) == want,
                "{at:?}: {g}, today {t}, want {want}"
            );
        } else {
            let ratio = over_limit(&[g], &[want], &[scale]);
            assert!(ratio <= 1.0, "{at:?}: {g}, want {want}");
        }
    }
}

/// A result past F32 overflows to `inf`, not to NaN, and one that cancels back
/// stays finite.
#[test]
fn results_at_the_edge_of_f32_do_not_become_nan() {
    let x = [f32::MAX, f32::MAX];
    let w = [bf16::ONE, bf16::ONE, bf16::ONE, bf16::NEG_ONE];
    assert_eq!(split(&x, &w, (1, 2, 2)), [f32::INFINITY, 0.0]);
    let w = [bf16::from_f32(0.5), bf16::from_f32(0.5)];
    assert_eq!(split(&x, &w, (1, 2, 1)), [f32::MAX]);
}

/// The sum of the K tiles at the ends of F32: four tiles of 32, `w` all ones,
/// one row of `x` for each case. The class of every result, finite, `inf` or
/// NaN, is that of `linear_bf16w`, and that of the exact sum except on the last
/// rows, where a running sum passes `f32::MAX` although the whole does not:
/// both kernels give `inf` there.
#[test]
fn sums_at_the_edge_over_several_k_tiles() {
    let k = 128;
    let max = f32::MAX;
    let row = |at: &[(usize, f32)]| {
        let mut row = vec![0.0f32; k];
        for &(i, v) in at {
            row[i] = v;
        }
        row
    };
    // A tile at a time these round the running sum up, to `max` and then past
    // it, although the exact sum stays below.
    let half = 2f32.powi(102) + 2f32.powi(79);
    let rounds_up = row(&[
        (0, max - 2f32.powi(105)),
        (32, half),
        (33, half),
        (64, half),
        (65, half),
        (96, 2f32.powi(102)),
        (97, 2f32.powi(102)),
    ]);
    let negated: Vec<f32> = rounds_up.iter().map(|v| -v).collect();
    // (case, row, whether a running sum passes `f32::MAX` and the whole not)
    let cases = [
        ("stays past MAX", row(&[(0, max), (32, max)]), false),
        ("stays past -MAX", row(&[(0, -max), (40, -max)]), false),
        (
            "inf in tile 1",
            row(&[(0, 1.0), (40, f32::INFINITY)]),
            false,
        ),
        (
            "-inf in tile 2",
            row(&[(0, 1.0), (70, f32::NEG_INFINITY)]),
            false,
        ),
        (
            "inf, then -inf",
            row(&[(40, f32::INFINITY), (100, f32::NEG_INFINITY)]),
            false,
        ),
        ("NaN in tile 2", row(&[(0, max), (70, f32::NAN)]), false),
        (
            "half + half",
            row(&[(0, max / 2.0), (32, max / 2.0)]),
            false,
        ),
        (
            "-half - half",
            row(&[(0, -max / 2.0), (96, -max / 2.0)]),
            false,
        ),
        (
            "just below MAX",
            row(&[(0, max - 2f32.powi(105)), (32, half), (33, half)]),
            false,
        ),
        (
            "past MAX and back",
            row(&[(0, max), (32, max), (64, -max)]),
            true,
        ),
        ("rounds up", rounds_up, true),
        ("rounds up, negative", negated, true),
    ];
    let m = cases.len();
    let x: Vec<f32> = cases.iter().flat_map(|c| c.1.iter().copied()).collect();
    let w = vec![bf16::ONE; k];
    let (want, scale) = reference::linear(&to_f64s(&x), &to_f64s(&w), None, m, k, 1);
    let got = split(&x, &w, (m, k, 1));
    let today = host(&linear_bf16w(&dev(x, &[m, k]), &dev(w, &[1, k]), None).expect("today"));
    let class = |v: f32| (v.is_nan(), v.is_infinite().then_some(v > 0.0));
    // All of them first, so that a failure shows the other rows too.
    for (i, (label, _, _)) in cases.iter().enumerate() {
        let (g, t, exact) = (got[i], today[i], want[i] as f32);
        println!("{label}: split {g:e}, linear_bf16w {t:e}, exact {exact:e}");
    }
    for (i, (label, _, on_the_way)) in cases.iter().enumerate() {
        let (g, t) = (got[i], today[i]);
        assert_eq!(class(g), class(t), "{label}: {g:e}, linear_bf16w {t:e}");
        if *on_the_way {
            continue;
        }
        // The exact sum in F32.
        let exact = want[i] as f32;
        assert_eq!(class(g), class(exact), "{label}: {g:e}, want {exact:e}");
        if exact.is_finite() {
            let ratio = over_limit(&[g], &want[i..=i], &scale[i..=i]);
            assert!(ratio <= 1.0, "{label}: {g:e}, want {:e}", want[i]);
        }
    }
}

#[test]
fn arguments_that_do_not_fit_are_shape_errors() {
    let x = api::zeros::<f32>(&[3, 8]).sync().expect("x");
    let w = api::zeros::<bf16>(&[4, 9]).sync().expect("w");
    assert!(matches!(
        linear_bf16w_split(&x, &w, None),
        Err(KernelError::Shape(_))
    ));
}
