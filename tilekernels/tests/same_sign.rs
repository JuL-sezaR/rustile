//! The linear layers with F32 input on all-positive values at ARC's longest
//! rows. Errors of one sign do not cancel, so this is a hard case for the
//! linear limit of `docs/design/kernels.md`. Needs a GPU.
//!
//! `linear::<bf16>` (BF16 `x` as well, a single `mma` carried along the row)
//! misses the limit on these rows, at 2.3, 5.3 and 12.1 times it for
//! K = 1024, 2048 and 3584 (RTX 5080 Laptop, driver 621.47, 2026-12-26): issue
//! #42. The error grows with K; the likely cause, not shown, is that the
//! tensor cores' accumulator truncates. Its assertion is the ignored test
//! below, which fails until the issue is fixed. ARC does not use that kernel.

mod common;

use common::{dev, host, rnd, to_f64s, worst};
use cutile::half::bf16;
use cutile::prelude::Tensor;
use tilekernels::{linear, linear_bf16w, linear_bf16w_split, reference};

/// Deterministic values in (0, 1].
fn positive(n: usize, seed: u64) -> Vec<f32> {
    rnd(n, seed).into_iter().map(|v| (1.0 - v) / 2.0).collect()
}

/// The worst error of `got` over its limit, `16 x 2^-24` of the sum of the
/// magnitudes of the terms.
fn over_limit(got: &Tensor<f32>, want: &[f64], scale: &[f64]) -> f64 {
    let factor = 16.0 * 2f64.powi(-24);
    let got = to_f64s(&host(got));
    assert_eq!(got.len(), want.len());
    worst(
        got.iter()
            .zip(want)
            .zip(scale)
            .map(|((g, w), s)| (g - w).abs() / (factor * s + 1e-30)),
    )
}

#[test]
fn all_positive_inputs_stay_within_the_linear_limit() {
    let (m, n) = (65, 65);
    let mut ratios = Vec::new();
    for k in [1024, 2048, 3584] {
        let xs = positive(m * k, 1);
        let ws: Vec<bf16> = positive(n * k, 2).into_iter().map(bf16::from_f32).collect();
        let (want, scale) = reference::linear(&to_f64s(&xs), &to_f64s(&ws), None, m, k, n);
        let x = dev(xs, &[m, k]);
        let w = dev(ws, &[n, k]);
        let today = over_limit(
            &linear_bf16w(&x, &w, None).expect("linear_bf16w"),
            &want,
            &scale,
        );
        let split = over_limit(
            &linear_bf16w_split(&x, &w, None).expect("linear_bf16w_split"),
            &want,
            &scale,
        );
        println!(
            "all-positive {m}x{k}x{n}: error / limit: linear_bf16w {today:.3}, \
             linear_bf16w_split {split:.3}"
        );
        ratios.push((k, today, split));
    }
    for (k, today, split) in ratios {
        assert!(today <= 1.0, "linear_bf16w at k = {k}: {today:.3}");
        assert!(split <= 1.0, "linear_bf16w_split at k = {k}: {split:.3}");
    }
}

#[test]
#[ignore = "issue #42: linear::<bf16> misses the limit on same-sign rows"]
fn bf16_linear_on_all_positive_rows_stays_within_the_linear_limit() {
    let (m, n) = (65, 65);
    let ratios = [1024, 2048, 3584].map(|k| {
        // The rows of the test above, `x` rounded to BF16, with a reference of
        // their own.
        let xs: Vec<bf16> = positive(m * k, 1).into_iter().map(bf16::from_f32).collect();
        let ws: Vec<bf16> = positive(n * k, 2).into_iter().map(bf16::from_f32).collect();
        let (want, scale) = reference::linear(&to_f64s(&xs), &to_f64s(&ws), None, m, k, n);
        let y = linear(&dev(xs, &[m, k]), &dev(ws, &[n, k]), None).expect("linear");
        let ratio = over_limit(&y, &want, &scale);
        println!("all-positive {m}x{k}x{n}: error / limit: linear::<bf16> {ratio:.3}");
        (k, ratio)
    });
    assert!(
        ratios.iter().all(|&(_, ratio)| ratio <= 1.0),
        "linear::<bf16>, (k, error / limit): {ratios:?}"
    );
}
