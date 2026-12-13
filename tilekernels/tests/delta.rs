//! The kernels of linear attention on the GPU against the CPU references.
//! Needs a GPU.

mod common;

use common::{Reads, check_contained, dev, from_f32s, host, rnd, to_f64s, worst};
use cutile::half::bf16;
use cutile::prelude::*;
use tilekernels::{KernelError, causal_conv_silu, delta_decay, gated_delta, reference, sigmoid};

/// Fails unless every element is within `1e-5 + 1e-5 * |want|`.
fn close(label: &str, got: &Tensor<f32>, want: &[f64]) {
    let got = to_f64s(&host(got));
    assert_eq!(got.len(), want.len(), "{label}: length");
    let ratio = worst(
        got.iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs() / (1e-5 + 1e-5 * w.abs())),
    );
    println!("{label}: worst error / limit {ratio:.3}");
    assert!(ratio <= 1.0, "{label}: {ratio:.3} times the limit");
}

/// Values in `[-scale, scale)`.
fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    rnd(n, seed).into_iter().map(|v| v * scale).collect()
}

#[test]
fn the_convolution_matches_the_reference() {
    // ARC's 6144 channels, and sizes around the tiles.
    for (tokens, channels, width) in [(23, 6144, 4), (1, 64, 4), (33, 65, 4), (5, 3, 2), (4, 7, 1)]
    {
        let xs = values(tokens * channels, 1, 2.0);
        let ws: Vec<bf16> = from_f32s(&values(channels * width, 2, 1.0));
        let x = dev(xs.clone(), &[tokens, channels]);
        let w = dev(ws.clone(), &[channels, 1, width]);
        let y = causal_conv_silu(&x, &w).expect("convolution");
        assert_eq!(y.shape(), [tokens as i32, channels as i32]);
        let want =
            reference::causal_conv_silu(&to_f64s(&xs), &to_f64s(&ws), tokens, channels, width);
        close(&format!("conv {tokens}x{channels}x{width}"), &y, &want);
    }
}

#[test]
fn the_decay_and_sigmoid_match_the_reference() {
    for (tokens, heads) in [(23, 16), (1, 1), (33, 3)] {
        // Far enough out that softplus is on both its flat and linear parts.
        let a = values(tokens * heads, 1, 30.0);
        let a_log = values(heads, 2, 4.0);
        let dt: Vec<bf16> = from_f32s(&values(heads, 3, 12.0));
        let decay = delta_decay(
            &dev(a.clone(), &[tokens, heads]),
            &dev(a_log.clone(), &[heads]),
            &dev(dt.clone(), &[heads]),
        )
        .expect("decay");
        let want =
            reference::delta_decay(&to_f64s(&a), &to_f64s(&a_log), &to_f64s(&dt), tokens, heads);
        close(&format!("decay {tokens}x{heads}"), &decay, &want);
        let s = sigmoid(&dev(a.clone(), &[tokens, heads])).expect("sigmoid");
        close(
            &format!("sigmoid {tokens}x{heads}"),
            &s,
            &reference::sigmoids(&to_f64s(&a)),
        );
    }
}

fn check_delta(tokens: usize, heads: usize, dim: usize) {
    let n = tokens * heads * dim;
    let (qs, ks, vs) = (values(n, 1, 1.0), values(n, 2, 1.0), values(n, 3, 1.0));
    let unit = |seed| -> Vec<f32> {
        values(tokens * heads, seed, 0.5)
            .into_iter()
            .map(|v| v + 0.5)
            .collect()
    };
    let (decay, beta) = (unit(4), unit(5));
    let y = gated_delta(
        &dev(qs.clone(), &[tokens, heads * dim]),
        &dev(ks.clone(), &[tokens, heads * dim]),
        &dev(vs.clone(), &[tokens, heads * dim]),
        &dev(decay.clone(), &[tokens, heads]),
        &dev(beta.clone(), &[tokens, heads]),
        dim,
    )
    .expect("gated delta");
    assert_eq!(y.shape(), [tokens as i32, (heads * dim) as i32]);
    let want = reference::gated_delta(
        &to_f64s(&qs),
        &to_f64s(&ks),
        &to_f64s(&vs),
        &to_f64s(&decay),
        &to_f64s(&beta),
        tokens,
        heads,
        dim,
    );
    close(&format!("delta {tokens}x{heads}x{dim}"), &y, &want);
}

#[test]
fn the_delta_rule_matches_the_reference() {
    // ARC's heads at one token, the reference's 23 and around the tile.
    for tokens in [1, 23, 32, 33] {
        check_delta(tokens, 16, 128);
    }
    check_delta(40, 2, 16);
}

fn expect_shape_error<T>(result: Result<T, KernelError>, what: &str) {
    assert!(matches!(result, Err(KernelError::Shape(_))), "{what}");
}

#[test]
fn wrong_arguments_are_reported_before_launching() {
    let x = dev(rnd(4 * 8, 1), &[4, 8]);
    let w: Tensor<bf16> = dev(from_f32s(&rnd(7 * 4, 2)), &[7, 1, 4]);
    expect_shape_error(causal_conv_silu(&x, &w), "7 weights for 8 channels");
    let w: Tensor<bf16> = dev(from_f32s(&rnd(8 * 4, 2)), &[8, 4]);
    expect_shape_error(causal_conv_silu(&x, &w), "a 2-D weight");

    let a_log = dev(rnd(8, 3), &[8]);
    let dt: Tensor<bf16> = dev(from_f32s(&rnd(7, 4)), &[7]);
    expect_shape_error(delta_decay(&x, &a_log, &dt), "dt_bias too short");

    let gates = dev(rnd(4 * 2, 5), &[4, 2]);
    expect_shape_error(
        gated_delta(&x, &x, &x, &gates, &gates, 3),
        "dim not a power of two",
    );
    let wide = dev(vec![0.0f32; 256], &[1, 256]);
    let one = dev(vec![0.5f32; 1], &[1, 1]);
    expect_shape_error(
        gated_delta(&wide, &wide, &wide, &one, &one, 256),
        "head over the limit",
    );
    let wrong = dev(rnd(4 * 3, 5), &[4, 3]);
    expect_shape_error(
        gated_delta(&x, &x, &x, &wrong, &wrong, 4),
        "3 gates for 2 heads",
    );
}

/// A value that must not spread: `inf` and `NaN`.
const BAD: [f32; 2] = [f32::INFINITY, f32::NAN];

#[test]
fn a_bad_value_in_the_convolution_input_reaches_only_its_channel_and_its_window() {
    let (tokens, channels, width) = (8, 64, 4);
    let ws: Vec<bf16> = from_f32s(&values(channels * width, 2, 1.0));
    let w = dev(ws.clone(), &[channels, 1, width]);
    // The window of token `t` is `t..t + width` (clipped to the sequence): the
    // later tokens do read it, the earlier ones must not.
    for bad_token in [2, 7] {
        for bad in BAD {
            let mut xs = values(tokens * channels, 1, 2.0);
            xs[bad_token * channels + 5] = bad;
            let y = causal_conv_silu(&dev(xs.clone(), &[tokens, channels]), &w).expect("conv");
            let want =
                reference::causal_conv_silu(&to_f64s(&xs), &to_f64s(&ws), tokens, channels, width);
            check_contained(
                &format!("conv {bad} in token {bad_token}"),
                &host(&y),
                &want,
                channels,
                Reads::AllNonFinite,
                |row, col| col == 5 && (bad_token..bad_token + width).contains(&row),
            );
        }
    }
}

#[test]
fn a_very_large_finite_value_in_the_convolution_input_is_not_taken_for_a_bad_one() {
    let (tokens, channels, width) = (8, 64, 4);
    let ws: Vec<bf16> = from_f32s(&values(channels * width, 2, 1.0));
    let mut xs = values(tokens * channels, 1, 2.0);
    xs[(tokens - 1) * channels + 5] = 3.0e38;
    let y = causal_conv_silu(
        &dev(xs.clone(), &[tokens, channels]),
        &dev(ws.clone(), &[channels, 1, width]),
    )
    .expect("conv");
    let want = reference::causal_conv_silu(&to_f64s(&xs), &to_f64s(&ws), tokens, channels, width);
    // Only the last token reads it, and it may overflow there.
    check_contained(
        "conv 3e38 in the last token",
        &host(&y),
        &want,
        channels,
        Reads::Anything,
        |row, col| row == tokens - 1 && col == 5,
    );
}

#[test]
fn a_bad_value_in_the_delta_rule_reaches_only_the_tokens_that_read_it() {
    let (tokens, heads, dim) = (8, 2, 16);
    let n = tokens * heads * dim;
    let unit = |seed| -> Vec<f32> {
        values(tokens * heads, seed, 0.5)
            .into_iter()
            .map(|v| v + 0.5)
            .collect()
    };
    let (decay, beta) = (unit(4), unit(5));
    // Head 0 of token `t`, element 3. A bad query only spoils its own token's
    // output; a bad key or value goes into the state and so into every later
    // token (a bad key all of the head, a bad value its own column).
    for bad_token in [3, tokens - 1] {
        for which in 0..3 {
            for bad in BAD {
                let mut inputs = [values(n, 1, 1.0), values(n, 2, 1.0), values(n, 3, 1.0)];
                inputs[which][bad_token * heads * dim + 3] = bad;
                let tensor = |i: usize| dev(inputs[i].clone(), &[tokens, heads * dim]);
                let y = gated_delta(
                    &tensor(0),
                    &tensor(1),
                    &tensor(2),
                    &dev(decay.clone(), &[tokens, heads]),
                    &dev(beta.clone(), &[tokens, heads]),
                    dim,
                )
                .expect("gated delta");
                let want = reference::gated_delta(
                    &to_f64s(&inputs[0]),
                    &to_f64s(&inputs[1]),
                    &to_f64s(&inputs[2]),
                    &to_f64s(&decay),
                    &to_f64s(&beta),
                    tokens,
                    heads,
                    dim,
                );
                let name = ["q", "k", "v"][which];
                check_contained(
                    &format!("delta {bad} in {name} of token {bad_token}"),
                    &host(&y),
                    &want,
                    heads * dim,
                    Reads::AllNonFinite,
                    |row, col| match which {
                        0 => row == bad_token && col < dim,
                        1 => row >= bad_token && col < dim,
                        _ => row >= bad_token && col == 3,
                    },
                );
            }
        }
    }
}
