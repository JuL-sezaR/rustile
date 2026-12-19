//! The kernels of linear attention on the GPU against the CPU references.
//! Needs a GPU.

mod common;

use common::{Reads, check_contained, dev, from_f32s, host, rnd, to_f64s, worst};
use cutile::half::bf16;
use cutile::prelude::*;
use std::sync::{Mutex, PoisonError};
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

/// The convolution of random inputs against the reference.
fn check_conv(tokens: usize, channels: usize, width: usize) {
    let xs = values(tokens * channels, 1, 2.0);
    let ws: Vec<bf16> = from_f32s(&values(channels * width, 2, 1.0));
    let x = dev(xs.clone(), &[tokens, channels]);
    let w = dev(ws.clone(), &[channels, 1, width]);
    let y = causal_conv_silu(&x, &w).expect("convolution");
    assert_eq!(y.shape(), [tokens as i32, channels as i32]);
    let want = reference::causal_conv_silu(&to_f64s(&xs), &to_f64s(&ws), tokens, channels, width);
    close(&format!("conv {tokens}x{channels}x{width}"), &y, &want);
}

#[test]
fn the_convolution_matches_the_reference() {
    // ARC's 6144 channels, and sizes around the tiles.
    for (tokens, channels, width) in [
        (23, 6144, 4),
        (129, 6144, 4),
        (1, 64, 4),
        (33, 65, 4),
        (5, 3, 2),
        (4, 7, 1),
    ] {
        check_conv(tokens, channels, width);
    }
}

/// One test per length, so that each can be run alone. Above 64 tokens the
/// kernel works in blocks of 64. The 65 channels are one over a tile of
/// columns.
macro_rules! conv_lengths {
    ($($name:ident: $tokens:literal,)*) => {$(
        #[test]
        fn $name() {
            check_conv($tokens, 65, 4);
        }
    )*};
}

conv_lengths! {
    the_convolution_over_65_tokens: 65,
    the_convolution_over_1_token: 1,
    the_convolution_over_16_tokens: 16,
    the_convolution_over_17_tokens: 17,
    the_convolution_over_63_tokens: 63,
    the_convolution_over_64_tokens: 64,
    the_convolution_over_66_tokens: 66,
    the_convolution_over_67_tokens: 67,
    the_convolution_over_100_tokens: 100,
    the_convolution_over_128_tokens: 128,
    the_convolution_over_129_tokens: 129,
    the_convolution_over_321_tokens: 321,
    the_convolution_over_512_tokens: 512,
}

#[test]
fn the_convolution_window_may_be_one_token_longer_than_the_block_tile() {
    // The last tap of a window of `BT + 1` reaches exactly `BT` rows back:
    // the same place in the block before. `BT` is 16 for 5 tokens and 64
    // from 33 tokens on.
    for (tokens, width) in [(5, 17), (65, 65), (129, 65)] {
        check_conv(tokens, 3, width);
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

/// The gated delta rule, one launch at a time. The kernel is compiled again for
/// each new mix of shapes and pointer alignment, and tests run in parallel, so
/// without this several compiles of it run at once, each with its own `ptxas`.
fn delta(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    decay: &Tensor<f32>,
    beta: &Tensor<f32>,
    dim: usize,
) -> Tensor<f32> {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    // A test that failed while holding the lock must not fail the others.
    let _held = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    gated_delta(q, k, v, decay, beta, dim).expect("gated delta")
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
    let y = delta(
        &dev(qs.clone(), &[tokens, heads * dim]),
        &dev(ks.clone(), &[tokens, heads * dim]),
        &dev(vs.clone(), &[tokens, heads * dim]),
        &dev(decay.clone(), &[tokens, heads]),
        &dev(beta.clone(), &[tokens, heads]),
        dim,
    );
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

/// One test per length, so that each can be run alone, with ARC's 16 heads of
/// 128. Above 64 tokens a head's state is carried from one block of rows to
/// the next.
macro_rules! delta_lengths {
    ($($name:ident: $tokens:literal,)*) => {$(
        #[test]
        fn $name() {
            check_delta($tokens, 16, 128);
        }
    )*};
}

delta_lengths! {
    the_delta_rule_over_65_tokens: 65,
    the_delta_rule_over_1_token: 1,
    the_delta_rule_over_16_tokens: 16,
    the_delta_rule_over_17_tokens: 17,
    the_delta_rule_over_63_tokens: 63,
    the_delta_rule_over_64_tokens: 64,
    the_delta_rule_over_66_tokens: 66,
    the_delta_rule_over_67_tokens: 67,
    the_delta_rule_over_100_tokens: 100,
    the_delta_rule_over_128_tokens: 128,
    the_delta_rule_over_129_tokens: 129,
    the_delta_rule_over_321_tokens: 321,
    the_delta_rule_over_512_tokens: 512,
}

#[test]
fn the_delta_rule_over_65_tokens_in_two_small_heads() {
    check_delta(65, 2, 16);
}

#[test]
fn the_delta_rule_over_several_blocks_in_an_odd_number_of_heads_and_in_one() {
    check_delta(129, 3, 16);
    check_delta(130, 1, 16);
}

#[test]
fn the_first_rows_of_a_longer_delta_run_are_those_of_the_shorter_run_bit_for_bit() {
    let (long, short, heads, dim) = (129, 64, 16, 128);
    let inputs = [1, 2, 3].map(|seed| values(long * heads * dim, seed, 1.0));
    let gates = [4, 5].map(|seed| {
        values(long * heads, seed, 0.5)
            .into_iter()
            .map(|v| v + 0.5)
            .collect::<Vec<f32>>()
    });
    let run = |tokens: usize| -> Vec<u32> {
        let input = |i: usize| {
            dev(
                inputs[i][..tokens * heads * dim].to_vec(),
                &[tokens, heads * dim],
            )
        };
        let gate = |i: usize| dev(gates[i][..tokens * heads].to_vec(), &[tokens, heads]);
        let y = delta(&input(0), &input(1), &input(2), &gate(0), &gate(1), dim);
        host(&y).into_iter().map(f32::to_bits).collect()
    };
    assert_eq!(run(long)[..short * heads * dim], run(short)[..]);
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

    let w: Tensor<bf16> = dev(from_f32s(&rnd(8 * 18, 2)), &[8, 1, 18]);
    expect_shape_error(causal_conv_silu(&x, &w), "a window over BT + 1 = 17");
    let long = dev(vec![0.0f32; 513], &[513, 1]);
    let w: Tensor<bf16> = dev(from_f32s(&rnd(4, 2)), &[1, 1, 4]);
    expect_shape_error(causal_conv_silu(&long, &w), "513 tokens");
    // From 33 tokens on the block tile is 64 rows, so 65 is the widest window.
    let x65 = dev(vec![0.0f32; 65], &[65, 1]);
    let w: Tensor<bf16> = dev(from_f32s(&rnd(66, 2)), &[1, 1, 66]);
    expect_shape_error(causal_conv_silu(&x65, &w), "a window over BT + 1 = 65");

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
    let long = dev(vec![0.0f32; 513 * 16], &[513, 16]);
    let gates = dev(vec![0.5f32; 513], &[513, 1]);
    expect_shape_error(
        gated_delta(&long, &long, &long, &gates, &gates, 16),
        "513 tokens",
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
fn a_bad_value_before_a_block_boundary_spoils_only_the_four_rows_that_read_it() {
    // Row 62 is in the first block of 64; with width 4, rows 62 to 65 read
    // it, two of them in the second block. Column 64 is in the second tile of
    // columns, and a third block of rows follows.
    let (tokens, channels, width, bad_token) = (129, 65, 4, 62);
    let ws: Vec<bf16> = from_f32s(&values(channels * width, 2, 1.0));
    let w = dev(ws.clone(), &[channels, 1, width]);
    for bad_col in [5, 64] {
        for bad in BAD {
            let mut xs = values(tokens * channels, 1, 2.0);
            xs[bad_token * channels + bad_col] = bad;
            let y = causal_conv_silu(&dev(xs.clone(), &[tokens, channels]), &w).expect("conv");
            let want =
                reference::causal_conv_silu(&to_f64s(&xs), &to_f64s(&ws), tokens, channels, width);
            check_contained(
                &format!("conv {bad} in token {bad_token}, column {bad_col}"),
                &host(&y),
                &want,
                channels,
                Reads::AllNonFinite,
                |row, col| col == bad_col && (62..=65).contains(&row),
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
                let y = delta(
                    &tensor(0),
                    &tensor(1),
                    &tensor(2),
                    &dev(decay.clone(), &[tokens, heads]),
                    &dev(beta.clone(), &[tokens, heads]),
                    dim,
                );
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

#[test]
fn a_bad_key_in_the_second_block_of_the_delta_rule_spoils_the_rest_of_its_head() {
    // Token 70 is in the second block of 64 rows. The state it spoils has to
    // reach the third block, and the rows before 70 must not change.
    let (tokens, heads, dim, bad_token) = (129, 2, 16, 70);
    let n = tokens * heads * dim;
    let unit = |seed| -> Vec<f32> {
        values(tokens * heads, seed, 0.5)
            .into_iter()
            .map(|v| v + 0.5)
            .collect()
    };
    let (decay, beta) = (unit(4), unit(5));
    let (qs, vs) = (values(n, 1, 1.0), values(n, 3, 1.0));
    for bad in BAD {
        let mut ks = values(n, 2, 1.0);
        ks[bad_token * heads * dim + 3] = bad;
        let y = delta(
            &dev(qs.clone(), &[tokens, heads * dim]),
            &dev(ks.clone(), &[tokens, heads * dim]),
            &dev(vs.clone(), &[tokens, heads * dim]),
            &dev(decay.clone(), &[tokens, heads]),
            &dev(beta.clone(), &[tokens, heads]),
            dim,
        );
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
        check_contained(
            &format!("delta {bad} in k of token {bad_token} of {tokens}"),
            &host(&y),
            &want,
            heads * dim,
            Reads::AllNonFinite,
            |row, col| row >= bad_token && col < dim,
        );
    }
}
