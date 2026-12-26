//! The kernels of full attention on the GPU against the CPU references.
//! Needs a GPU.

mod common;

use common::{Reads, check_contained, dev, host, rnd, to_f64s, worst};
use cutile::prelude::*;
use std::sync::{Mutex, PoisonError};
use tilekernels::tiles::MAX_SEQUENCE;
use tilekernels::{KernelError, grouped_causal_attention, reference, rotate_pairs, take_blocks};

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

#[test]
fn take_blocks_matches_the_reference() {
    // (rows, width, blocks in x, first, step, count): ARC's q and gate halves
    // of q_proj, and a size around the row tile.
    for (rows, width, blocks, first, step, count) in [
        (23, 256, 16, 0, 2, 8),
        (23, 256, 16, 1, 2, 8),
        (23, 128, 48, 16, 1, 16),
        (17, 32, 5, 4, 1, 1),
        (1, 1, 3, 2, 1, 1),
    ] {
        let cols = width * blocks;
        let xs = rnd(rows * cols, 1);
        let x = dev(xs.clone(), &[rows, cols]);
        let y = take_blocks(&x, width, first, step, count).expect("take_blocks");
        assert_eq!(y.shape(), [rows as i32, (count * width) as i32]);
        let want = reference::take_blocks(&to_f64s(&xs), rows, cols, width, first, step, count);
        close(
            &format!("take_blocks {rows}x{width} from {first}"),
            &y,
            &want,
        );
    }
}

#[test]
fn rotate_pairs_matches_the_reference() {
    // (rows, heads, dim, half): ARC's q and k heads, then small cases.
    for (rows, heads, dim, half) in [
        (23, 8, 256, 32),
        (23, 2, 256, 32),
        (17, 3, 8, 2),
        (1, 1, 2, 1),
    ] {
        let cols = heads * dim;
        let xs = rnd(rows * cols, 1);
        let cs = rnd(rows * dim, 2);
        let ss = rnd(rows * dim, 3);
        let x = dev(xs.clone(), &[rows, cols]);
        let cos = dev(cs.clone(), &[rows, dim]);
        let sin = dev(ss.clone(), &[rows, dim]);
        let y = rotate_pairs(&x, &cos, &sin, half).expect("rotate_pairs");
        let want = reference::rotate_pairs(
            &to_f64s(&xs),
            &to_f64s(&cs),
            &to_f64s(&ss),
            rows,
            cols,
            dim,
            half,
        );
        close(&format!("rotate_pairs {rows}x{heads}x{dim}"), &y, &want);
    }
}

/// Attention, one launch at a time. The kernel is compiled again for each new
/// mix of shapes and pointer alignment, and a compile for 64 rows and heads of
/// 256 takes about 3 GiB of host memory. Tests run in parallel, so without
/// this several of those compiles run at once.
fn attention(q: &Tensor<f32>, k: &Tensor<f32>, v: &Tensor<f32>, dim: usize) -> Tensor<f32> {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    // A test that failed while holding the lock must not fail the others.
    let _held = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    grouped_causal_attention(q, k, v, dim).expect("attention")
}

fn check_attention(tokens: usize, heads: usize, kv_heads: usize, dim: usize) {
    // q is scaled up so the weights are far from uniform.
    let qs: Vec<f32> = rnd(tokens * heads * dim, 1)
        .into_iter()
        .map(|v| v * 8.0)
        .collect();
    let ks = rnd(tokens * kv_heads * dim, 2);
    let vs = rnd(tokens * kv_heads * dim, 3);
    check_inputs(
        &format!("attention {tokens}x{heads}/{kv_heads}x{dim}"),
        [&qs, &ks, &vs],
        (tokens, heads, kv_heads, dim),
    );
}

/// Attention of the given `q`, `k` and `v` against the reference.
fn check_inputs(
    label: &str,
    [qs, ks, vs]: [&[f32]; 3],
    (tokens, heads, kv_heads, dim): (usize, usize, usize, usize),
) {
    let q = dev(qs.to_vec(), &[tokens, heads * dim]);
    let k = dev(ks.to_vec(), &[tokens, kv_heads * dim]);
    let v = dev(vs.to_vec(), &[tokens, kv_heads * dim]);
    let y = attention(&q, &k, &v, dim);
    assert_eq!(y.shape(), [tokens as i32, (heads * dim) as i32]);
    let want = reference::attention(
        &to_f64s(qs),
        &to_f64s(ks),
        &to_f64s(vs),
        tokens,
        heads,
        kv_heads,
        dim,
    );
    close(label, &y, &want);
}

#[test]
fn attention_matches_the_reference() {
    // ARC's heads at one token, the reference's 23 and around the tile.
    for tokens in [1, 23, 32, 33] {
        check_attention(tokens, 8, 2, 256);
    }
    check_attention(7, 4, 4, 16);
    check_attention(40, 2, 1, 64);
}

/// One test per length, so that each can be run alone, with ARC's 8 heads of
/// 256 over 2. Above 64 tokens a query walks more than one block of keys.
macro_rules! attention_lengths {
    ($($name:ident: $tokens:literal,)*) => {$(
        #[test]
        fn $name() {
            check_attention($tokens, 8, 2, 256);
        }
    )*};
}

attention_lengths! {
    attention_over_65_tokens: 65,
    attention_over_1_token: 1,
    attention_over_16_tokens: 16,
    attention_over_17_tokens: 17,
    attention_over_63_tokens: 63,
    attention_over_64_tokens: 64,
    attention_over_66_tokens: 66,
    attention_over_67_tokens: 67,
    attention_over_100_tokens: 100,
    attention_over_128_tokens: 128,
    attention_over_129_tokens: 129,
    attention_over_321_tokens: 321,
    attention_over_512_tokens: 512,
}

#[test]
fn attention_over_65_tokens_in_small_heads() {
    check_attention(65, 4, 2, 16);
}

/// Attention over 129 tokens in which the keys of the `spikes` tokens score
/// about `4 * bump` against every query, and every other key about 0: enough
/// that the block holding the largest score decides the output, and little
/// enough that the other blocks still show in it. The last row's largest score
/// is at token `top`, and row 127's at token `top_127`.
fn check_spikes(label: &str, spikes: &[(usize, f32)], top: usize, top_127: usize) {
    let (tokens, heads, kv_heads, dim) = (129, 4, 2, 16);
    let qs: Vec<f32> = rnd(tokens * heads * dim, 1)
        .into_iter()
        .map(|v| 1.0 + 0.1 * v)
        .collect();
    let mut ks: Vec<f32> = rnd(tokens * kv_heads * dim, 2)
        .into_iter()
        .map(|v| 0.25 * v)
        .collect();
    for &(token, bump) in spikes {
        for x in &mut ks[token * kv_heads * dim..][..kv_heads * dim] {
            *x += bump;
        }
    }
    let vs = rnd(tokens * kv_heads * dim, 3);
    for (row, want) in [(128, top), (127, top_127)] {
        let query = &qs[row * heads * dim..][..dim];
        let score = |token: usize| -> f32 {
            let key = &ks[token * kv_heads * dim..][..dim];
            query.iter().zip(key).map(|(a, b)| a * b).sum()
        };
        let largest = (0..=row).max_by(|&a, &b| score(a).total_cmp(&score(b)));
        assert_eq!(largest, Some(want), "{label}: the inputs of row {row}");
    }
    check_inputs(label, [&qs, &ks, &vs], (tokens, heads, kv_heads, dim));
}

#[test]
fn attention_with_the_largest_score_in_the_first_key_block() {
    // No later block raises the maximum: they are weighed against block 0's.
    check_spikes("largest score at token 5", &[(5, 1.0)], 5, 5);
}

#[test]
fn attention_with_the_largest_score_in_the_last_key_block() {
    // Rows 100 to 127 raise the maximum in the second block and row 128 in the
    // third: what the earlier blocks gave has to be scaled down.
    check_spikes(
        "largest scores at tokens 100 and 128",
        &[(100, 0.5), (128, 1.0)],
        128,
        100,
    );
}

fn expect_shape_error<T>(result: Result<T, KernelError>, what: &str) {
    assert!(matches!(result, Err(KernelError::Shape(_))), "{what}");
}

#[test]
fn wrong_arguments_are_reported_before_launching() {
    let x = dev(rnd(4 * 8, 1), &[4, 8]);
    expect_shape_error(take_blocks(&x, 3, 0, 1, 1), "width not a power of two");
    expect_shape_error(take_blocks(&x, 4, 1, 1, 2), "past the last block");
    expect_shape_error(take_blocks(&x, 4, 0, 1, 0), "no blocks");
    expect_shape_error(take_blocks(&x, 4, usize::MAX, 1, 1), "first overflows");
    // One block, taken so often that the output's width wraps back to 8.
    expect_shape_error(
        take_blocks(&x, 8, 0, 0, (1 << 61) + 1),
        "count times width overflows",
    );

    let table = dev(rnd(4 * 8, 2), &[4, 8]);
    expect_shape_error(
        rotate_pairs(&x, &table, &table, 3),
        "half not a power of two",
    );
    expect_shape_error(rotate_pairs(&x, &table, &table, 8), "dim below two halves");
    let short = dev(rnd(3 * 8, 2), &[3, 8]);
    expect_shape_error(rotate_pairs(&x, &short, &table, 4), "cos has fewer rows");

    let k = dev(rnd(4 * 4, 3), &[4, 4]);
    expect_shape_error(grouped_causal_attention(&x, &k, &k, 3), "head dim");
    expect_shape_error(grouped_causal_attention(&x, &k, &x, 4), "k and v differ");
    let three = dev(rnd(4 * 12, 3), &[4, 12]);
    expect_shape_error(
        grouped_causal_attention(&x, &three, &three, 4),
        "2 heads over 3",
    );
    let wide = dev(vec![0.0f32; 1024], &[1, 1024]);
    expect_shape_error(take_blocks(&wide, 512, 0, 1, 1), "width over the limit");
    expect_shape_error(
        rotate_pairs(&wide, &wide, &wide, 512),
        "half over the limit",
    );
    expect_shape_error(
        grouped_causal_attention(&wide, &wide, &wide, 512),
        "head over the limit",
    );
    // 513 tokens; the length tests above accept everything up to 512.
    let long = dev(vec![0.0f32; (MAX_SEQUENCE + 1) * 4], &[MAX_SEQUENCE + 1, 4]);
    expect_shape_error(
        grouped_causal_attention(&long, &long, &long, 4),
        "sequence over the limit",
    );
}

/// Attention with one bad element, in `q`, `k` or `v` of token `bad_token`
/// (head 1, key/value head 0 and column 3). 4 query heads over 2 key/value
/// heads of 16, so heads 0 and 1 read key/value head 0. `bad` may be a very
/// large finite value too, which nothing must take for a bad one.
fn check_bad_attention(tokens: usize, which: &str, bad_token: usize, bad: f32) {
    let (heads, kv_heads, dim) = (4, 2, 16);
    let mut q: Vec<f32> = rnd(tokens * heads * dim, 1)
        .into_iter()
        .map(|v| v * 8.0)
        .collect();
    let mut k = rnd(tokens * kv_heads * dim, 2);
    let mut v = rnd(tokens * kv_heads * dim, 3);
    match which {
        "q" => q[(bad_token * heads + 1) * dim + 3] = bad,
        "k" => {
            k[(bad_token * kv_heads) * dim + 3] = bad;
            // A score of -inf is a legitimate weight 0, so an `inf` key spoils
            // a row only if its query is positive there. Make one such reader:
            // head 0 of the bad token itself.
            let own = &mut q[(bad_token * heads) * dim + 3];
            *own = own.abs();
        }
        _ => v[(bad_token * kv_heads) * dim + 3] = bad,
    }
    let y = attention(
        &dev(q.clone(), &[tokens, heads * dim]),
        &dev(k.clone(), &[tokens, kv_heads * dim]),
        &dev(v.clone(), &[tokens, kv_heads * dim]),
        dim,
    );
    let want = reference::attention(
        &to_f64s(&q),
        &to_f64s(&k),
        &to_f64s(&v),
        tokens,
        heads,
        kv_heads,
        dim,
    );
    let large = bad.is_finite();
    let reads = match (which, large, bad.is_nan()) {
        // A very large finite value may overflow where it is read, or not.
        (_, true, _) => Reads::Anything,
        // An `inf` key gives a score of +inf or -inf, and -inf is weight 0.
        ("k", _, false) => Reads::AsReference,
        _ => Reads::AllNonFinite,
    };
    check_contained(
        &format!("attention {bad} in {which} of token {bad_token} of {tokens}"),
        &host(&y),
        &want,
        heads * dim,
        reads,
        |row, col| {
            let head = col / dim;
            match which {
                // Its own query row.
                "q" => row == bad_token && head == 1,
                // Every row from the bad token on that reads the key.
                "k" => row >= bad_token && head < 2,
                // Every row from the bad token on, in the one column.
                _ => row >= bad_token && head < 2 && col % dim == 3,
            }
        },
    );
}

#[test]
fn a_bad_value_in_attention_reaches_only_the_tokens_that_read_it() {
    for bad_token in [3, 7] {
        for which in ["q", "k", "v"] {
            for bad in [f32::INFINITY, f32::NAN] {
                check_bad_attention(8, which, bad_token, bad);
            }
        }
    }
}

#[test]
fn a_bad_value_in_attention_over_several_key_blocks_stays_with_its_readers() {
    // Of 129 tokens: token 3 is in the first block of 64 and its flag has to
    // reach the third, token 70 is in the second, and token 128 is the only
    // real one of the third.
    for bad_token in [3, 70, 128] {
        for which in ["q", "k", "v"] {
            for bad in [f32::INFINITY, f32::NAN] {
                check_bad_attention(129, which, bad_token, bad);
            }
        }
    }
}

#[test]
fn a_very_large_finite_value_in_attention_is_not_taken_for_a_bad_one() {
    // 3e38 in the value of the last token: no earlier row may change.
    check_bad_attention(8, "v", 7, 3.0e38);
    check_bad_attention(129, "v", 70, 3.0e38);
}
