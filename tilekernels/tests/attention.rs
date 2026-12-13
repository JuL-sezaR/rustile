//! The kernels of full attention on the GPU against the CPU references.
//! Needs a GPU.

mod common;

use common::{check_contained, dev, host, rnd, to_f64s, worst};
use cutile::prelude::*;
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

fn check_attention(tokens: usize, heads: usize, kv_heads: usize, dim: usize) {
    // q is scaled up so the weights are far from uniform.
    let qs: Vec<f32> = rnd(tokens * heads * dim, 1)
        .into_iter()
        .map(|v| v * 8.0)
        .collect();
    let ks = rnd(tokens * kv_heads * dim, 2);
    let vs = rnd(tokens * kv_heads * dim, 3);
    let q = dev(qs.clone(), &[tokens, heads * dim]);
    let k = dev(ks.clone(), &[tokens, kv_heads * dim]);
    let v = dev(vs.clone(), &[tokens, kv_heads * dim]);
    let y = grouped_causal_attention(&q, &k, &v, dim).expect("attention");
    assert_eq!(y.shape(), [tokens as i32, (heads * dim) as i32]);
    let want = reference::attention(
        &to_f64s(&qs),
        &to_f64s(&ks),
        &to_f64s(&vs),
        tokens,
        heads,
        kv_heads,
        dim,
    );
    close(
        &format!("attention {tokens}x{heads}/{kv_heads}x{dim}"),
        &y,
        &want,
    );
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
    let long = dev(vec![0.0f32; (MAX_SEQUENCE + 1) * 4], &[MAX_SEQUENCE + 1, 4]);
    expect_shape_error(
        grouped_causal_attention(&long, &long, &long, 4),
        "sequence over the limit",
    );
}

#[test]
fn a_bad_value_in_the_last_token_of_attention_stays_in_that_token() {
    // 4 query heads over 2 key/value heads of 16, so heads 0 and 1 read key
    // and value head 0.
    let (tokens, heads, kv_heads, dim) = (8, 4, 2, 16);
    let last = tokens - 1;
    for bad in [f32::INFINITY, f32::NAN] {
        for which in ["q", "k", "v"] {
            let mut q: Vec<f32> = rnd(tokens * heads * dim, 1)
                .into_iter()
                .map(|v| v * 8.0)
                .collect();
            let mut k = rnd(tokens * kv_heads * dim, 2);
            let mut v = rnd(tokens * kv_heads * dim, 3);
            match which {
                // Query head 1, so only that head's last row is spoiled.
                "q" => q[(last * heads + 1) * dim + 3] = bad,
                // Key head 0 spoils the last row of the two heads reading it.
                "k" => k[(last * kv_heads) * dim + 3] = bad,
                // Value head 0, column 3: the last row of its two heads in
                // that column. No earlier token reads it.
                _ => v[(last * kv_heads) * dim + 3] = bad,
            }
            let y = grouped_causal_attention(
                &dev(q.clone(), &[tokens, heads * dim]),
                &dev(k.clone(), &[tokens, kv_heads * dim]),
                &dev(v.clone(), &[tokens, kv_heads * dim]),
                dim,
            )
            .expect("attention");
            let want = reference::attention(
                &to_f64s(&q),
                &to_f64s(&k),
                &to_f64s(&v),
                tokens,
                heads,
                kv_heads,
                dim,
            );
            check_contained(
                &format!("attention {bad} in {which} of the last token"),
                &host(&y),
                &want,
                heads * dim,
                |row, col| {
                    let head = col / dim;
                    row == last
                        && match which {
                            "q" => head == 1,
                            "k" => head < 2,
                            _ => head < 2 && col % dim == 3,
                        }
                },
            );
        }
    }
}
