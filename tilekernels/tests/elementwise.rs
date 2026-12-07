//! The elementwise kernels on the GPU against the CPU references. Needs a
//! GPU.

mod common;

use common::{dev, host, rnd, to_f64s, worst};
use cutile::prelude::*;
use tilekernels::{KernelError, add, reference, sigmoid_mul, silu_mul};

type Op = fn(&Tensor<f32>, &Tensor<f32>) -> Result<Tensor<f32>, KernelError>;
type Reference = fn(&[f64], &[f64]) -> Vec<f64>;

const OPS: [(&str, Op, Reference); 3] = [
    ("silu_mul", silu_mul, reference::silu_mul),
    ("sigmoid_mul", sigmoid_mul, reference::sigmoid_mul),
    ("add", add, reference::add),
];

/// Values in [-20, 20), so the sigmoid runs from about 0 to about 1.
fn values(n: usize, seed: u64) -> Vec<f32> {
    rnd(n, seed).into_iter().map(|v| v * 20.0).collect()
}

fn check(rows: usize, cols: usize, a: &[f32], b: &[f32]) {
    let (x, y) = (
        dev(a.to_vec(), &[rows, cols]),
        dev(b.to_vec(), &[rows, cols]),
    );
    for (name, op, want) in OPS {
        let out = op(&x, &y).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(out.shape(), [rows as i32, cols as i32]);
        let got = to_f64s(&host(&out));
        let want = want(&to_f64s(a), &to_f64s(b));
        let ratio = worst(
            got.iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs() / (1e-6 + 1e-5 * w.abs())),
        );
        println!("{name} {rows}x{cols}: worst error / limit {ratio:.3}");
        assert!(
            ratio <= 1.0,
            "{name} {rows}x{cols}: {ratio:.3} times the limit"
        );
    }
}

#[test]
fn they_match_the_reference_on_sizes_around_the_tile() {
    // 16 x 256 is the tile; the rest are one over, one under and ARC's sizes.
    for (rows, cols) in [
        (16, 256),
        (17, 257),
        (15, 255),
        (1, 1),
        (23, 3584),
        (23, 2048),
    ] {
        let n = rows * cols;
        check(rows, cols, &values(n, 1), &values(n, 2));
    }
}

#[test]
fn a_very_negative_gate_gives_zero_not_nan() {
    let (rows, cols) = (3, 5);
    let low = vec![-200.0f32; rows * cols];
    let ones = vec![1.0f32; rows * cols];
    check(rows, cols, &low, &ones);
    check(rows, cols, &ones, &low);
}

#[test]
fn wrong_shapes_are_reported_before_launching() {
    let a = dev(vec![1.0f32; 6], &[2, 3]);
    let b = dev(vec![1.0f32; 6], &[3, 2]);
    let flat = dev(vec![1.0f32; 6], &[6]);
    for (name, op, _) in OPS {
        assert!(matches!(op(&a, &b), Err(KernelError::Shape(_))), "{name}");
        assert!(
            matches!(op(&flat, &flat), Err(KernelError::Shape(_))),
            "{name}"
        );
    }
}
