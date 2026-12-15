//! The elementwise kernels on the GPU against the CPU references. Needs a
//! GPU.

mod common;

use common::{dev, host, rnd, to_f64s, worst};
use cutile::prelude::*;
use tilekernels::{KernelError, add, reference, relu, sigmoid_mul, silu_mul, standardize};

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

// `relu` and `standardize` are for ARC's signal heads: `relu` between their two
// linear layers, `standardize` before the first.

/// ARC's sizes (the head's 256 units, the hidden width 1024) and ones around
/// the 16 x 256 tile.
const SIZES: [(usize, usize); 6] = [(1, 1024), (1, 256), (3, 65), (17, 257), (16, 256), (1, 1)];

fn same(got: f64, want: f64) -> bool {
    got == want || (got.is_nan() && want.is_nan())
}

fn check_relu(rows: usize, cols: usize, x: &[f32]) {
    let out = relu(&dev(x.to_vec(), &[rows, cols])).unwrap_or_else(|e| panic!("relu: {e}"));
    assert_eq!(out.shape(), [rows as i32, cols as i32]);
    let got = to_f64s(&host(&out));
    let want = reference::relu(&to_f64s(x));
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!(
            same(g, w),
            "relu {rows}x{cols} element {i}: got {g}, want {w}"
        );
    }
}

#[test]
fn relu_is_exact_on_sizes_around_the_tile() {
    for (rows, cols) in SIZES {
        check_relu(rows, cols, &values(rows * cols, 3));
    }
}

#[test]
fn relu_keeps_nan_and_infinities_instead_of_hiding_them() {
    // `x > 0 ? x : 0` would turn the NaN into 0 and hide a bad value.
    let x = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        2.0,
        -0.0,
        0.0,
    ];
    check_relu(1, x.len(), &x);
    let out = host(&relu(&dev(x.to_vec(), &[1, x.len()])).unwrap());
    assert!(out[0].is_nan(), "NaN became {}", out[0]);
    assert_eq!(out[1], f32::INFINITY);
    assert_eq!(&out[2..], [0.0, 0.0, 2.0, 0.0, 0.0]);
}

fn standardize_inputs(rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mean = rnd(cols, 5).into_iter().map(|v| v * 5.0).collect();
    // In [0.5, 2): a standard deviation is positive.
    let scale = rnd(cols, 6).into_iter().map(|v| 1.25 + 0.75 * v).collect();
    (values(rows * cols, 4), mean, scale)
}

fn run_standardize(
    rows: usize,
    cols: usize,
    x: &[f32],
    mean: &[f32],
    scale: &[f32],
) -> Result<Vec<f32>, KernelError> {
    let out = standardize(
        &dev(x.to_vec(), &[rows, cols]),
        &dev(mean.to_vec(), &[cols]),
        &dev(scale.to_vec(), &[cols]),
    )?;
    assert_eq!(out.shape(), [rows as i32, cols as i32]);
    Ok(host(&out))
}

#[test]
fn standardize_matches_the_reference_on_sizes_around_the_tile() {
    for (rows, cols) in SIZES {
        let (x, mean, scale) = standardize_inputs(rows, cols);
        let got = to_f64s(&run_standardize(rows, cols, &x, &mean, &scale).unwrap());
        let want =
            reference::standardize(&to_f64s(&x), &to_f64s(&mean), &to_f64s(&scale), rows, cols);
        let ratio = worst(
            got.iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs() / (1e-6 + 1e-5 * w.abs())),
        );
        println!("standardize {rows}x{cols}: worst error / limit {ratio:.3}");
        assert!(
            ratio <= 1.0,
            "standardize {rows}x{cols}: {ratio:.3} times the limit"
        );
    }
}

#[test]
fn a_bad_value_in_x_stays_in_its_own_element() {
    // 65 columns: the last is alone in its column block, and its mean and scale
    // are read from a tile that is otherwise padding.
    let (rows, cols) = (3, 65);
    let (mut x, mean, scale) = standardize_inputs(rows, cols);
    x[65 + 64] = f32::NAN;
    x[2 * 65 + 3] = f32::INFINITY;
    let got = run_standardize(rows, cols, &x, &mean, &scale).unwrap();
    assert!(got[65 + 64].is_nan());
    assert_eq!(got[2 * 65 + 3], f32::INFINITY);
    let want = reference::standardize(&to_f64s(&x), &to_f64s(&mean), &to_f64s(&scale), rows, cols);
    for (i, (&g, &w)) in to_f64s(&got).iter().zip(&want).enumerate() {
        if i != 65 + 64 && i != 2 * 65 + 3 {
            assert!(
                (g - w).abs() <= 1e-6 + 1e-5 * w.abs(),
                "element {i}: got {g}, want {w}"
            );
        }
    }
}

#[test]
fn a_zero_scale_gives_infinity_or_nan_instead_of_being_hidden() {
    let got = run_standardize(1, 3, &[1.0, 2.0, -1.0], &[0.0, 2.0, 0.0], &[0.0, 0.0, 0.0]).unwrap();
    assert_eq!(got[0], f32::INFINITY);
    assert!(got[1].is_nan(), "0 / 0 gave {}", got[1]);
    assert_eq!(got[2], f32::NEG_INFINITY);
}

#[test]
fn relu_and_standardize_report_wrong_shapes_before_launching() {
    let flat = dev(vec![1.0f32; 6], &[6]);
    assert!(matches!(relu(&flat), Err(KernelError::Shape(_))));
    let x = dev(vec![1.0f32; 6], &[2, 3]);
    let col = |n: usize| dev(vec![1.0f32; n], &[n]);
    let two_d = dev(vec![1.0f32; 3], &[1, 3]);
    for (what, mean, scale) in [
        ("a mean of 2", &col(2), &col(3)),
        ("a scale of 4", &col(3), &col(4)),
        ("a 2-D mean", &two_d, &col(3)),
        ("a 2-D scale", &col(3), &two_d),
    ] {
        assert!(
            matches!(standardize(&x, mean, scale), Err(KernelError::Shape(_))),
            "{what}"
        );
    }
    assert!(matches!(
        standardize(&flat, &col(6), &col(6)),
        Err(KernelError::Shape(_))
    ));
}
