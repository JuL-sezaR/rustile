//! The queue's results with the initial contents of its outputs and its
//! waiting varied, compared bit for bit, and what it promises about waiting.
//! Needs a GPU.
//!
//! Every comparison runs three times: with outputs filled with zeros and a
//! wait after every step, as production does, and with outputs filled with
//! NaN. All three run the present code, so they show that results do not
//! depend on initial contents or on waiting. They do not run the code from
//! before the queue; equality with that was checked with
//! `arcmodel/examples/outputbits.rs` on both commits (raw output in
//! `docs/benchmarks/2026-12-26-m2.5-{41325ca,a0d48b8}-outputbits.txt`).
//!
//! The NaN run is what finds an element that no kernel stored: memory that was
//! merely not initialized is often zero, or still holds the right answer of
//! the run before.

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};

use common::{dev, host, rnd};
use cutile::api;
use cutile::cuda_async::device_context::with_device;
use cutile::cuda_core::Stream;
use cutile::half::bf16;
use cutile::prelude::*;
use tilekernels::testing::{filled_outputs, nan_marked, queue_waits, zeroed_and_waited};
use tilekernels::{
    KernelError, add, causal_conv_silu, delta_decay, gated_delta, gather, grouped_causal_attention,
    linear, linear_bf16w, linear_bf16w_split, one_wait, relu, rmsnorm, rmsnorm_zero_centered,
    rotate_pairs, sigmoid, sigmoid_mul, silu_mul, softmax, standardize, take_blocks,
};

fn floats(shape: &[usize], seed: u64) -> Tensor<f32> {
    dev(rnd(shape.iter().product(), seed), shape)
}

/// Values in [0, 1), for decays and write gates.
fn gates(shape: &[usize], seed: u64) -> Tensor<f32> {
    let n = shape.iter().product();
    dev(
        rnd(n, seed).into_iter().map(|v| (v + 1.0) / 2.0).collect(),
        shape,
    )
}

fn halves(shape: &[usize], seed: u64) -> Tensor<bf16> {
    let n = shape.iter().product();
    dev(
        rnd(n, seed).into_iter().map(bf16::from_f32).collect(),
        shape,
    )
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    host(t).into_iter().map(f32::to_bits).collect()
}

/// Runs `run` the three ways and checks that they give the same bits.
fn same_three_ways(label: &str, run: impl Fn() -> Tensor<f32>) {
    let stepped = {
        let _mode = zeroed_and_waited();
        bits(&run())
    };
    let new = bits(&run());
    let filled = filled_outputs();
    let marked = {
        let _mode = nan_marked();
        bits(&run())
    };
    assert!(
        filled_outputs() > filled,
        "{label}: no output was filled with NaN"
    );
    let first = |other: &[u32]| stepped.iter().zip(other).position(|(a, b)| a != b);
    assert_eq!(stepped.len(), new.len(), "{label}");
    assert_eq!(
        first(&new),
        None,
        "{label}: production differs from zeroed and waited"
    );
    assert_eq!(first(&marked), None, "{label}: an element was not stored");
}

fn ok(t: Result<Tensor<f32>, KernelError>) -> Tensor<f32> {
    t.expect("kernel")
}

#[test]
fn elementwise_ops_give_the_same_bits() {
    for (rows, cols) in [(1, 1), (17, 257), (23, 1024)] {
        let shape = [rows, cols];
        let (a, b) = (floats(&shape, 1), floats(&shape, 2));
        let (mean, scale) = (floats(&[cols], 3), gates(&[cols], 4));
        let label = format!("{rows}x{cols}");
        same_three_ways(&format!("add {label}"), || ok(add(&a, &b)));
        same_three_ways(&format!("silu_mul {label}"), || ok(silu_mul(&a, &b)));
        same_three_ways(&format!("sigmoid_mul {label}"), || ok(sigmoid_mul(&a, &b)));
        same_three_ways(&format!("sigmoid {label}"), || ok(sigmoid(&a)));
        same_three_ways(&format!("relu {label}"), || ok(relu(&a)));
        same_three_ways(&format!("standardize {label}"), || {
            ok(standardize(&a, &mean, &scale))
        });
    }
}

#[test]
fn linear_norms_softmax_and_gather_give_the_same_bits() {
    let x = floats(&[23, 100], 1);
    let w = halves(&[70, 100], 2);
    let wf = floats(&[70, 100], 3);
    let bias = floats(&[70], 4);
    same_three_ways("linear_bf16w", || ok(linear_bf16w(&x, &w, None)));
    same_three_ways("linear_bf16w with a bias", || {
        ok(linear_bf16w(&x, &w, Some(&bias)))
    });
    same_three_ways("linear_bf16w_split", || {
        ok(linear_bf16w_split(&x, &w, None))
    });
    same_three_ways("linear_bf16w_split with a bias", || {
        ok(linear_bf16w_split(&x, &w, Some(&bias)))
    });
    same_three_ways("linear", || ok(linear(&x, &wf, None)));
    let gain = floats(&[100], 5);
    let zero_centered = halves(&[100], 6);
    same_three_ways("rmsnorm", || ok(rmsnorm(&x, &gain, 1e-6)));
    same_three_ways("rmsnorm_zero_centered", || {
        ok(rmsnorm_zero_centered(&x, &zero_centered, 1e-6))
    });
    same_three_ways("softmax", || ok(softmax(&x)));
    let table = floats(&[50, 300], 7);
    let ids = dev((0..23).map(|i| (i * 7) % 50).collect(), &[23]);
    same_three_ways("gather", || ok(gather(&table, &ids)));
}

#[test]
fn attention_and_its_helpers_give_the_same_bits() {
    let x = floats(&[23, 96], 1);
    same_three_ways("take_blocks", || ok(take_blocks(&x, 32, 1, 1, 2)));
    let (cos, sin) = (floats(&[23, 32], 2), floats(&[23, 32], 3));
    same_three_ways("rotate_pairs", || ok(rotate_pairs(&x, &cos, &sin, 8)));
    // One token in the second block.
    let q = floats(&[65, 128], 4);
    let (k, v) = (floats(&[65, 64], 5), floats(&[65, 64], 6));
    same_three_ways("grouped_causal_attention", || {
        ok(grouped_causal_attention(&q, &k, &v, 32))
    });
}

#[test]
fn linear_attention_kernels_give_the_same_bits() {
    let x = floats(&[65, 100], 1);
    let w = halves(&[100, 1, 4], 2);
    same_three_ways("causal_conv_silu", || ok(causal_conv_silu(&x, &w)));
    let a = floats(&[65, 5], 3);
    let (a_log, dt_bias) = (floats(&[5], 4), halves(&[5], 5));
    same_three_ways("delta_decay", || ok(delta_decay(&a, &a_log, &dt_bias)));
    // One token, one tile, and a last tile of one token.
    for tokens in [1, 64, 129] {
        let shape = [tokens, 3 * 16];
        let (q, k, v) = (floats(&shape, 6), floats(&shape, 7), floats(&shape, 8));
        let (decay, beta) = (gates(&[tokens, 3], 9), gates(&[tokens, 3], 10));
        same_three_ways(&format!("gated_delta {tokens}"), || {
            ok(gated_delta(&q, &k, &v, &decay, &beta, 16))
        });
    }
}

/// The inputs of [`chain`]: a small linear-attention layer and an attention.
struct Chain {
    x: Tensor<f32>,
    norm: Tensor<bf16>,
    qkv: Tensor<bf16>,
    conv: Tensor<bf16>,
    a: Tensor<bf16>,
    a_bias: Tensor<f32>,
    a_log: Tensor<f32>,
    dt_bias: Tensor<bf16>,
    b: Tensor<bf16>,
    gain: Tensor<f32>,
    z: Tensor<bf16>,
    cos: Tensor<f32>,
    sin: Tensor<f32>,
    out: Tensor<bf16>,
}

impl Chain {
    fn new(tokens: usize) -> Self {
        Chain {
            x: floats(&[tokens, 64], 1),
            norm: halves(&[64], 2),
            qkv: halves(&[96, 64], 3),
            conv: halves(&[96, 1, 4], 4),
            a: halves(&[2, 64], 5),
            a_bias: floats(&[2], 6),
            a_log: floats(&[2], 7),
            dt_bias: halves(&[2], 8),
            b: halves(&[2, 64], 9),
            gain: floats(&[32], 10),
            z: halves(&[32, 64], 11),
            cos: floats(&[tokens, 16], 12),
            sin: floats(&[tokens, 16], 13),
            out: halves(&[64, 32], 14),
        }
    }
}

/// Every method of the queue, each step reading the ones before, with the
/// intermediates dropped as early as they can be.
fn chain(c: &Chain) -> Tensor<f32> {
    one_wait::<_, KernelError>(|q| {
        let h = q.rmsnorm_zero_centered(&c.x, &c.norm, 1e-6)?;
        let qkv = q.linear_bf16w(&h, &c.qkv, None)?;
        let conv = q.causal_conv_silu(&qkv, &c.conv)?;
        drop(qkv);
        let query = q.take_blocks(&conv, 16, 0, 1, 2)?;
        let key = q.take_blocks(&conv, 16, 2, 1, 2)?;
        let value = q.take_blocks(&conv, 16, 4, 1, 2)?;
        drop(conv);
        let a = q.linear_bf16w(&h, &c.a, Some(&c.a_bias))?;
        let decay = q.delta_decay(&a, &c.a_log, &c.dt_bias)?;
        drop(a);
        let b = q.linear_bf16w(&h, &c.b, None)?;
        let beta = q.sigmoid(&b)?;
        drop(b);
        let recalled = q.gated_delta(&query, &key, &value, &decay, &beta, 16)?;
        drop((query, decay, beta));
        let normed = q.rmsnorm(&recalled, &c.gain, 1e-6)?;
        drop(recalled);
        let z = q.linear_bf16w(&h, &c.z, None)?;
        drop(h);
        let gated = q.silu_mul(&z, &normed)?;
        drop(normed);
        let turned = q.rotate_pairs(&gated, &c.cos, &c.sin, 8)?;
        drop(gated);
        let attended = q.grouped_causal_attention(&turned, &key, &value, 16)?;
        drop((turned, key, value));
        let opened = q.sigmoid_mul(&attended, &z)?;
        drop((attended, z));
        let out = q.linear_bf16w(&opened, &c.out, None)?;
        drop(opened);
        q.add(&c.x, &out)
    })
    .expect("chain")
}

#[test]
fn a_chain_in_one_queue_gives_the_same_bits_and_waits_once() {
    for tokens in [23, 65] {
        let inputs = Chain::new(tokens);
        same_three_ways(&format!("chain {tokens}"), || chain(&inputs));
        let before = queue_waits();
        chain(&inputs);
        assert_eq!(queue_waits() - before, 1, "production waits once");
        let before = queue_waits();
        {
            let _mode = zeroed_and_waited();
            chain(&inputs);
        }
        assert!(
            queue_waits() - before > 19,
            "the zeroed and waited run waits every step"
        );
    }
}

/// A stream no queue and no wrapper runs on.
fn another_stream() -> std::sync::Arc<Stream> {
    with_device(0, |device| device.new_stream())
        .expect("device")
        .expect("stream")
}

/// Whether `t` can be copied on `stream` now, and if not, why.
fn read_on(t: &Tensor<f32>, stream: &std::sync::Arc<Stream>) -> Result<Vec<f32>, String> {
    match t.dup().sync_on(stream) {
        Ok(copy) => Ok(host(&copy)),
        Err(e) => Err(e.to_string()),
    }
}

fn assert_refused(t: &Tensor<f32>, stream: &std::sync::Arc<Stream>) {
    let why = read_on(t, stream).expect_err("read an output that is in flight");
    assert!(why.contains("conflicting in-flight access"), "{why}");
}

#[test]
fn an_output_cannot_be_read_elsewhere_until_the_wait() {
    let a = floats(&[17, 33], 1);
    let doubled: Vec<f32> = host(&a).iter().map(|v| v + v).collect();
    let other = another_stream();
    one_wait::<_, KernelError>(|q| {
        let y = q.add(&a, &a)?;
        assert_refused(&y, &other);
        // Reading an input as well is not a conflict.
        read_on(&a, &other).expect("read an input");
        q.wait()?;
        assert_eq!(read_on(&y, &other).expect("read after the wait"), doubled);
        // The queue goes on, and its new output is closed again.
        let z = q.add(&y, &a)?;
        assert_refused(&z, &other);
        Ok(())
    })
    .expect("queue");
}

#[test]
fn an_error_or_a_panic_in_the_body_still_releases_after_waiting() {
    let a = floats(&[17, 33], 1);
    let doubled: Vec<f32> = host(&a).iter().map(|v| v + v).collect();
    let other = another_stream();

    let mut kept = None;
    let failed = one_wait::<(), KernelError>(|q| {
        kept = Some(q.add(&a, &a)?);
        Err(KernelError::Shape("planted".to_string()))
    });
    assert!(matches!(failed, Err(KernelError::Shape(why)) if why == "planted"));
    let y = kept.take().expect("the output");
    assert_eq!(read_on(&y, &other).expect("read after an error"), doubled);

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        one_wait::<(), KernelError>(|q| {
            kept = Some(q.add(&a, &a)?);
            panic!("planted")
        })
    }));
    assert!(panicked.is_err());
    let y = kept.take().expect("the output");
    assert_eq!(read_on(&y, &other).expect("read after a panic"), doubled);
}

#[test]
fn an_output_with_no_elements_is_a_shape_error() {
    // Metadata only: a tensor with no elements has no memory to allocate.
    let x = api::meta::<f32>(&[3, 0]).sync().expect("meta");
    let (cos, sin) = (floats(&[3, 16], 1), floats(&[3, 16], 2));
    assert!(matches!(
        rotate_pairs(&x, &cos, &sin, 8),
        Err(KernelError::Shape(_))
    ));
    let k = floats(&[3, 16], 3);
    assert!(matches!(
        grouped_causal_attention(&x, &k, &k, 16),
        Err(KernelError::Shape(_))
    ));
}

#[test]
fn the_test_modes_end_when_the_guard_drops_also_on_a_panic() {
    let a = floats(&[3, 5], 1);
    let panicked = catch_unwind(|| {
        let _mode = nan_marked();
        panic!("planted");
    });
    assert!(panicked.is_err());
    let filled = filled_outputs();
    ok(add(&a, &a));
    assert_eq!(filled_outputs(), filled);
}
