//! The kernels of `tilekernels` running on tensors the manager holds. Needs a
//! GPU.

use cutile::api;
use cutile::half::bf16;
use cutile::prelude::*;
use std::time::Duration;
use tiermem::{Config, Hint, Manager, Policy, Stats, TensorId, TierError};
use tilekernels::{KernelError, one_wait, reference};

/// Deterministic values in [-1, 1): xorshift64, as in the `tilekernels` tests.
fn rnd(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
        })
        .collect()
}

fn rnd_bf16(n: usize, seed: u64) -> Vec<bf16> {
    rnd(n, seed).into_iter().map(bf16::from_f32).collect()
}

/// An unmanaged device tensor of `shape` holding `values`.
fn upload<T: DType>(values: Vec<T>, shape: &[usize]) -> Tensor<T> {
    api::copy_host_vec_to_device(&Arc::new(values))
        .sync()
        .unwrap()
        .reshape(shape)
        .unwrap()
}

fn read_back<T: DType>(t: &Tensor<T>) -> Vec<T> {
    t.dup().to_host_vec().sync().unwrap()
}

#[test]
fn linear_runs_on_weights_registered_from_host() {
    const M: usize = 5;
    const K: usize = 256;
    const N: usize = 64;
    // Room for one weight and one bias, so each layer has to be copied in.
    let budget = N * K * size_of::<bf16>() + N * size_of::<f32>();
    let mut mgr = Manager::new(Config::new(budget, Policy::EvictLookahead));
    let layers: Vec<_> = (0..3)
        .map(|layer| {
            let weight = rnd_bf16(N * K, 10 + layer);
            let bias = rnd(N, 20 + layer);
            let ids = [
                mgr.register_host(&weight, &[N, K], Hint::Evictable)
                    .unwrap(),
                mgr.register_host(&bias, &[N], Hint::Evictable).unwrap(),
            ];
            (ids, weight, bias)
        })
        .collect();
    for (ids, ..) in &layers {
        mgr.expect_accesses(ids).unwrap();
    }
    let input = rnd_bf16(M * K, 1);
    let x = upload(input.clone(), &[M, K]);
    let input: Vec<f64> = input.iter().map(|v| v.to_f64()).collect();

    for (layer, (ids, weight, bias)) in layers.iter().enumerate() {
        mgr.ensure_resident(ids).unwrap();
        let [w, b] = *ids;
        let y = tilekernels::linear(
            &x,
            mgr.tensor::<bf16>(w).unwrap(),
            Some(mgr.tensor::<f32>(b).unwrap()),
        )
        .unwrap();
        assert_eq!(y.shape(), [M as i32, N as i32]);

        let weight: Vec<f64> = weight.iter().map(|v| v.to_f64()).collect();
        let bias: Vec<f64> = bias.iter().map(|&v| f64::from(v)).collect();
        let (want, scale) = reference::linear(&input, &weight, Some(&bias), M, K, N);
        let got = read_back(&y);
        assert_eq!(got.len(), want.len());
        let mut worst = 0.0f64;
        for (i, ((&got, &want), &scale)) in got.iter().zip(&want).zip(&scale).enumerate() {
            // The F32 tolerance of the `tilekernels` tests. A NaN fails it.
            let limit = 16.0 * 2f64.powi(-24) * scale + 1e-30;
            let error = (f64::from(got) - want).abs();
            assert!(
                error <= limit,
                "layer {layer}, element {i}: error {error:e} above {limit:e}"
            );
            worst = worst.max(error / limit);
        }
        println!("layer {layer}: worst error / limit {worst:.3}");
    }
    let s = mgr.stats();
    assert!(
        s.peak_resident_bytes <= budget,
        "{} > {budget}",
        s.peak_resident_bytes
    );
    assert_eq!(s.reloads, 6, "each weight and bias is copied in once");
}

#[test]
fn gather_runs_on_a_managed_table() {
    const V: usize = 50;
    const D: usize = 100;
    const IDS: usize = 13;
    // Values that need all 64 bits, and F32 values that differ per element.
    let wide: Vec<i64> = (0..V * D)
        .map(|i| (1 << 40) + i as i64 * 1_000_003)
        .collect();
    let narrow: Vec<f32> = (0..V * D).map(|i| i as f32 * 0.37).collect();
    // The larger table fits alone; the two do not fit together.
    let budget = size_of_val(&wide[..]);
    let mut mgr = Manager::new(Config::new(budget, Policy::EvictLru));
    let a = mgr.register_host(&wide, &[V, D], Hint::Evictable).unwrap();
    let b = mgr
        .register_host(&narrow, &[V, D], Hint::Evictable)
        .unwrap();
    let id_values: Vec<i32> = (0..IDS).map(|i| ((i * 17 + 3) % V) as i32).collect();
    let ids = upload(id_values.clone(), &[IDS]);

    let gather_from_each = |mgr: &mut Manager, round: usize| {
        mgr.ensure_resident(&[a]).unwrap();
        let out = tilekernels::gather(mgr.tensor::<i64>(a).unwrap(), &ids).unwrap();
        assert_eq!(out.shape(), [IDS as i32, D as i32]);
        let want = reference::gather(&wide, &id_values, D, 0);
        assert_eq!(read_back(&out), want, "i64, round {round}");

        mgr.ensure_resident(&[b]).unwrap();
        let out = tilekernels::gather(mgr.tensor::<f32>(b).unwrap(), &ids).unwrap();
        assert_eq!(out.shape(), [IDS as i32, D as i32]);
        let want = reference::gather(&narrow, &id_values, D, 0.0);
        assert_eq!(read_back(&out), want, "f32, round {round}");
    };
    gather_from_each(&mut mgr, 1);
    let first = mgr.stats();
    gather_from_each(&mut mgr, 2);
    let second = mgr.stats();

    assert_eq!(
        second.evictions - first.evictions,
        2,
        "each table makes room for the other"
    );
    assert_eq!(second.clean_evictions - first.clean_evictions, 2);
    assert_eq!(second.bytes_to_host, 0);
    assert_eq!(second.reloads - first.reloads, 2);
    assert!(second.peak_resident_bytes <= budget);
}

/// A kernel's output written into a managed tensor through `tensor_mut`
/// survives eviction, also when the tensor had a clean host copy before the
/// write.
#[test]
fn a_kernel_write_through_tensor_mut_survives_eviction() {
    const V: usize = 50;
    const D: usize = 100;
    const IDS: usize = 13;
    let table: Vec<f32> = (0..V * D).map(|i| i as f32 * 0.37 + 1.0).collect();
    let id_values: Vec<i32> = (0..IDS).map(|i| ((i * 17 + 3) % V) as i32).collect();
    let zeros = vec![0.0f32; IDS * D];
    // Room for one output, so the two evict each other.
    let mut mgr = Manager::new(Config::new(size_of_val(&zeros[..]), Policy::EvictLru));
    let y = mgr
        .register_host(&zeros, &[IDS, D], Hint::Evictable)
        .unwrap();
    let other = mgr
        .register_host(&zeros, &[IDS, D], Hint::Evictable)
        .unwrap();
    mgr.ensure_resident(&[y]).unwrap(); // `y` has a clean host copy now
    let table_on_device = upload(table.clone(), &[V, D]);
    let ids = upload(id_values.clone(), &[IDS]);

    tilekernels::gather_into(mgr.tensor_mut::<f32>(y).unwrap(), &table_on_device, &ids).unwrap();
    let want = reference::gather(&table, &id_values, D, 0.0);
    assert_eq!(read_back(mgr.tensor::<f32>(y).unwrap()), want);

    mgr.ensure_resident(&[other]).unwrap();
    assert!(!mgr.is_resident(y));
    mgr.ensure_resident(&[y]).unwrap();
    assert_eq!(read_back(mgr.tensor::<f32>(y).unwrap()), want);
    let s = mgr.stats();
    assert_eq!(
        s.bytes_to_host,
        size_of_val(&zeros[..]) as u64,
        "the output"
    );
}

const SIDE: usize = 1024;
const BYTES: usize = SIDE * SIDE * size_of::<f32>();

/// What cutile says when a copy would read what another stream may be writing.
fn assert_refused<T: std::fmt::Debug>(result: Result<T, TierError>) {
    let error = result.expect_err("a copy of a tensor being written must be refused");
    assert!(matches!(error, TierError::Device(_)), "{error}");
    assert!(
        error.to_string().contains("conflicting in-flight access"),
        "{error}"
    );
}

fn filled(value: f32, side: usize) -> Tensor<f32> {
    upload(vec![value; side * side], &[side, side])
}

// Without the read access both copies succeed, and the tensor comes back from
// the host holding what was in its memory before the kernel wrote it.
#[test]
fn a_tensor_a_queue_may_still_be_writing_is_refused_not_copied() {
    // Kernels ahead of the sum on the queue, so that it has not run when a
    // copy of its output is asked for.
    let x = upload(vec![0.5f32; 2048 * 2048], &[2048, 2048]);
    let w = upload(rnd_bf16(2048 * 2048, 1), &[2048, 2048]);
    let (a, b) = (filled(1.25, SIDE), filled(2.0, SIDE));
    tilekernels::linear_bf16w(&x, &w, None).unwrap();
    tilekernels::add(&a, &b).unwrap();

    // Room for two copies in host memory, so that a block a refused copy kept
    // would fail the eviction after the wait.
    let mut m = Manager::new(Config {
        host_limit_bytes: 2 * BYTES,
        ..Config::new(BYTES, Policy::EvictLru)
    });
    let other = m
        .register_host(&vec![0.0f32; SIDE * SIDE], &[SIDE, SIDE], Hint::Evictable)
        .unwrap();
    let unpinned = |s: Stats| Stats {
        pin_time: Duration::ZERO,
        ..s
    };
    let id = one_wait(|q| {
        for _ in 0..12 {
            q.linear_bf16w(&x, &w, None)?;
        }
        let y = q.add(&a, &b)?;
        let id = m.register(y, Hint::Evictable).unwrap();
        let before = m.stats();

        assert_refused(m.write_back(&[id]));
        // The same copy, made to evict.
        assert_refused(m.ensure_resident(&[other]));

        assert!(m.is_resident(id) && !m.is_resident(other));
        // Gives back the chunk the refused copies' blocks used.
        m.release_host_memory();
        assert_eq!(unpinned(m.stats()), unpinned(before));
        Ok::<_, KernelError>(id)
    })
    .unwrap();

    m.ensure_resident(&[other]).unwrap();
    assert!(!m.is_resident(id));
    let stats = m.stats();
    assert_eq!((stats.evictions, stats.bytes_to_host), (1, BYTES as u64));
    m.ensure_resident(&[id]).unwrap();
    let got = read_back(m.tensor::<f32>(id).unwrap());
    assert!(got.iter().all(|&v| v == 3.25), "{:?}", &got[..4]);
    // Nothing still holds it.
    m.tensor_mut::<f32>(id).unwrap();
}

#[test]
fn a_write_behind_of_a_tensor_being_written_is_counted_not_returned() {
    let (a, b) = (filled(1.25, SIDE), filled(2.0, SIDE));
    let mut m = Manager::new(Config {
        prefetch_depth: 1,
        ..Config::new(2 * BYTES, Policy::EvictLookahead)
    });
    let zeros = vec![0.0f32; SIDE * SIDE];
    let [first, next] = [(); 2].map(|()| {
        m.register_host(&zeros, &[SIDE, SIDE], Hint::Evictable)
            .unwrap()
    });
    one_wait(|q| {
        let y = q.add(&a, &b)?;
        let id = m.register(y, Hint::Evictable).unwrap();
        m.expect_accesses(&[first, next]).unwrap();
        // No room to prefetch `next` without copying `id`, which is tried.
        m.ensure_resident(&[first]).unwrap();
        let stats = m.stats();
        assert_eq!((stats.prefetch_failures, stats.bytes_to_host), (1, 0));
        assert!(m.is_resident(id));
        Ok::<_, KernelError>(())
    })
    .unwrap();
}

// A copy to the host holds its read access until the manager has waited for it,
// however long ago the copy itself finished.
#[test]
fn a_write_back_in_flight_gets_in_the_way_of_no_kernel_and_no_call() {
    // Large enough that no copy has finished when its submission returns.
    const SIDE: usize = 4096;
    const BYTES: usize = SIDE * SIDE * size_of::<f32>();
    let zeros = filled(0.0, SIDE);
    let mut m = Manager::new(Config::new(4 * BYTES, Policy::EvictLru));
    let ids: [TensorId; 4] = std::array::from_fn(|i| {
        m.register(filled(i as f32 + 1.0, SIDE), Hint::Evictable)
            .unwrap()
    });
    let [read, written, taken, left] = ids;
    assert_eq!(m.write_back(&ids).unwrap(), 4);

    let held = m.tensor::<f32>(read).unwrap();
    let twice = tilekernels::add(held, held).unwrap();
    assert!(read_back(&twice).iter().all(|&v| v == 2.0));

    // A kernel may write it once the manager has handed it out to be written.
    tilekernels::softmax_into(m.tensor_mut::<f32>(written).unwrap(), &zeros).unwrap();

    // Evicts `read`, the least recently used, whose copy is still held.
    m.register(filled(5.0, SIDE), Hint::Evictable).unwrap();
    let stats = m.stats();
    assert_eq!((stats.evictions, stats.clean_evictions), (1, 1));
    m.ensure_resident(&[read]).unwrap();
    assert!(
        read_back(m.tensor::<f32>(read).unwrap())
            .iter()
            .all(|&v| v == 1.0)
    );

    let mut owned = m.unregister::<f32>(taken).unwrap().expect("resident");
    tilekernels::softmax_into(&mut owned, &zeros).unwrap();

    // `left` may still have its copy in flight; dropping the manager waits.
    assert!(m.is_resident(left));
    drop(m);
}
