//! `Manager::estimate` against real runs on a GPU: the plan is estimated, then
//! run, and every counter has to match.
//!
//! An estimate that says it is exact and does not match is a bug in the
//! estimator.
//!
//! Which of its two paths a copy takes, finished at submission or still
//! running, depends on cuda-async's spin budget, which is read once per
//! process. So one test here runs this whole file twice more in processes of
//! their own, with `CUDA_ASYNC_SPIN_BUDGET_US=0` (no copy is finished when its
//! submission returns) and with `=1000000` (every copy is).

use cutile::api;
use cutile::prelude::*;
use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;
use tiermem::{
    Config, CopyRates, Estimate, EventKind, Hint, HostAlloc, Manager, Policy, Stats, TensorId,
    TierError,
};

/// Elements and bytes of a small tensor.
const N: usize = 1024;
const S: usize = N * size_of::<f32>();

/// Big enough that a copy of it is still running when its submission returns,
/// unless the spin budget says to wait for it.
const BIG_N: usize = 8 * 1024 * 1024;
const BIG: usize = BIG_N * size_of::<f32>();

fn filled(value: f32, elements: usize) -> Tensor<f32> {
    api::full(value, &[elements]).sync().unwrap()
}

fn on_device(m: &mut Manager, value: f32, elements: usize) -> TensorId {
    m.register(filled(value, elements), Hint::Evictable)
        .unwrap()
}

fn from_host(m: &mut Manager, value: f32, elements: usize) -> TensorId {
    m.register_host(&vec![value; elements], &[elements], Hint::Evictable)
        .unwrap()
}

/// Runs a plan as `estimate` describes it.
fn run(
    m: &mut Manager,
    declared: &[TensorId],
    calls: &[&[TensorId]],
) -> Option<(usize, TierError)> {
    m.clear_expected();
    m.expect_accesses(declared).unwrap();
    calls
        .iter()
        .enumerate()
        .find_map(|(i, call)| m.ensure_resident(call).err().map(|e| (i, e)))
}

/// What a run added, in the form of [`Estimate::stats`]. `after` is taken
/// apart in full, so that a new field of `Stats` does not compile until it is
/// compared.
fn added(before: Stats, after: Stats, peak: usize) -> Stats {
    let Stats {
        resident_bytes,
        spilled_bytes,
        host_bytes,
        pinned_bytes,
        pin_time: _,
        peak_resident_bytes: _,
        evictions,
        clean_evictions,
        clean_copies_dropped,
        reloads,
        prefetches,
        prefetches_cancelled,
        reconstructions,
        write_backs,
        free_victims_chosen,
        prefetch_failures,
        write_behind_skipped,
        bytes_to_host,
        bytes_to_device,
    } = after;
    Stats {
        resident_bytes,
        spilled_bytes,
        host_bytes,
        pinned_bytes,
        pin_time: Duration::ZERO,
        peak_resident_bytes: peak,
        evictions: evictions - before.evictions,
        clean_evictions: clean_evictions - before.clean_evictions,
        clean_copies_dropped: clean_copies_dropped - before.clean_copies_dropped,
        reloads: reloads - before.reloads,
        prefetches: prefetches - before.prefetches,
        prefetches_cancelled: prefetches_cancelled - before.prefetches_cancelled,
        reconstructions: reconstructions - before.reconstructions,
        write_backs: write_backs - before.write_backs,
        free_victims_chosen: free_victims_chosen - before.free_victims_chosen,
        prefetch_failures: prefetch_failures - before.prefetch_failures,
        write_behind_skipped: write_behind_skipped - before.write_behind_skipped,
        bytes_to_host: bytes_to_host - before.bytes_to_host,
        bytes_to_device: bytes_to_device - before.bytes_to_device,
    }
}

/// The highest residency since the trace held `mark` events, from a level of
/// `start`.
fn peak_since(m: &Manager, mark: usize, start: usize) -> usize {
    assert_eq!(m.trace().dropped(), 0, "the peak is read off the trace");
    m.trace().events()[mark..]
        .iter()
        .filter(|event| event.kind == EventKind::Resident)
        .map(|event| event.bytes)
        .fold(start, usize::max)
}

/// Estimates a plan, checks that doing so changed nothing that can be seen,
/// runs the plan, and requires the two to agree if the estimate says it is
/// exact.
fn check(m: &mut Manager, declared: &[TensorId], calls: &[&[TensorId]], what: &str) -> Estimate {
    let before = m.stats();
    let expected = m.expected_accesses();
    let mark = m.trace().events().len();
    let estimate = m.estimate(declared, calls).unwrap();
    assert_eq!(m.stats(), before, "{what}: the estimate changed a counter");
    assert_eq!(m.expected_accesses(), expected, "{what}");
    assert_eq!(m.trace().events().len(), mark, "{what}");

    let failure = run(m, declared, calls);
    let after = m.stats();
    if estimate.exact {
        let peak = peak_since(m, mark, before.resident_bytes);
        assert_eq!(estimate.stats, added(before, after, peak), "{what}");
        assert_eq!(
            format!("{:?}", estimate.failure),
            format!("{failure:?}"),
            "{what}"
        );
        assert_eq!(
            after.peak_resident_bytes,
            before
                .peak_resident_bytes
                .max(estimate.stats.peak_resident_bytes),
            "{what}"
        );
    }
    estimate
}

/// [`check`] for a plan whose estimate has to be exact and to succeed.
fn check_exact(m: &mut Manager, declared: &[TensorId], calls: &[&[TensorId]]) -> Stats {
    let estimate = check(m, declared, calls, "exact plan");
    assert!(estimate.exact);
    assert!(estimate.failure.is_none(), "{:?}", estimate.failure);
    estimate.stats
}

/// Each tensor alone, twice over.
fn two_passes(ids: &[TensorId]) -> (Vec<TensorId>, Vec<&[TensorId]>) {
    let calls: Vec<&[TensorId]> = ids.chunks(1).chain(ids.chunks(1)).collect();
    (calls.concat(), calls)
}

#[test]
fn estimate_after_a_clean_copy_is_dropped_for_room_matches_the_run() {
    let mut m = Manager::new(Config {
        host_limit_bytes: 2 * S,
        ..Config::new(2 * S, Policy::EvictLru)
    });
    let b = on_device(&mut m, 1.0, N);
    let r = on_device(&mut m, 2.0, N);
    on_device(&mut m, 3.0, N); // evicts b
    m.ensure_resident(&[b]).unwrap(); // evicts r; b keeps a clean copy

    let s = check_exact(&mut m, &[], &[&[r]]);
    assert_eq!((s.clean_copies_dropped, s.evictions, s.reloads), (1, 1, 1));
    assert_eq!(s.bytes_to_host, S as u64);
}

#[test]
fn estimate_with_an_arena_compaction_matches_the_run() {
    let mut m = Manager::new(Config {
        host_limit_bytes: 3 * S,
        host_alloc: HostAlloc::Eager,
        ..Config::new(2 * S, Policy::EvictLru)
    });
    let x = on_device(&mut m, 1.0, N);
    let y = on_device(&mut m, 2.0, N);
    on_device(&mut m, 3.0, 2 * N); // evicts x, then y
    m.unregister::<f32>(x).unwrap(); // leaves the free room in two pieces

    let s = check_exact(&mut m, &[], &[&[y]]);
    assert_eq!((s.evictions, s.reloads), (1, 1));
    assert_eq!(s.bytes_to_host, 2 * S as u64);
    assert_eq!(s.bytes_to_device, S as u64);
    m.ensure_resident(&[y]).unwrap();
    let values = m.unregister::<f32>(y).unwrap().unwrap();
    let values = values.to_host_vec().sync().unwrap();
    assert!(values.iter().all(|&v| v == 2.0), "moved in the real arena");
}

#[test]
fn lru_and_lookahead_cycles_are_estimated_exactly() {
    for policy in [Policy::EvictLru, Policy::EvictLookahead] {
        let mut m = Manager::new(Config::new(3 * S, policy));
        let ids: Vec<_> = (0..6u8)
            .map(|i| {
                if i < 3 {
                    on_device(&mut m, f32::from(i), N)
                } else {
                    from_host(&mut m, f32::from(i), N)
                }
            })
            .collect();
        let (declared, calls) = two_passes(&ids);
        let s = check_exact(&mut m, &declared, &calls);
        assert!(s.evictions > 0 && s.reloads > 0, "{policy:?}");

        let pairs: Vec<&[TensorId]> = ids.chunks(2).collect();
        check_exact(&mut m, &ids, &pairs);
    }
}

#[test]
fn a_plan_that_would_fail_is_an_estimate_that_says_where() {
    let mut m = Manager::new(Config::new(2 * S, Policy::Strict));
    let ids: Vec<_> = (0..3u8)
        .map(|i| from_host(&mut m, f32::from(i), N))
        .collect();
    let calls: Vec<&[TensorId]> = ids.chunks(1).collect();
    let estimate = check(&mut m, &[], &calls, "strict");
    assert!(estimate.exact);
    assert!(
        matches!(
            estimate.failure,
            Some((
                2,
                TierError::BudgetExceeded {
                    could_evict: true,
                    ..
                }
            ))
        ),
        "{:?}",
        estimate.failure
    );

    let mut m = Manager::new(Config::new(2 * S, Policy::EvictLru));
    let large = from_host(&mut m, 1.0, 3 * N);
    let estimate = check(&mut m, &[], &[&[large]], "larger than the budget");
    assert!(estimate.exact);
    assert!(
        matches!(
            estimate.failure,
            Some((
                0,
                TierError::BudgetExceeded {
                    could_evict: false,
                    ..
                }
            ))
        ),
        "{:?}",
        estimate.failure
    );
}

#[test]
fn a_plan_that_would_run_out_of_host_memory_says_so() {
    let mut m = Manager::new(Config {
        host_limit_bytes: S,
        ..Config::new(2 * S, Policy::EvictLru)
    });
    let a = on_device(&mut m, 1.0, N);
    on_device(&mut m, 2.0, N);
    on_device(&mut m, 3.0, N); // evicts a into all the host memory there is
    let estimate = check(&mut m, &[], &[&[a]], "host limit");
    assert!(estimate.exact);
    assert!(
        matches!(
            estimate.failure,
            Some((0, TierError::HostBudgetExceeded { .. }))
        ),
        "{:?}",
        estimate.failure
    );
}

#[test]
fn rebuilds_are_counted_without_calling_the_closure() {
    let mut m = Manager::new(Config::new(2 * S, Policy::EvictLru));
    let built = Rc::new(Cell::new(0));
    let ids: Vec<_> = (0..4u8)
        .map(|i| {
            let built = built.clone();
            m.register_reconstructible(filled(f32::from(i), N), Hint::Evictable, move || {
                built.set(built.get() + 1);
                Ok(api::full(f32::from(i), &[N]).sync()?)
            })
            .unwrap()
        })
        .collect();
    let (declared, calls) = two_passes(&ids);
    m.estimate(&declared, &calls).unwrap();
    assert_eq!(built.get(), 0);
    let s = check_exact(&mut m, &declared, &calls);
    assert!(s.reconstructions > 0);
    assert_eq!(built.get(), s.reconstructions);
}

#[test]
fn modified_tensors_with_slack_and_no_copy_in_flight_are_exact() {
    let mut m = Manager::new(Config {
        free_victim_slack: 2,
        ..Config::new(3 * S, Policy::EvictLookahead)
    });
    let ids: Vec<_> = (0..6u8)
        .map(|i| on_device(&mut m, f32::from(i), N))
        .collect();
    let (declared, calls) = two_passes(&ids);
    let s = check_exact(&mut m, &declared, &calls);
    assert!(s.bytes_to_host > 0);
}

#[test]
fn a_reload_in_flight_beforehand_is_counted_as_the_run_counts_it() {
    let setup = || {
        let mut m = Manager::new(Config::new(2 * BIG, Policy::EvictLru));
        let ids = [1.0, 2.0, 3.0].map(|v| from_host(&mut m, v, BIG_N));
        assert_eq!(m.prefetch(&ids[..1]).unwrap(), 1);
        // Under a large spin budget the copy has finished already.
        let in_flight = u64::from(m.stats().reloads == 0);
        (m, ids, in_flight)
    };

    let (mut m, [a, ..], in_flight) = setup();
    let s = check_exact(&mut m, &[], &[&[a]]);
    assert_eq!(s.reloads, in_flight);

    let (mut m, [_, b, c], in_flight) = setup();
    let s = check_exact(&mut m, &[], &[&[b, c]]);
    assert_eq!(s.prefetches_cancelled, in_flight);
}

#[test]
fn a_write_back_in_flight_beforehand_is_exact_when_nothing_looks_at_it() {
    let mut m = Manager::new(Config::new(2 * BIG, Policy::EvictLru));
    let a = on_device(&mut m, 1.0, BIG_N);
    on_device(&mut m, 2.0, BIG_N);
    let c = from_host(&mut m, 3.0, BIG_N);
    assert_eq!(m.write_back(&[a]).unwrap(), 1);
    let s = check_exact(&mut m, &[], &[&[c]]);
    assert_eq!((s.clean_evictions, s.bytes_to_host), (1, 0));
}

#[test]
fn a_choice_that_depends_on_a_write_back_is_not_called_exact() {
    let mut m = Manager::new(Config {
        free_victim_slack: 2,
        ..Config::new(3 * BIG, Policy::EvictLookahead)
    });
    let d = from_host(&mut m, 0.0, BIG_N);
    let [a, b, c] = [1.0, 2.0, 3.0].map(|v| on_device(&mut m, v, BIG_N));
    assert_eq!(m.write_back(&[b]).unwrap(), 1);
    // c is needed last and would need a copy; b, needed just before it, is
    // free to evict once its write-back has finished.
    let estimate = check(&mut m, &[d, a, b, c], &[&[d]], "slack");
    // With a large spin budget the write-back finished when it was submitted,
    // and nothing is left to depend on.
    let long_spin = std::env::var("CUDA_ASYNC_SPIN_BUDGET_US").is_ok_and(|v| v != "0");
    if !long_spin {
        assert!(!estimate.exact);
        assert_eq!(estimate.stats.free_victims_chosen, 1);
    }
}

#[test]
fn prefetching_clean_tensors_in_a_declared_order_is_exact() {
    // (prefetch depth and tensors per call, budget in tensors)
    for (width, budget) in [(1, 3), (2, 4)] {
        let mut m = Manager::new(Config {
            prefetch_depth: width,
            ..Config::new(budget * S, Policy::EvictLookahead)
        });
        let ids: Vec<_> = (0..8u8)
            .map(|i| from_host(&mut m, f32::from(i), N))
            .collect();
        let calls: Vec<&[TensorId]> = ids.chunks(width).chain(ids.chunks(width)).collect();
        let declared = calls.concat();
        let s = check_exact(&mut m, &declared, &calls);
        assert!(s.prefetches > 0, "depth {width}");
    }
}

#[test]
fn prefetching_modified_tensors_is_not_called_exact() {
    let mut m = Manager::new(Config {
        prefetch_depth: 1,
        ..Config::new(3 * S, Policy::EvictLookahead)
    });
    let ids: Vec<_> = (0..6u8)
        .map(|i| on_device(&mut m, f32::from(i), N))
        .collect();
    let (declared, calls) = two_passes(&ids);
    let estimate = check(&mut m, &declared, &calls, "dirty prefetch");
    assert!(!estimate.exact);
}

#[test]
fn a_prefetch_the_plan_does_not_wait_for_is_not_called_exact() {
    let setup = || {
        let mut m = Manager::new(Config {
            prefetch_depth: 1,
            ..Config::new(2 * S, Policy::EvictLookahead)
        });
        let a = from_host(&mut m, 1.0, N);
        let b = from_host(&mut m, 2.0, N);
        let c = from_host(&mut m, 3.0, 2 * N);
        (m, a, b, c)
    };

    // Still loading when the plan ends.
    let (mut m, a, b, _) = setup();
    assert!(!check(&mut m, &[a, b], &[&[a]], "left loading").exact);

    let (mut m, a, b, _) = setup();
    check_exact(&mut m, &[a, b], &[&[a], &[b]]);

    // Evicted to make room for c: cancelled, or clean if it had finished.
    let (mut m, a, b, c) = setup();
    let estimate = check(&mut m, &[a, b], &[&[a], &[c]], "evicted");
    assert!(!estimate.exact);
    assert_eq!(estimate.stats.prefetches_cancelled, 1);
}

/// Set in the processes that run this file again.
const CHILD: &str = "TIERMEM_ESTIMATE_CHILD";

#[test]
fn every_test_here_passes_whichever_way_copies_go() {
    if std::env::var_os(CHILD).is_some() {
        return;
    }
    for budget in ["0", "1000000"] {
        let run = std::process::Command::new(std::env::current_exe().unwrap())
            .env(CHILD, "1")
            .env("CUDA_ASYNC_SPIN_BUDGET_US", budget)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "with a spin budget of {budget} us:\n{}\n{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
    }
}

/// A manager with every kind of tensor, and ids in the order registered.
fn mixed(built: &Rc<Cell<u64>>) -> (Manager, Vec<TensorId>) {
    let mut m = Manager::new(Config {
        host_limit_bytes: 8 * S,
        ..Config::new(3 * S, Policy::EvictLru)
    });
    let mut ids = vec![
        on_device(&mut m, 0.0, N),
        from_host(&mut m, 1.0, N),
        on_device(&mut m, 2.0, N),
        from_host(&mut m, 3.0, N),
    ];
    let built = built.clone();
    ids.push(
        m.register_reconstructible(filled(4.0, N), Hint::Evictable, move || {
            built.set(built.get() + 1);
            Ok(api::full(4.0f32, &[N]).sync()?)
        })
        .unwrap(),
    );
    ids.push(on_device(&mut m, 5.0, N));
    // Some clean, some not, some spilled.
    m.ensure_resident(&ids[..2]).unwrap();
    (m, ids)
}

fn contents(mut m: Manager, ids: &[TensorId]) -> Vec<Vec<f32>> {
    ids.iter()
        .map(|&id| {
            m.ensure_resident(&[id]).unwrap();
            let tensor = m.unregister::<f32>(id).unwrap().unwrap();
            tensor.to_host_vec().sync().unwrap()
        })
        .collect()
}

#[test]
fn an_estimate_changes_nothing() {
    let (built, control_built) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
    let (mut m, ids) = mixed(&built);
    let (mut control, control_ids) = mixed(&control_built);
    let pressure = Rc::new(Cell::new(0));
    let fired = pressure.clone();
    m.on_pressure(move |_| fired.set(fired.get() + 1));
    m.expect_accesses(&ids[..3]).unwrap();
    control.expect_accesses(&control_ids[..3]).unwrap();

    let state = |m: &Manager| {
        let resident: Vec<bool> = ids.iter().map(|&id| m.is_resident(id)).collect();
        let s = m.stats();
        (resident, s, s.pin_time, m.expected_accesses())
    };
    let before = state(&m);
    let events = m.trace().events().len();
    let calls: Vec<&[TensorId]> = ids.chunks(1).collect();
    for _ in 0..3 {
        m.estimate(&ids, &calls).unwrap();
    }
    assert_eq!(state(&m), before);
    assert_eq!(m.trace().events().len(), events);
    assert_eq!((built.get(), pressure.get()), (0, 0));

    // The estimated manager still behaves as one that was never asked.
    assert!(run(&mut m, &ids, &calls).is_none());
    assert!(run(&mut control, &control_ids, &calls).is_none());
    let (mut ours, mut theirs) = (m.stats(), control.stats());
    (ours.pin_time, theirs.pin_time) = (Duration::ZERO, Duration::ZERO);
    assert_eq!(ours, theirs);
    let values = contents(m, &ids);
    assert_eq!(values, contents(control, &control_ids));
    for (i, values) in (0u8..).zip(&values) {
        assert!(values.iter().all(|&v| v == f32::from(i)), "tensor {i}");
    }
}

#[test]
fn copy_rates_are_measured_from_copies_that_were_waited_for() {
    let mut m = Manager::new(Config::new(S, Policy::EvictLru));
    assert_eq!(m.copy_rates(), CopyRates::default());
    let a = from_host(&mut m, 1.0, N);
    m.ensure_resident(&[a]).unwrap();
    let rates = m.copy_rates();
    assert!(rates.to_device.is_some_and(|rate| rate > 0.0));
    assert_eq!(rates.to_host, None);

    on_device(&mut m, 2.0, N); // a is clean, so nothing is copied out
    assert_eq!(m.copy_rates().to_host, None);
    m.ensure_resident(&[a]).unwrap(); // the new tensor is not
    let rates = m.copy_rates();
    assert!(rates.to_host.is_some_and(|rate| rate > 0.0));

    let b = from_host(&mut m, 3.0, N);
    let estimate = m.estimate(&[], &[&[b]]).unwrap();
    assert!(estimate.copy_engine_busy_time(rates).is_some());
}

/// Xorshift: enough to vary the cases, the same ones every time.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    fn some_of(&mut self, ids: &[TensorId], most: usize) -> Vec<TensorId> {
        (0..1 + self.below(most))
            .map(|_| ids[self.below(ids.len())])
            .collect()
    }
}

/// Only running out of room is a part of using a manager.
fn lack_of_room_only<T>(result: Result<T, TierError>, seed: u64) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(e) if e.is_recoverable() => None,
        Err(e) => panic!("seed {seed}: {e}"),
    }
}

/// Seeds whose tensors are all registered from host memory and never written,
/// as a model's weights are.
fn read_only(seed: u64) -> bool {
    seed.is_multiple_of(3)
}

/// A random manager and its tensors, each with the value it holds.
fn random_manager(rng: &mut Rng, seed: u64) -> (Manager, Vec<(TensorId, f32)>) {
    let policy = [Policy::Strict, Policy::EvictLru, Policy::EvictLookahead][rng.below(3)];
    // Mostly tiny tensors; some large enough for copies to stay in flight.
    let unit = if seed.is_multiple_of(10) { 256 * N } else { N };
    let bytes = unit * size_of::<f32>();
    let limit = match rng.below(3) {
        0 => usize::MAX,
        _ => (2 + rng.below(12)) * bytes,
    };
    let eager = limit != usize::MAX && rng.below(2) == 0;
    let mut m = Manager::new(Config {
        host_limit_bytes: limit,
        host_alloc: if eager {
            HostAlloc::Eager
        } else {
            HostAlloc::Lazy
        },
        prefetch_depth: rng.below(4),
        free_victim_slack: rng.below(4),
        copy_streams: 1 + rng.below(2),
        ..Config::new((3 + rng.below(6)) * bytes, policy)
    });
    let mut tensors = Vec::new();
    for i in 0..3u8 + rng.below(8) as u8 {
        let elements = (1 + rng.below(3)) * unit;
        let value = f32::from(i);
        let hint = match rng.below(10) {
            0 => Hint::Pinned,
            1 | 2 => Hint::Hot,
            _ => Hint::Evictable,
        };
        let from = if read_only(seed) { 1 } else { rng.below(3) };
        let registered = match from {
            0 => m.register(filled(value, elements), hint),
            1 => m.register_host(&vec![value; elements], &[elements], hint),
            _ => m.register_reconstructible(filled(value, elements), hint, move || {
                Ok(api::full(value, &[elements]).sync()?)
            }),
        };
        if let Some(id) = lack_of_room_only(registered, seed) {
            tensors.push((id, value));
        }
    }
    (m, tensors)
}

/// Leaves declarations, loads, copies to the host, modified tensors and gaps
/// in the pool behind, as use does. Returns whether `write_back` was called.
fn use_a_while(rng: &mut Rng, seed: u64, m: &mut Manager, ids: &[TensorId]) -> bool {
    let mut wrote_back = false;
    for _ in 0..rng.below(8) {
        match rng.below(6) {
            0 => m.expect_accesses(&rng.some_of(ids, 6)).unwrap(),
            1 => {
                wrote_back = true;
                lack_of_room_only(m.write_back(&rng.some_of(ids, 3)), seed);
            }
            2 => {
                lack_of_room_only(m.prefetch(&rng.some_of(ids, 2)), seed);
            }
            3 => {
                let id = ids[rng.below(ids.len())];
                if !read_only(seed) && m.is_resident(id) {
                    m.tensor_mut::<f32>(id).unwrap();
                }
            }
            4 => {
                m.release_host_memory();
            }
            _ => {
                lack_of_room_only(m.ensure_resident(&rng.some_of(ids, 3)), seed);
            }
        }
    }
    wrote_back
}

#[test]
fn random_plans_match_the_run_whenever_they_are_called_exact() {
    // What the runs did, so that a test that does nothing cannot pass.
    let (mut evictions, mut spilling_plans, mut prefetches) = (0, 0, 0);
    let (mut exact_prefetching, mut inexact) = (0, 0);
    for seed in 0..400 {
        let mut rng = Rng::new(seed);
        let (mut m, tensors) = random_manager(&mut rng, seed);
        if tensors.is_empty() {
            continue;
        }
        let ids: Vec<TensorId> = tensors.iter().map(|&(id, _)| id).collect();
        let wrote_back = use_a_while(&mut rng, seed, &mut m, &ids);
        let depth = m.config().prefetch_depth;

        // Twice, the second time from where the first run left the manager.
        for round in 0..2 {
            let calls: Vec<Vec<TensorId>> = (0..1 + rng.below(8))
                .map(|_| rng.some_of(&ids, 3))
                .collect();
            let declared = match rng.below(4) {
                0 => Vec::new(),
                1 => rng.some_of(&ids, 10),
                _ => calls.concat(),
            };
            let plan: Vec<&[TensorId]> = calls.iter().map(Vec::as_slice).collect();
            let what = format!("seed {seed}, round {round}");
            let before = m.stats();
            // Where this says `exact`, `check` has compared every counter.
            let estimate = check(&mut m, &declared, &plan, &what);
            let after = m.stats();
            evictions += after.evictions - before.evictions;
            spilling_plans += u32::from(after.bytes_to_host > before.bytes_to_host);
            prefetches += after.prefetches - before.prefetches;
            if depth == 0 && !wrote_back {
                assert!(estimate.exact, "{what}: nothing can depend on a copy");
            }
            let prefetched = after.prefetches > before.prefetches;
            exact_prefetching += u32::from(depth > 0 && estimate.exact && prefetched);
            inexact += u32::from(!estimate.exact);
        }

        // An estimate that had touched real host memory would show here.
        for (id, value) in tensors {
            if lack_of_room_only(m.ensure_resident(&[id]), seed).is_some() {
                let tensor = lack_of_room_only(m.unregister::<f32>(id), seed)
                    .flatten()
                    .expect("resident");
                let values = tensor.to_host_vec().sync().unwrap();
                assert!(values.iter().all(|&v| v == value), "seed {seed}");
            }
        }
    }
    assert!(
        evictions >= 400 && spilling_plans >= 50 && prefetches >= 100,
        "the plans do too little: {evictions} evictions, {spilling_plans} plans that spill, \
         {prefetches} prefetches"
    );
    assert!(
        exact_prefetching >= 20 && inexact > 0,
        "the cases are too narrow: {exact_prefetching} exact with prefetches, {inexact} not exact"
    );
}
