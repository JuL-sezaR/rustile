//! What an access plan would cost, worked out by the manager's own code on a
//! copy of its bookkeeping (a *shadow*), so that the policy is not written a
//! second time.
//!
//! A shadow is a [`Manager`] with `dry` set. It shares nothing that can change
//! with the manager it was made from: its host pool accounts for the same
//! chunks and blocks with no memory behind them, each block with one owner,
//! and its device tensors are placeholders. Where the manager would touch the
//! device or host memory (`start_save`, `poll_save`, `finish_save`,
//! `start_prefetch`, `finish_load`, `reload` and `alloc_host`) the shadow does
//! the accounting alone. **A new copy, or a new way to learn that one has
//! finished, needs the same treatment**, and if what happens next depends on
//! how far a copy has got, it must set [`DryRun::timing_dependent`].
//!
//! The dry run assumes that a copy to the host has finished whenever it is
//! looked at, and that a copy to the device that the run started is still in
//! flight until it is waited for. The estimate is not exact once either
//! assumption matters:
//!
//! 1. a copy to the host is looked at to see whether it has finished;
//! 2. room is made in the host pool while a copy to the host, or a load that
//!    the run started, is outstanding;
//! 3. such a load is considered for eviction or for write-behind;
//! 4. it is evicted;
//! 5. the plan ends, or fails, without it having been waited for.

use crate::host::{HostBlock, HostPool};
use crate::trace::Trace;
use crate::{
    Config, Entry, ErasedBacking, Load, Location, Manager, Save, Stats, TensorId, TierError,
    shadow_tensor,
};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What running an access plan now would do, from [`Manager::estimate`].
#[derive(Debug)]
pub struct Estimate {
    /// [`Stats`] as they would be after the plan if every event counter had
    /// been zero when it began. So the counters are what the plan adds;
    /// `resident_bytes`, `spilled_bytes`, `host_bytes` and `pinned_bytes` are
    /// what it leaves; `peak_resident_bytes` is the highest residency during
    /// the plan, not over the manager's life; and `pin_time` is zero.
    pub stats: Stats,
    /// True when nothing the manager decided depended on how far a copy had
    /// got. Running the plan next, with no other `&mut` call before it or
    /// between its calls, then gives these numbers.
    ///
    /// False when something did. The numbers then assume that copies to the
    /// host have finished whenever they are looked at and that prefetches are
    /// still in flight until waited for. They are not bounds.
    ///
    /// Either way, nothing here predicts a device or driver failure (a real
    /// out-of-memory below the budget, or page-locking or a copy that fails),
    /// or a [`Backing::Reconstruct`](crate::Backing) closure that fails.
    pub exact: bool,
    /// The call that would fail, as an index into `calls`, and its error.
    /// Later calls are not run, and [`Estimate::stats`] counts what was done
    /// up to the failure, as the real counters would.
    pub failure: Option<(usize, TierError)>,
}

/// Copy rates in bytes per second; `None` where unknown.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CopyRates {
    pub to_device: Option<f64>,
    pub to_host: Option<f64>,
}

impl Estimate {
    /// How long the GPU's copy engine would be busy with the copies the plan
    /// starts, at `rates` (see [`Manager::copy_rates`]).
    ///
    /// **This is not a latency.** It is not how long the plan or a request
    /// takes, nor how much longer either takes because of the copies: kernels
    /// running meanwhile can hide all of it. Page-locking, rebuilding and
    /// waiting for copies that are already in flight are not included, and
    /// small copies take longer than their size over the rate.
    ///
    /// The two directions are added, as on a device with one asynchronous copy
    /// engine (see [`async_engine_count`](crate::async_engine_count)); with
    /// more, the sum can be too high.
    ///
    /// `None` if a direction with bytes to move has no usable rate.
    pub fn copy_engine_busy_time(&self, rates: CopyRates) -> Option<Duration> {
        let busy = |bytes: u64, rate: Option<f64>| {
            if bytes == 0 {
                return Some(Duration::ZERO);
            }
            let rate = rate.filter(|rate| rate.is_finite() && *rate > 0.0)?;
            Duration::try_from_secs_f64(bytes as f64 / rate).ok()
        };
        let to_device = busy(self.stats.bytes_to_device, rates.to_device)?;
        let to_host = busy(self.stats.bytes_to_host, rates.to_host)?;
        to_device.checked_add(to_host)
    }
}

/// What a shadow keeps about its own run.
#[derive(Debug, Default)]
pub(crate) struct DryRun {
    /// Something depended on how far a copy had got.
    pub(crate) timing_dependent: bool,
    /// How copies go in a run made by a test. An estimate takes the default.
    #[cfg(test)]
    pub(crate) copies: CopiesGo,
}

/// How the copies of a dry run go, for tests that need them to go otherwise
/// than an estimate assumes.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) enum CopiesGo {
    /// As an estimate assumes.
    #[default]
    Assumed,
    /// Each has finished when its submission returns.
    Finished,
    /// None has finished until it is waited for.
    Pending,
    /// Drawn each time from this state, which must not be zero.
    Random(u64),
}

// Each question is one the real code puts to cuda-async: whether a copy had
// finished at its first poll, or at a later one. A copy seen to have finished
// is no longer a copy in flight, so it is not asked about again.
impl DryRun {
    /// Whether a copy to the host has finished when its submission returns.
    pub(crate) fn save_done_at_submission(&mut self) -> bool {
        self.answer(false)
    }

    /// Whether a copy to the host that was left running has finished by now.
    pub(crate) fn save_has_finished(&mut self) -> bool {
        self.answer(true)
    }

    /// Whether a copy to the device has finished when its submission returns.
    pub(crate) fn load_done_at_submission(&mut self) -> bool {
        self.answer(false)
    }

    /// `assumed`, unless a test has said otherwise.
    fn answer(&mut self, assumed: bool) -> bool {
        #[cfg(test)]
        match &mut self.copies {
            CopiesGo::Assumed => {}
            CopiesGo::Finished => return true,
            CopiesGo::Pending => return false,
            CopiesGo::Random(state) => {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                return *state & 1 == 1;
            }
        }
        assumed
    }
}

/// How many copies each way are looked at for a rate. Telling whether a copy
/// is alone takes a pass over the entries, so it is not done for ever.
const SAMPLED: u32 = 256;

/// Bytes copied and the time waited for them, one direction.
#[derive(Debug, Clone, Copy, Default)]
struct Total {
    bytes: u64,
    time: Duration,
    looked_at: u32,
}

impl Total {
    fn add(&mut self, bytes: usize, time: Duration) {
        self.bytes += bytes as u64;
        self.time += time;
    }

    /// Whether one more copy is to be looked at, counting it if so.
    fn sample(&mut self) -> bool {
        let wanted = self.looked_at < SAMPLED;
        self.looked_at += u32::from(wanted);
        wanted
    }

    fn rate(self) -> Option<f64> {
        (self.bytes > 0 && !self.time.is_zero())
            .then_some(self.bytes as f64 / self.time.as_secs_f64())
    }
}

/// Of the first [`SAMPLED`] copies each way that a manager waited for from
/// submission to end, those with no other copy in flight that the wait could
/// have covered.
#[derive(Debug, Default)]
pub(crate) struct CopyTotals {
    to_device: Total,
    to_host: Total,
}

impl CopyTotals {
    pub(crate) fn sample_to_device(&mut self) -> bool {
        self.to_device.sample()
    }

    pub(crate) fn sample_to_host(&mut self) -> bool {
        self.to_host.sample()
    }

    pub(crate) fn add_to_device(&mut self, bytes: usize, time: Duration) {
        self.to_device.add(bytes, time);
    }

    pub(crate) fn add_to_host(&mut self, bytes: usize, time: Duration) {
        self.to_host.add(bytes, time);
    }
}

impl Entry {
    /// This entry in a shadow whose host pool is `pool`, which must be the
    /// [`HostPool::shadow`] of the pool this entry's blocks are in. Each block
    /// here gets exactly one there.
    fn shadow(&self, pool: &HostPool) -> Entry {
        let block = |block: &Arc<HostBlock>| Arc::new(pool.shadow_block(block.range()));
        Entry {
            hint: self.hint,
            backing: match &self.backing {
                ErasedBacking::Spill => ErasedBacking::Spill,
                ErasedBacking::Reconstruct(rebuild) => ErasedBacking::Reconstruct(rebuild.clone()),
            },
            ops: self.ops,
            bytes: self.bytes,
            shape: self.shape.clone(),
            location: match &self.location {
                Location::Device(_) => Location::Device(shadow_tensor()),
                Location::Loading(_) => Location::Loading(Load::Shadow { planned: false }),
                Location::Host(host) => Location::Host(block(host)),
                Location::Dropped => Location::Dropped,
            },
            clean_copy: self.clean_copy.as_ref().map(block),
            save: self.save.as_ref().map(|save| {
                Save::Shadow(pool.shadow_block(match save {
                    Save::Copy { range, .. } => *range,
                    Save::Shadow(host) => host.range(),
                }))
            }),
            last_use: self.last_use,
        }
    }
}

impl Manager {
    /// What it would cost to run a plan now: the reloads, evictions, bytes
    /// moved and every other [`Stats`] counter of
    /// [`clear_expected`](Manager::clear_expected),
    /// [`expect_accesses(declared)`](Manager::expect_accesses) and then
    /// [`ensure_resident`](Manager::ensure_resident) of each of `calls` in
    /// turn. An empty `declared` is a plan with nothing declared.
    ///
    /// Nothing is moved or changed: no tensor, counter, declaration, trace
    /// event or callback, and no memory is allocated on the device or
    /// page-locked. The cost is a copy of the manager's bookkeeping, which
    /// grows with the number of tensors.
    ///
    /// Writes through [`tensor_mut`](Manager::tensor_mut) between the calls,
    /// and other `&mut` calls, are not modelled. What the manager holds when
    /// this is called is, including modified tensors and copies in flight.
    /// Kernels in flight are not seen: in a run, copying to the host a tensor
    /// that one may still be writing fails.
    ///
    /// Returns [`TierError::UnknownTensor`] for an id that is not registered.
    /// A plan that would not fit is not an error: see [`Estimate::failure`].
    pub fn estimate(
        &self,
        declared: &[TensorId],
        calls: &[&[TensorId]],
    ) -> Result<Estimate, TierError> {
        let mut named = declared
            .iter()
            .chain(calls.iter().flat_map(|call| call.iter()));
        if let Some(&id) = named.find(|id| !self.entries.contains_key(id)) {
            return Err(TierError::UnknownTensor(id));
        }
        let mut shadow = self.shadow();
        shadow.expected.extend(declared);
        let failure = calls
            .iter()
            .enumerate()
            .find_map(|(i, call)| shadow.ensure_resident(call).err().map(|e| (i, e)));
        let timing_dependent = shadow.has_planned_load()
            || shadow.dry.as_ref().is_some_and(|dry| dry.timing_dependent);
        Ok(Estimate {
            stats: shadow.stats(),
            exact: !timing_dependent,
            failure,
        })
    }

    /// The rates of copies this manager has waited for from start to end:
    /// among the first 256 reloads and the first 256 spills that an access or
    /// an admission had to wait for, those made while no other copy was in
    /// flight. Page-locking is not counted. A direction with no such copy is
    /// `None`; a manager that prefetches may never have one, and its caller
    /// can supply rates of its own.
    pub fn copy_rates(&self) -> CopyRates {
        CopyRates {
            to_device: self.copies.to_device.rate(),
            to_host: self.copies.to_host.rate(),
        }
    }

    /// A manager that holds the same accounts as this one and nothing of what
    /// they stand for, with the event counters at zero and the peak at the
    /// present residency. Its declared accesses are left empty.
    fn shadow(&self) -> Manager {
        let host_pool = self.host_pool.shadow();
        let entries = self
            .entries
            .iter()
            .map(|(&id, entry)| (id, entry.shadow(&host_pool)))
            .collect();
        Manager {
            config: Config {
                trace_capacity: 0,
                ..self.config
            },
            entries,
            next_id: self.next_id,
            clock: self.clock,
            expected: VecDeque::new(),
            in_use: self.in_use.clone(),
            stream_to_device: None,
            stream_to_host: None,
            host_pool,
            host_reserved: self.host_reserved,
            stats: Stats {
                resident_bytes: self.stats.resident_bytes,
                spilled_bytes: self.stats.spilled_bytes,
                host_bytes: self.stats.host_bytes,
                peak_resident_bytes: self.stats.resident_bytes,
                ..Stats::default()
            },
            pressure_armed: self.pressure_armed,
            on_pressure: None,
            trace: Trace::new(Instant::now(), 0),
            copies: CopyTotals::default(),
            dry: Some(DryRun::default()),
        }
    }
}

#[cfg(test)]
mod tests {
    //! These need no GPU: the managers here only keep accounts, as the shadow
    //! does. `tests/estimate.rs` compares estimates with real runs.

    use super::*;
    use crate::dtype::{Erased, ops};
    use crate::{Hint, HostAlloc, Policy};
    use cutile::error::Error;
    use std::rc::Rc;

    const S: usize = 4096;

    fn accounts(config: Config) -> Manager {
        Manager::new(config).shadow()
    }

    /// Where an added tensor starts.
    #[derive(Clone, Copy)]
    enum Start {
        /// Resident, with no copy in host memory.
        Resident,
        /// Resident, with a clean copy.
        Clean,
        /// Spilled.
        Host,
        /// Evicted, to be rebuilt.
        Dropped,
    }

    /// A block of host memory, if the pool has room for one.
    fn block(m: &Manager, bytes: usize) -> Option<Arc<HostBlock>> {
        let grow = m.config.host_alloc == HostAlloc::Lazy;
        m.host_pool.alloc_shadow(bytes, grow).unwrap().map(Arc::new)
    }

    fn add(m: &mut Manager, bytes: usize, hint: Hint, start: Start) -> TensorId {
        let room = || block(m, bytes).expect("host room");
        let (location, clean_copy) = match start {
            Start::Resident => (Location::Device(shadow_tensor()), None),
            Start::Clean => (Location::Device(shadow_tensor()), Some(room())),
            Start::Host => (Location::Host(room()), None),
            Start::Dropped => (Location::Dropped, None),
        };
        let backing = match start {
            Start::Dropped => {
                ErasedBacking::Reconstruct(Rc::new(|| -> Result<Arc<Erased>, Error> {
                    unreachable!("a dry run rebuilds nothing")
                }))
            }
            _ => ErasedBacking::Spill,
        };
        if matches!(start, Start::Resident | Start::Clean) {
            m.stats.resident_bytes += bytes;
            m.stats.peak_resident_bytes = m.stats.resident_bytes;
        }
        if matches!(start, Start::Host) {
            m.stats.spilled_bytes += bytes;
        }
        if matches!(start, Start::Host | Start::Clean) {
            m.stats.host_bytes += bytes;
        }
        let id = TensorId(m.next_id);
        m.next_id += 1;
        m.clock += 1;
        m.entries.insert(
            id,
            Entry {
                hint,
                backing,
                ops: ops::<u8>(),
                bytes,
                shape: vec![bytes],
                location,
                clean_copy,
                save: None,
                last_use: m.clock,
            },
        );
        id
    }

    #[test]
    fn copy_engine_busy_time_adds_the_two_directions() {
        let estimate = Estimate {
            stats: Stats {
                bytes_to_device: 3000,
                bytes_to_host: 1000,
                ..Stats::default()
            },
            exact: true,
            failure: None,
        };
        let rates = CopyRates {
            to_device: Some(1000.0),
            to_host: Some(500.0),
        };
        assert_eq!(
            estimate.copy_engine_busy_time(rates),
            Some(Duration::from_secs(5))
        );
        for unusable in [None, Some(0.0), Some(-1.0), Some(f64::INFINITY)] {
            let rates = CopyRates {
                to_host: unusable,
                ..rates
            };
            assert_eq!(estimate.copy_engine_busy_time(rates), None);
        }
        let nothing = Estimate {
            stats: Stats::default(),
            ..estimate
        };
        assert_eq!(
            nothing.copy_engine_busy_time(CopyRates::default()),
            Some(Duration::ZERO),
            "a direction with nothing to move needs no rate"
        );
    }

    #[test]
    fn only_so_many_copies_are_looked_at_for_a_rate() {
        let mut m = accounts(Config::new(S, Policy::EvictLru));
        for _ in 0..SAMPLED {
            assert!(m.copies.sample_to_device());
        }
        assert!(!m.copies.sample_to_device());
        assert!(m.copies.sample_to_host(), "each direction has its own");
    }

    #[test]
    fn a_rate_is_the_bytes_over_the_time_and_unknown_before_any_copy() {
        let mut m = accounts(Config::new(S, Policy::EvictLru));
        assert_eq!(m.copy_rates(), CopyRates::default());
        m.copies.add_to_device(1000, Duration::from_secs(1));
        m.copies.add_to_device(2000, Duration::from_secs(1));
        assert_eq!(m.copy_rates().to_device, Some(1500.0));
        assert_eq!(m.copy_rates().to_host, None);
    }

    #[test]
    fn an_unknown_tensor_is_an_error() {
        let mut m = accounts(Config::new(S, Policy::EvictLru));
        let a = add(&mut m, S, Hint::Evictable, Start::Host);
        let stranger = TensorId(99);
        for (declared, call) in [([stranger], [a]), ([a], [stranger])] {
            let err = m.estimate(&declared, &[&call]).unwrap_err();
            assert!(matches!(err, TierError::UnknownTensor(id) if id == stranger));
        }
    }

    #[test]
    fn a_clean_copy_dropped_for_room_is_free_in_the_shadow_without_a_gpu() {
        let mut m = accounts(Config {
            host_limit_bytes: 2 * S,
            ..Config::new(2 * S, Policy::EvictLru)
        });
        let r = add(&mut m, S, Hint::Evictable, Start::Host);
        add(&mut m, S, Hint::Evictable, Start::Resident);
        add(&mut m, S, Hint::Evictable, Start::Clean);
        let estimate = m.estimate(&[], &[&[r]]).unwrap();
        assert!(estimate.exact);
        assert!(estimate.failure.is_none(), "{:?}", estimate.failure);
        let s = estimate.stats;
        assert_eq!(
            (
                s.clean_copies_dropped,
                s.evictions,
                s.reloads,
                s.bytes_to_host
            ),
            (1, 1, 1, S as u64)
        );
    }

    #[test]
    fn an_arena_compaction_moves_the_shadows_blocks_without_a_gpu() {
        let mut m = accounts(Config {
            host_limit_bytes: 3 * S,
            host_alloc: HostAlloc::Eager,
            ..Config::new(2 * S, Policy::EvictLru)
        });
        m.host_pool.reserve_shadow(3 * S);
        let first = block(&m, S).unwrap();
        let y = add(&mut m, S, Hint::Evictable, Start::Host);
        drop(first);
        add(&mut m, 2 * S, Hint::Evictable, Start::Resident);
        let estimate = m.estimate(&[], &[&[y]]).unwrap();
        assert!(estimate.exact);
        assert!(estimate.failure.is_none(), "{:?}", estimate.failure);
        let s = estimate.stats;
        assert_eq!(
            (s.evictions, s.reloads, s.bytes_to_host),
            (1, 1, 2 * S as u64)
        );
    }

    #[test]
    fn a_prefetch_the_plan_does_not_wait_for_is_not_exact() {
        let mut m = accounts(Config {
            prefetch_depth: 1,
            ..Config::new(2 * S, Policy::EvictLookahead)
        });
        let a = add(&mut m, S, Hint::Evictable, Start::Host);
        let b = add(&mut m, S, Hint::Evictable, Start::Host);
        let c = add(&mut m, 2 * S, Hint::Evictable, Start::Host);
        // Still loading when the plan ends.
        assert!(!m.estimate(&[a, b], &[&[a]]).unwrap().exact);
        // Waited for, so it counts the same however far its copy had got.
        assert!(m.estimate(&[a, b], &[&[a], &[b]]).unwrap().exact);
        // Evicted to make room for c.
        let evicted = m.estimate(&[a, b], &[&[a], &[c]]).unwrap();
        assert!(!evicted.exact);
        assert_eq!(evicted.stats.prefetches_cancelled, 1);
    }

    /// Xorshift: enough to vary the cases, the same ones every time.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        fn draw(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.draw() % n as u64) as usize
        }

        fn some_of(&mut self, ids: &[TensorId], most: usize) -> Vec<TensorId> {
            (0..1 + self.below(most))
                .map(|_| ids[self.below(ids.len())])
                .collect()
        }
    }

    /// With `read_only`, no resident tensor lacks a copy in host memory, as
    /// with weights registered from there.
    fn random_accounts(rng: &mut Rng, read_only: bool) -> (Manager, Vec<TensorId>) {
        let policy = [Policy::Strict, Policy::EvictLru, Policy::EvictLookahead][rng.below(3)];
        let limit = match rng.below(3) {
            0 => usize::MAX,
            _ => (2 + rng.below(12)) * S,
        };
        let eager = limit != usize::MAX && rng.below(2) == 0;
        let budget = (3 + rng.below(6)) * S;
        let mut m = accounts(Config {
            host_limit_bytes: limit,
            host_alloc: if eager {
                HostAlloc::Eager
            } else {
                HostAlloc::Lazy
            },
            prefetch_depth: rng.below(4),
            free_victim_slack: rng.below(4),
            ..Config::new(budget, policy)
        });
        if eager {
            m.host_pool.reserve_shadow(limit);
        }
        let ids = (0..3 + rng.below(8))
            .map(|_| {
                let bytes = (1 + rng.below(3)) * S;
                let hint = match rng.below(10) {
                    0 => Hint::Pinned,
                    1 | 2 => Hint::Hot,
                    _ => Hint::Evictable,
                };
                let fits = m.stats.resident_bytes + bytes <= budget;
                let mut start = match rng.below(4) {
                    0 if fits && !read_only => Start::Resident,
                    0 | 1 if fits => Start::Clean,
                    2 => Start::Dropped,
                    _ => Start::Host,
                };
                // A start that needs a block needs room in the pool for it.
                let needs_block = matches!(start, Start::Clean | Start::Host);
                if needs_block && block(&m, bytes).is_none() {
                    start = Start::Dropped;
                }
                add(&mut m, bytes, hint, start)
            })
            .collect();
        (m, ids)
    }

    /// Leaves declarations, loads and copies to the host behind, as use does.
    /// A call that fails for lack of room is part of that.
    fn use_a_while(rng: &mut Rng, m: &mut Manager, ids: &[TensorId]) {
        for _ in 0..rng.below(8) {
            match rng.below(4) {
                0 => m.expect_accesses(&rng.some_of(ids, 6)).unwrap(),
                1 => {
                    let _ = m.write_back(&rng.some_of(ids, 3));
                }
                2 => {
                    let _ = m.prefetch(&rng.some_of(ids, 2));
                }
                _ => {
                    let _ = m.ensure_resident(&rng.some_of(ids, 3));
                }
            }
        }
    }

    /// Runs a plan on a copy of `m` in which the copies go as `go` says, and
    /// returns what an estimate would: the counters and the failure.
    fn run_as(
        m: &Manager,
        go: CopiesGo,
        declared: &[TensorId],
        calls: &[&[TensorId]],
    ) -> (Stats, Option<String>) {
        let mut copy = m.shadow();
        copy.dry.as_mut().expect("a shadow").copies = go;
        copy.expected.extend(declared);
        let failure = calls.iter().enumerate().find_map(|(i, call)| {
            let failed = copy.ensure_resident(call).err();
            failed.map(|e| format!("{:?}", (i, e)))
        });
        (copy.stats(), failure)
    }

    /// Estimates a plan and runs it with the copies going every way. An exact
    /// estimate has to hold in all of them. Returns it, and whether it held.
    fn held_however_copies_go(
        rng: &mut Rng,
        m: &Manager,
        declared: &[TensorId],
        calls: &[&[TensorId]],
        what: &str,
    ) -> (Estimate, bool) {
        let estimate = m.estimate(declared, calls).unwrap();
        let failure = estimate.failure.as_ref().map(|f| format!("{f:?}"));
        let predicted = (estimate.stats, failure);
        let mut held = true;
        let mut ways = vec![CopiesGo::Finished, CopiesGo::Pending];
        ways.extend((0..4).map(|_| CopiesGo::Random(rng.draw() | 1)));
        for go in ways {
            let ran = run_as(m, go, declared, calls);
            if estimate.exact {
                assert_eq!(ran, predicted, "{what}, {go:?}: called exact");
            }
            held &= ran == predicted;
        }
        (estimate, held)
    }

    // What `exact` promises: the numbers do not depend on how the copies went.
    #[test]
    fn an_estimate_called_exact_holds_however_the_copies_go() {
        let mut rng = Rng::new(0);
        // Nothing but the eviction of a load the plan started makes this one
        // depend on a copy.
        let mut m = accounts(Config {
            prefetch_depth: 1,
            ..Config::new(2 * S, Policy::EvictLookahead)
        });
        let a = add(&mut m, S, Hint::Evictable, Start::Host);
        let b = add(&mut m, S, Hint::Evictable, Start::Host);
        let c = add(&mut m, 2 * S, Hint::Evictable, Start::Host);
        let (estimate, held) =
            held_however_copies_go(&mut rng, &m, &[a, b], &[&[a], &[c]], "evicted load");
        assert!(!estimate.exact && !held);

        let (mut exact_prefetching, mut differed) = (0, 0);
        for seed in 0..6000 {
            let mut rng = Rng::new(seed);
            let read_only = seed.is_multiple_of(2);
            let (mut m, ids) = random_accounts(&mut rng, read_only);
            m.dry.as_mut().expect("a shadow").copies = CopiesGo::Random(rng.draw() | 1);
            use_a_while(&mut rng, &mut m, &ids);

            let calls: Vec<Vec<TensorId>> = (0..1 + rng.below(8))
                .map(|_| rng.some_of(&ids, 3))
                .collect();
            let declared = match rng.below(4) {
                0 => Vec::new(),
                1 => rng.some_of(&ids, 10),
                _ => calls.concat(),
            };
            let plan: Vec<&[TensorId]> = calls.iter().map(Vec::as_slice).collect();
            let what = format!("seed {seed}");
            let (estimate, held) = held_however_copies_go(&mut rng, &m, &declared, &plan, &what);
            exact_prefetching += usize::from(estimate.exact && estimate.stats.prefetches > 0);
            differed += usize::from(!estimate.exact && !held);
        }
        assert!(
            exact_prefetching >= 100 && differed >= 100,
            "the cases are too narrow: {exact_prefetching} exact with prefetches, \
             {differed} that did differ"
        );
    }

    // The shadow of a manager that only keeps accounts must do what that
    // manager does when it is run itself: this checks that nothing is lost or
    // shared on the way into the shadow.
    #[test]
    fn an_estimate_of_accounts_matches_running_them() {
        let (mut exact, mut inexact, mut failed, mut dropped, mut prefetched) = (0, 0, 0, 0, 0);
        for seed in 0..3000 {
            let mut rng = Rng::new(seed);
            let (mut m, ids) = random_accounts(&mut rng, false);
            use_a_while(&mut rng, &mut m, &ids);

            let calls: Vec<Vec<TensorId>> = (0..1 + rng.below(8))
                .map(|_| rng.some_of(&ids, 3))
                .collect();
            let declared = match rng.below(3) {
                0 => Vec::new(),
                1 => calls.concat(),
                _ => rng.some_of(&ids, 10),
            };
            let plan: Vec<&[TensorId]> = calls.iter().map(Vec::as_slice).collect();

            let before = (m.stats(), m.expected_accesses());
            let estimate = m.estimate(&declared, &plan).unwrap();
            let again = m.estimate(&declared, &plan).unwrap();
            assert_eq!(estimate.stats, again.stats, "seed {seed}");
            assert_eq!(estimate.exact, again.exact, "seed {seed}");
            assert_eq!(
                (m.stats(), m.expected_accesses()),
                before,
                "seed {seed}: an estimate changed the manager"
            );

            m.stats = m.shadow().stats;
            m.clear_expected();
            m.expect_accesses(&declared).unwrap();
            let failure = plan
                .iter()
                .enumerate()
                .find_map(|(i, call)| m.ensure_resident(call).err().map(|e| (i, e)));
            assert_eq!(estimate.stats, m.stats(), "seed {seed}");
            assert_eq!(
                format!("{:?}", estimate.failure),
                format!("{failure:?}"),
                "seed {seed}"
            );
            let budget = m.config.budget_bytes;
            assert!(estimate.stats.peak_resident_bytes <= budget, "seed {seed}");

            exact += usize::from(estimate.exact);
            inexact += usize::from(!estimate.exact);
            failed += usize::from(failure.is_some());
            dropped += estimate.stats.clean_copies_dropped;
            prefetched += estimate.stats.prefetches;
        }
        assert!(
            exact > 0 && inexact > 0 && failed > 0 && dropped > 0 && prefetched > 0,
            "the cases are too narrow: {exact} exact, {inexact} not, {failed} failing, \
             {dropped} copies dropped, {prefetched} prefetches"
        );
    }
}
