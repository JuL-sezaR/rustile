# Design: follow-ups to the manager (steps 9 to 11)

Written 2026-12-03 (design phase). This is a spec to implement from, one step
at a time. It is not a result: nothing here is measured, and nothing from it
goes into the README until the step that implements it has numbers. It
continues [kernels.md](kernels.md), whose steps 1 to 8 are done, and the rules
at the top of that document apply here too: one step at a time, in order;
a test for every behavior change; the user runs every benchmark; the README
gets only what is implemented and measured; and a question goes under "Open
questions" below instead of a guess.

Work is on the branch `manager-followups`.

## Progress

| Step | State |
|---|---|
| 9 | Done. 9f: the timing test passed 20 of 20 runs on 2026-12-03 with no code change, and issue #13 was closed. |
| 10 | Done: `release_host_memory`, four tests (one more than the spec: the block of a write-back is kept) and the README. |
| 11 | Done. Measured 2026-12-03 (README "Cost-aware eviction for accesses"): no effect at 1 kernel per layer; at 8 kernels slack 2 cuts reloads from 12.0 to 10.6-10.8 per epoch, with a 5% run-time difference that is below the variance. The default stays 0. |

## Spec

### 9a. Error message

`TierError::HostBudgetExceeded`'s `Display` says "spilling", but
`register_host` raises it too. Change the text to
`host budget exceeded: requested {} with {} of {} held` (same three `mib`
values). Add a test in `manager.rs` that asserts the full text of a
`register_host` failure, for example with a host limit of one `BYTES` tensor
and two registrations:
`"host budget exceeded: requested 0.0 MiB with 0.0 MiB of 0.0 MiB held"`.
Compute the expected string from `mib`'s format (one decimal place, in MiB),
not from a guess. Check first that no test matches the old text
(`grep -rn spilling tiermem/tests`).

### 9b. Refuse a request larger than the whole host limit up front

Today `alloc_host(bytes, .., reclaim = true)` with `bytes >
host_limit_bytes` gives up every clean copy first. In lazy mode it also
unlocks every unused chunk. Only then does it fail with `HostBudgetExceeded`.
The PR #20 review confirmed this for `register_host` (3 clean copies dropped,
`host_bytes` 12288 to 0, `pinned_bytes` 12288 to 0 in lazy mode). Evicting a
tensor larger than the limit goes through the same path.

Change: at the top of `alloc_host`, if `bytes > self.config.host_limit_bytes`,
return `HostBudgetExceeded { requested_bytes: bytes, host_bytes:
self.stats.host_bytes, host_limit_bytes: self.config.host_limit_bytes }` at
once. Nothing is reclaimed, unlocked or compacted.

Tests (`manager.rs`):
- `a_host_registration_larger_than_the_host_limit_takes_nothing`: run for
  `HostAlloc::Lazy` and `HostAlloc::Eager`. Use a host limit of `2 * BYTES`
  and a budget of `3 * BYTES`. Register two tensors from host and make both
  resident, so they hold clean copies. `register_host` of `3 * N` elements is
  then `HostBudgetExceeded`, and `clean_copies_dropped`, `host_bytes` and
  `pinned_bytes` are unchanged.
- `evicting_a_tensor_larger_than_the_host_limit_takes_nothing`: use a host
  limit of `BYTES` and a budget of `4 * BYTES`. Register one tensor from the
  device and keep it resident with a clean copy (`reloaded_spill`-style, or
  register from host and load). Register a `2 * N` tensor from the device
  (`api::full(.., &[2 * N])`), then force it out by registering enough
  others. The eviction fails with `HostBudgetExceeded`, the tensor stays
  resident and the clean copy is kept (`clean_copies_dropped == 0`). Choose
  the sizes so that only the big tensor can be the victim: give the others
  `Hint::Hot` or protect them, and say which in a comment.

Update the doc of `Config::host_limit_bytes` (it says only "the eviction
fails"): a request larger than the whole limit fails at once, without
freeing anything.

### 9c. The byte view without a padding assumption

`register_host` views `&[T]` as `&[u8]`. `cuda_core::DType` is a public
`unsafe trait` whose contract says nothing about padding. A downstream
`#[repr(C)]` type with padding can implement it, and then the view reads
uninitialized bytes. The review compiled such a type.

Change:
- `HostBlock::fill_from(&mut self, bytes: &[MaybeUninit<u8>])`, copying with
  `copy_nonoverlapping` into `self.ptr.as_ptr().cast::<MaybeUninit<u8>>()`.
- `register_host` views `data` with
  `slice::from_raw_parts(data.as_ptr().cast::<MaybeUninit<u8>>(),
  size_of_val(data))`.
- Rewrite both `SAFETY` comments. The view no longer needs "no padding",
  because `MaybeUninit<u8>` may hold uninitialized bytes. The block now holds
  bytes that are only ever copied by the driver, never read as `u8` on the
  host. Say that the device gets the padding bytes as they were, and that
  `DType`'s contract (every byte sequence the device can produce is a valid
  value) covers reading them back.

No new test: the round-trip tests cover it, and they must still pass. In the
design doc, note that this revises step 7's wording in `kernels.md` (which
said "`DType` types are plain data without padding").

### 9d. Stale documentation

Update each of these so that it is true now that `register_host` exists.
Change only the stale words:
- `tiermem/src/lib.rs`, `Hint::Pinned`: "Admission fails if pinned tensors
  alone exceed the budget." `register_host` admits without checking the
  budget, so the failure then comes at the first `ensure_resident`. Say both.
- `tiermem/src/lib.rs`, `HostAlloc::Lazy`: "Lock a block the first time a
  spill finds no free one. The cost lands on the eviction that needs it."
  Registration from host memory also locks a block.
- `tiermem/src/lib.rs`, the doc of `reclaim_host`: "for a spill". It now also
  serves a registration from host memory.
- `tiermem/examples/overbudget.rs`, header: setup "already spills the ones
  that do not fit". That is true only with `--register device`.
- `README.md`, "Host memory pool": the `HostAlloc::Lazy` bullet ("locks a
  block the first time a spill finds no free one"). Add "or a tensor is
  registered from host memory". Leave the dated measurement sections alone:
  they describe what was measured then.
- `README.md` Limitations: "Tensors with no elements and tensors of rank 0
  are still not supported." The review confirmed that rank 0 with one element
  works through `register` (after `reshape(&[])`) and `register_host`,
  including eviction, reload and `unregister`. First add a test,
  `rank_zero_tensors_round_trip`, covering both ways of registering, an
  eviction and a reload, the contents, and `shape() == []`. Then change the
  sentence to say only that tensors with no elements are not supported
  (`register_host` refuses them, and `register` cannot get one from cutile's
  allocator). If the test fails, keep the sentence, and write down why in
  "Open questions".

### 9e. `overbudget` with `--register host` gives the right answer

Add a unit test in `overbudget.rs`,
`registering_from_the_host_computes_the_right_sum`. Call `run_once` with
`spill --lookahead --register host --layers 4 --layer-mib 1 --budget-mib 2
--epochs 2` and `write_trace = false`. Assert `failure.is_none()`,
`errors == 0` and `elements == 262_144` (1 MiB of `f32`). Then do the same
with `--prefetch 1 --dirty` added. This calls `run_once` in a unit test, as the
existing tests do, which is not running the benchmark.

### 9f. Issue #13

The flaky test was moved out of `manager.rs` into its own binary,
`tiermem/tests/timing.rs` (commit `6e17ea5`), so that no other test shares the
GPU while it runs. Check whether that settled it: run
`cargo test -p tiermem --test timing` 20 times in a loop and count passes.
- **20 of 20:** comment on #13 with the count, the commit that moved the
  test, and the date, then close it. No code change.
- **Any failure:** replace the ratio with a fixed floor that keeps what the
  test proves (`write_back` returns without waiting for the copy). A 32 MiB
  copy takes about 1.2 ms on this machine (2.46 ms per 64 MiB, README
  "Measuring"). Assert `submitted < waited / 2` **and** `waited > 0.5 ms`, so a
  too-fast eviction makes the test say so instead of passing by chance. Run
  it 20 times again, report both counts on the issue, and keep #13 open
  unless the second run is 20 of 20.

### 10. Giving unused page-locked memory back

Today page-locked memory is unlocked only when the host limit needs the room
for a block of another size, or when the manager is dropped (README
Limitations: "There is no call to give unused blocks back."). This is issue
#10's idea "A call to give unused page-locked blocks back to the system."

API:

```rust
impl Manager {
    /// Unlocks page-locked host memory that holds nothing, and returns how
    /// many bytes were unlocked. With `HostAlloc::Lazy`, that is every block
    /// whose tensor was unregistered, written to, or lost its clean copy.
    /// With `HostAlloc::Eager` it does nothing and returns 0: the arena is
    /// locked once and kept, which is what eager allocation is for.
    pub fn release_host_memory(&mut self) -> usize;
}
```

- `host.rs`: `HostPool::release_unused(&self) -> usize` unpins every chunk
  whose free list is whole (`chunk.free.is_whole(chunk.bytes)`) through
  `Inner::unpin`, and returns the bytes unpinned. A chunk with any block in
  use is kept. With `bytes == 0` blocks there is no chunk, so there is
  nothing to do.
- `Manager::release_host_memory` returns 0 in eager mode without touching the
  pool. Otherwise it calls `release_unused`. It does not wait for copies in
  flight: a block a copy is using is in use, so its chunk is not whole.
- `Stats::pinned_bytes` falls by the returned amount. `pin_time` is a total
  and does not fall.
- A later spill or `register_host` locks a new block as usual. Nothing else
  changes.

Tests (`manager.rs`):
- `release_host_memory_unlocks_only_unused_blocks`: lazy mode, budget
  `3 * BYTES`. Register four tensors from the device, so one is spilled
  (`pinned_bytes == BYTES`). Reload it, which evicts another tensor; the
  reloaded one keeps its block as a clean copy. Now `release_host_memory()`
  returns 0, because both blocks are in use. Unregister the spilled tensor,
  write to the reloaded one with `tensor_mut` (its clean copy goes), and
  `release_host_memory()` returns `2 * BYTES`, with `pinned_bytes == 0`. Work
  out the exact counts from the code before writing the asserts.
- `memory_released_is_locked_again_when_needed`: after a release, force a
  spill. It succeeds, the contents survive a round trip, `pinned_bytes`
  grows again and `pin_time` is larger than before.
- `release_host_memory_keeps_the_eager_arena`: eager mode with a host limit
  of `4 * BYTES`. After registrations and an unregister, it returns 0,
  `pinned_bytes` is unchanged and a later spill still works.
- A unit test in `host.rs`'s `tests` module cannot make chunks without a
  device. Cover `release_unused` through the manager tests above.

README: replace the Limitations sentence "There is no call to give unused
blocks back." with what is true now (lazy mode: `release_host_memory`; eager
mode keeps its arena). Add two or three sentences to the "Host memory pool"
section describing the call. There is no table, because nothing is measured.

### 11. Cost-aware eviction for accesses

Issue #10: "An access still evicts the tensor needed farthest away even when
that means waiting for a copy and a slightly nearer one is free." Issue #7
shows the case. With `--dirty --prefetch 1` and little compute, prefetch
often finds no free victim, and the access falls back to evicting the
farthest tensor. That is the layer just written, whose copy to the host it
then waits for.

The change is opt-in, with a knob, so the default behavior and every number in
the README stay as they are.

```rust
pub struct Config {
    // ...
    /// For [`Policy::EvictLookahead`]: when making room for an access (or
    /// for [`Manager::prefetch`]), and the tensor the policy would evict
    /// first would need a copy to the host, evict instead the first tensor
    /// in the policy's order that is free to evict (it has a host copy or
    /// can be rebuilt) and whose next declared use is at most this many
    /// positions sooner. Only tensors of the same hint rank are considered.
    /// Zero, the default, keeps the policy's order.
    pub free_victim_slack: usize,
}
```

`Config::new` sets it to 0. The automatic prefetch path
(`try_make_room_now`) is unchanged: it already evicts only free tensors.

In `try_make_room`, inside the loop, after the Strict and `keep_before`
checks on the first victim `(first, first_next)`:

1. If `free_victim_slack == 0`, or the policy is not `EvictLookahead`, or
   `self.evicts_for_free(first)?` is true, evict `first` as today.
2. Otherwise, take the first `(v, v_next)` in `victims(protect)` after `first`
   for which all of these hold:
   - it has the same `hint.eviction_rank()` as `first`;
   - `self.evicts_for_free(v)?` is true;
   - `keep_before` does not protect it
     (`!keep_before.is_some_and(|pos| v_next <= pos)`);
   - the distance is within the slack. If `first_next == usize::MAX` (no
     declared use), only another tensor with `v_next == usize::MAX`
     qualifies. Otherwise `v_next != usize::MAX` and
     `first_next - v_next <= free_victim_slack`.
3. Evict `v` if one was found; otherwise evict `first` as today.

Ties and order follow `victims()`. Nothing else in the policy changes.

Stats: add `Stats::free_victims_chosen: u64`, which counts the evictions
where step 3 chose `v`.

Tests (`manager.rs`), all deterministic. They use clean copies and dirty
tensors, not copies in flight, so timing cannot change the result:
- `free_victim_slack_evicts_a_nearer_clean_tensor`: lookahead, budget
  `3 * BYTES`, `free_victim_slack: 1`. Arrange `a` dirty (registered from the
  device and never spilled, so it needs a copy) and `b` clean (registered
  from host and made resident, so it has a clean copy). Fill the third slot
  with `c`, declare `[d, c, b, a]` so that `a` is the farthest and `b` is one
  position nearer, then `ensure_resident(&[d])` with `d` on the host. The
  result: `b` is evicted and `a` stays, `bytes_to_host` does not grow,
  `clean_evictions` grows by 1 and `free_victims_chosen == 1`.
- `free_victim_slack_zero_keeps_the_policy_order`: the same set-up with slack
  0. `a` is evicted, `bytes_to_host` grows by `BYTES` and
  `free_victims_chosen == 0`.
- `free_victim_slack_respects_the_distance`: the same set-up with slack 1,
  but with `b` two positions nearer than `a`. `a` is evicted.
- `free_victim_slack_respects_the_hint_rank`: `b` is `Hint::Hot` and `a`
  `Evictable`, with slack 1. `a` is evicted.
- `free_victim_slack_does_not_trade_an_undeclared_victim_for_a_declared_one`:
  `a` is not in the plan (`usize::MAX`) and `b` is. `a` is evicted.
- `free_victim_slack_is_ignored_without_lookahead`: `Policy::EvictLru`, slack
  5. The LRU order is kept.
Work out each set-up by reading `victims()` before writing the asserts, and
put a short comment in each test saying why the expected victim is the one.

Benchmark: add `--free-victim-slack N` to `overbudget` (default 0). It needs
`--lookahead` (the same assert style as `--prefetch`). Pass it into
`Config`. Print `free victims    {n}` in `print_counters`, and add
` free-victim-slack=N` to the header line when N > 0. Parser tests: the
default is 0; the flag is read; it is rejected without `--lookahead` (a
`should_panic` with the assert message).

Commands to hand the user (on the step 11 branch with the code committed).
They alternate the slack values in each round, because of issue #12:

```sh
cargo build --release -p tiermem --example overbudget
bin=./target/release/examples/overbudget
for round in 1 2 3; do
  for work in 1 8; do
    for slack in 0 1 2; do
      echo "== round $round, work $work, slack $slack"
      $bin spill --lookahead --dirty --epochs 30 --prefetch 1 --work $work --free-victim-slack $slack \
        | grep -E '^(time|  setup|  run|evictions|clean evictions|reloads|prefetches|write-backs|free victims|moved)'
    done
  done
done
```

What to claim:
- Per (work, slack), take the three per-round medians of `run`. Compare
  slack 1 and slack 2 with slack 0 per work level. If the min-to-max ranges
  overlap, the README says no difference. If they do not overlap, report the
  difference with the counters that explain it (reloads per epoch, write-backs,
  free victims, bytes moved).
- Slack 0 is today's behavior by construction. Its counters should be the
  same in all three rounds. If they are not, say so (prefetch timing can move
  them a little); do not hide it.
- Nobody knows the outcome in advance. It may cost reloads: a nearer victim
  comes back sooner. Report what the numbers show, including "it does not
  help". Whichever way it goes, keep the default at 0, and add a line to
  issue #7 with the result.

README: a section "Cost-aware eviction for accesses", after "Registering from
host memory": the knob, the table (run phase, three per-round medians as
ranges, plus reloads per epoch and free victims), and "what this shows". If
it helps, also update the Limitations bullet about prefetching a written
workload.

### Not in this round (do not implement)

- Chaining a reload behind a write-back with a stream event (#7, #10).
  `cuda_core` 0.4 has `Stream::new_event` and `Stream::wait_event`, so the
  API exists. It changes how a slot's device memory is reused, which needs
  its own design.
- Backing off write-behind when copies fall behind (#7, #10). It needs a test
  that does not depend on copy timing, which nobody has designed yet.
- Row-granular residency for embedding tables, and trying two copy streams on
  a device with more than one async engine (there is no such device here).

## Review follow-ups (issue #8)

Written 2026-12-19, after the work, on the branch `tiermem-hardening` (not
merged). It is a record, not a spec.

Fixed:

- A tensor still held by a failed copy makes `tensor_mut` and `unregister`
  return `TierError::Device` instead of panicking.
- The automatic prefetch no longer fails an access that succeeded. Its
  failures and the write-behind's are counted (`Stats::prefetch_failures`,
  `Stats::write_behind_skipped`), and `EventKind::PrefetchFailed` marks the
  former in the trace.
- The trace is bounded (`Config::trace_capacity`, `Trace::dropped`,
  `Manager::clear_trace`), the Chrome export records how many events were
  dropped, and `trunkbench` stops with an error instead of summing the stall
  from a trace that dropped any.
- A tensor of more than `i32::MAX` elements is refused: spill-backed ones by
  `register` and `register_with`, and by `register_host`, which already did.
  The check and `register_host`'s use of it are tested; `register_with`'s is
  not, because no device tensor that large was made.
- A rebuilt tensor of another shape than registered is refused.

Tests added for behaviour that had none: `EvictLru` with automatic prefetch,
write-behind with `Hot` and `Pinned` tensors, a kernel writing through
`tensor_mut`, and `HostPool` on its own.

Left, in issue #32: real copy failures are untested (they need a faulting
device); `SaveToHost` does not see a kernel write still in flight; and
`evict` does not check for a handle held by a failed copy (found by reading,
possibly unreachable).

## Open questions

None yet.
