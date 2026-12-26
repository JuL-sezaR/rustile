# Milestone 2.5: a faster pass and a cost estimate

Status: in progress, started 2026-12-26 on branch `m2.5` (from `41325ca`).

## Why

Milestone 3 routes requests on what a local run would cost. That needs two
things Milestone 2 does not have: a forward pass whose time is mostly the
model's own work, and a way to ask tiermem what a run would cost before doing
it.

## What was suspected, before measuring

Read from the code and the 2026-12-24 runs; Task 1 checks it.

1. ARC's matrix products convert BF16 weights to F32 and multiply in F32. The
   F32 linear benchmark reached 1.8 TFLOP/s and the BF16 one 26.
2. Every kernel call allocates its output, fills it with zeros in a launch of
   its own, waits, launches the kernel that overwrites it, and waits again.
   About 260 calls per trunk pass.

## Goals

- Know where a trunk pass spends its time, from a trace.
- Remove the fills and most of the waits, with the same bits out.
- Try F32-accurate products from BF16 pieces; keep them only if they pass the
  existing tolerances and are faster by more than the 10% run variance.
- `tiermem` answers "what would this access plan cost now?" without moving
  anything, and its counts equal the real counters.

## Not goals

Branching plans, sequences over 512 tokens, a KV cache, a cutile upgrade,
routing itself.

## What would make this a failure

- An answer that changes because of eviction, a freed tensor, or a race.
- A tolerance loosened to make a test pass.
- A speed claim without its raw output, or one inside the 10% variance.
- An estimate that drifts from the manager's real decisions because the policy
  was written twice.

## Constraints

- cutile stays `=0.4.0`.
- No tile larger than those in `tilekernels/src/tiles.rs`; every cargo command
  that can reach a kernel runs under `.claude/skills/cutile-kernels/scripts/guard.sh`.
- No tolerance in `docs/design/kernels.md` changes.
- `unsafe` only where cutile's own API asks for it, each with a safety comment
  naming who keeps the memory alive, initialized and unaliased.
- **No kernel may be in flight when `Manager` is called mutably**: an eviction
  frees device memory, and `SaveToHost` does not see kernels in flight
  (issue #32).
- Before and after are measured with binaries of both commits taking turns on
  the same machine, on the same day. Medians per process, at least 3 processes.

## Approaches

**Fewer waits.** (a) Chain cutile's lazy operations per layer and wait once
per layer. (b) Submit each kernel at once to one stream, and wait at the layer
boundary. (c) Capture a CUDA graph per layer and replay it. (c) is out: a graph
bakes in device addresses, and the manager moves tensors. Between (a) and (b)
the implementer chooses after reading cuda-async, and the reviewer checks the
choice. Waiting at the layer boundary is what keeps the constraint above.

**F32 accuracy on BF16 hardware.** (a) Split `x` into three BF16 pieces and add
three BF16 products with F32 accumulation; `w` is BF16 already, so three
products are enough. (b) Round `x` to BF16, one product: closer to Rayline's
BF16 engine but outside our tolerances, so out. (c) TF32: also outside. (a) is
tried.

**Cost estimate.** (a) Run the manager's own decision code against a copy of its
bookkeeping. (b) Write a separate simulator. (b) drifts, so (a), as far as the
code allows.

## Tasks

In order. Each is reviewed before the next starts.

### Task 1: trace

Trace the trunk at 64 and 512 tokens where it fits. Report GPU time per kernel,
the share of fills, launches and waits per request, GPU idle time, and whether
suspicions 1 and 2 hold.

### Task 2: no fills, fewer waits

Outputs that a kernel fully overwrites are allocated uninitialized. A decoder
layer waits once. The public wrappers keep their signatures and their results.
A test compares the new path with the old one bit for bit, and a planted error
makes it fail.

### Task 3: split BF16 products

A separate kernel and wrapper beside `linear_bf16w`, tested against the CPU
reference at the existing limit, including large, tiny, `inf` and NaN inputs.
Used by ARC only if the goals above are met.

### Task 4: cost estimate

`Manager` gains a read-only estimate of an access plan: reloads, evictions,
bytes each way, peak resident bytes, and a time from measured copy rates.
Tests run the plan afterwards and compare the counts with `Stats` exactly.

## Task 4: how the estimate works

`Manager::estimate(&self, declared, calls)` answers for `clear_expected()`,
`expect_accesses(declared)` and then one `ensure_resident` per entry of
`calls`. It returns `Stats` (counters: what the plan adds; byte levels: what it
leaves; the plan's own peak), `exact`, and the call that would fail, if one
would. The code is `tiermem/src/estimate.rs`.

**One policy.** The estimate runs the real `ensure_resident` on a *shadow*
manager: a copy of the bookkeeping with `dry` set, where the leaves that touch
the device or host memory (`start_save`, `poll_save`, `finish_save`,
`start_prefetch`, `finish_load`, `reload`, `alloc_host`) do the accounting
only. `estimate` takes `&self`, and the shadow shares nothing it can change
with the real manager.

**The shadow owns its host blocks.** The host pool's decisions depend on
ownership: dropping the last `Arc<HostBlock>` frees its range, and
`compact_host` moves blocks only if it holds each one exclusively. A shadow that
shared the real `Arc`s would free nothing when it drops a clean copy and could
not compact, and would report `HostBudgetExceeded` for a plan that succeeds.
So the shadow pool copies the free lists, with no memory behind them, and each
real block (including one inside a copy in flight) gets one shadow block at the
same chunk, offset and length.

**When it is exact.** Only the progress of asynchronous copies is unknown: a
write-back may or may not have finished when it is looked at, and a prefetch may
finish at submission (cuda-async spins 20 us for it) or stay loading. The dry
run assumes write-backs finished and prefetches still loading, and sets
`exact = false` as soon as a decision depends on either: a save is polled; room
is made in the host pool with a save or a load of the run's own outstanding;
such a load is considered for eviction or write-behind, or evicted; or the plan
ends with it not waited for. No bounds are given for the other case: eviction is
not monotonic in copy timing. **A new place that learns how far a copy has got
must join this list.**

So a plan is always exact with `prefetch_depth == 0` and no `write_back`
outstanding. A read-only pass with prefetch is exact if each load it starts is
waited for and none is weighed for eviction; ARC's trunk pass was, in every
configuration tried (below).

**Time.** `copy_engine_busy_time(rates)` is bytes over rate, the two directions
added because this GPU has one async copy engine. It is not a latency.
`copy_rates()` uses, of the first 256 copies each way that were waited for from
submission to end, those with no other copy outstanding; the trace cannot
serve, since a prefetched tensor's `Reload` event covers only the remaining
wait.

**Not modelled:** `tensor_mut`, `prefetch`, `write_back`, `register` and
`unregister` inside a plan; device and driver failures; a failing `rebuild`.

**Checks.** `tiermem/tests/estimate.rs` estimates, runs and compares every
counter, on fixed and random plans, three times over (spin budget as is, 0 and
1000000). Without a GPU, `tiermem/src/estimate.rs` runs random plans on
managers that only keep accounts, with copies finishing at once, never, or at random, and requires
an exact estimate to hold in every case. To show that the tests can fail, each
of these planted errors must break one: the shadow starting with `clock` 0; the
shadow sharing the entries' `Arc`s; `shadow.expected` left empty; the check for
an outstanding load dropped from the end of `estimate`; and `note_planned_load`
doing nothing, which the test without a GPU must catch.

**Seen (2026-12-26).** All of `tiermem`'s tests pass, the existing ones
unchanged, and each of the five planted errors fails several of the new ones.
No plan called exact differed from its run, also with the random tests run
temporarily over 600000 plans without a GPU and 36000 on it at each of the three
spin budgets. ARC's trunk pass (the order `trunk_with` declares, copied into a
throwaway program, since `arcmodel` does not expose it; embedding rows read on
the host; 64 tokens) was estimated and then run at 240 and 120 MiB, with LRU,
lookahead, and lookahead with prefetch 14 and 28, six passes each: all 48 were
exact and equal on every counter. One estimate of that pass took a median of
0.44 to 0.88 ms with all 581 tensors that `arc::load` registers, and 0.31 to
0.77 ms with the trunk's 161 (README).

## Decisions made without the user

The user approved the four tasks and asked for the rest to be decided while
they were away.

- **Agents run the benchmarks here.** The project skills leave them to the user;
  the order "Task 3 after Task 2 has been benchmarked" needs numbers now. Raw
  outputs are kept and marked agent-run, and README tables wait for the user's
  own run.
- Work is on branch `m2.5`; nothing is merged.
