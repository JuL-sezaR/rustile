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

## Decisions made without the user

The user approved the four tasks and asked for the rest to be decided while
they were away.

- **Agents run the benchmarks here.** The project skills leave them to the user;
  the order "Task 3 after Task 2 has been benchmarked" needs numbers now. Raw
  outputs are kept and marked agent-run, and README tables wait for the user's
  own run.
- Work is on branch `m2.5`; nothing is merged.
