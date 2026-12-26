# rustile → tiermem

Toward an AI-aware OS layer: coordinated memory, scheduling and observability
for ML workloads across CPU RAM, GPU VRAM and other accelerators.

The plan is **user space first**. Every idea on the list (tiered memory,
recoverable OOM, workload-aware scheduling) needs cooperation from the GPU
driver and runtime, so each one starts as a Rust library on top of
[cuTile Rust](https://github.com/nvlabs/cutile-rs). Only the pieces that need
enforcement across processes (quotas, isolation, accounting) move toward the
kernel, through cgroups, eBPF or HMM, and only once the API has been proven
here.

Ideas that are not implemented or not measured are in
[NOVELTIES.md](NOVELTIES.md). The feasibility report for Milestone 2, with a
note on how it ended, is in
[docs/milestone-2-feasibility.md](docs/milestone-2-feasibility.md), and
the design for the tile kernels and the manager changes they need is in
[docs/design/kernels.md](docs/design/kernels.md), and the follow-ups to the
manager are in
[docs/design/manager-followups.md](docs/design/manager-followups.md).
Loading ARC 1.0's weights is specified in
[docs/design/arc-weights.md](docs/design/arc-weights.md), and running its
trunk and question head in
[docs/design/arc-forward.md](docs/design/arc-forward.md).

## Crates

| Crate | What it is |
|---|---|
| [`tiermem`](tiermem/) | VRAM budget manager for tensors of any element type, registered from the device or from host memory: residency hints, eviction (spill to pinned host RAM or rebuild), lookahead eviction, prefetch and asynchronous write-back on copy streams of its own, a pool of page-locked host memory (locked as needed or up front) with a limit, soft-limit pressure callbacks with hysteresis, recoverable budget errors with a diagnostic snapshot, Chrome-trace timeline. |
| [`tilekernels`](tilekernels/) | Tile kernels on cuTile Rust, each tested against a CPU reference: softmax, RMSNorm, embedding gather, a linear layer, and what ARC's decoder layers need on top of those (rotary positions, causal attention, a causal convolution, the gated delta rule and elementwise gates). |
| [`weights`](weights/) | Loads safetensors files into a `tiermem` manager from host memory, one tensor at a time, with a hint per tensor name. `weights::arc` knows ARC 1.0's three weight files and which of their tensors to keep on the device. |
| [`arcmodel`](arcmodel/) | ARC 1.0's shared trunk (embedding, decoder layers 0 to 11, final norm), its three signal heads and its question head (decoder layers 12 to 23 and a pointer) on weights a `tiermem` manager holds, checked against `transformers`. |
| [`vecadd`](vecadd/) | The original cuTile hello-world: a single tile kernel adding two vectors. |

## Milestone 1: run a working set larger than the budget

`tiermem/examples/overbudget.rs` streams 12 × 64 MiB "layers" (768 MiB)
through an add kernel, three passes, under a 256 MiB budget.

```sh
cargo run --release -p tiermem --example overbudget -- strict    # baseline: fails at layer 4
cargo run --release -p tiermem --example overbudget -- spill     # LRU, spill to host RAM
cargo run --release -p tiermem --example overbudget -- rebuild   # LRU, regenerate on device
cargo run --release -p tiermem --example overbudget -- spill --lookahead  # declared layer order
cargo run --release -p tiermem --example overbudget -- spill --lookahead --prefetch 1  # reload ahead of use
cargo run --release -p tiermem --example overbudget -- spill --lookahead --host-limit-mib 576  # cap host RAM
cargo run --release -p tiermem --example overbudget -- spill --lookahead --host-alloc eager  # page-lock host RAM up front
cargo run --release -p tiermem --example overbudget -- spill --budget-mib 1024  # everything fits
# add --work N to run the kernel N times per layer (a heavier layer)
# add --dirty to mark each layer as written after use, so evictions copy back
# add --register host to register the layers from host memory (spill only)
# add --copy-streams 1 to run copies in both directions on one stream
# add --runs N for N measured runs after a warmup run (default 5)
# add --trace out.json and open it in ui.perfetto.dev
```

First results (RTX 5080 Laptop, WSL2, 2026-10-18):

| Mode | Result | Time | Reloads | Bytes moved |
|---|---|---|---|---|
| strict | recoverable `BudgetExceeded` at layer 4 | — | — | 0 |
| spill | correct | 1.88 s | 36 / 36 accesses | 5120 MiB |
| rebuild | correct | 0.068 s | 36 rebuilt | 0 |
| fits in budget | correct | 0.076 s | 0 | 0 |

What these show, and what to fix next:

- **LRU thrashes on layer sweeps.** Every access missed: a cyclic scan over
  more items than fit is LRU's worst case. A model's layer order is
  predictable, so the workload should be able to tell the manager what comes
  next. *Done, see below.*
- **Spilling re-copies unchanged weights.** Weights are read-only, yet each
  eviction copied them back to host RAM (2816 MiB of the traffic). Keeping a
  clean host copy for immutable tensors would make eviction just a free.
  *Done, see below.*
- **Migration is synchronous and goes through pageable memory.** Pinned host
  buffers and a separate copy stream let reloads overlap compute. *Done, see
  below.*
- **Pressure fires on every re-crossing** (45 times here). It needs
  hysteresis or rate limiting before it is useful to an application. *Done,
  see below.*

## Lookahead eviction

`Policy::EvictLookahead` plus `Manager::expect_accesses(&ids)` lets the
workload declare its upcoming access order. Within a hint rank, the manager
evicts tensors with no declared use first, then the one needed farthest in the
future (Belady's rule, optimal for miss count). Each `ensure_resident` consumes
the plan up to that tensor, so skipping accesses doesn't leave stale entries.

Same benchmark (RTX 5080 Laptop, WSL2, 2026-10-29):

| Mode | Misses | Time | Bytes moved |
|---|---|---|---|
| spill, LRU | 36 / 36 | 1.59 s | 5120 MiB |
| spill, lookahead | 27 / 36 | 1.21 s | 3968 MiB |
| rebuild, LRU | 36 rebuilt | 0.056 s | 0 |
| rebuild, lookahead | 27 rebuilt | 0.057 s | 0 |

27 is the floor for 12 layers in 4 slots: 3 layers stay resident and the other
9 rotate through the fourth slot. Further gains have to come from cheaper
misses, not fewer: skipping write-back of clean weights (next item) and
overlapping reloads with compute. Prefetching only pays off once copies are
asynchronous.

## Clean host copies

A spilled tensor that is reloaded keeps its host copy. As long as nothing
writes to it, the next eviction just frees the device memory. The only way to
write is `Manager::tensor_mut`, which drops the clean copy, so the next
eviction copies the tensor back. `Stats::clean_evictions` counts the
evictions that skipped the copy, and `Stats::host_bytes` reports all host RAM
held, which now includes copies of resident tensors.

Same benchmark (RTX 5080 Laptop, WSL2, 2026-11-01):

| Mode | Time | To host | To device | Bytes moved | Host RAM held |
|---|---|---|---|---|---|
| spill, LRU | 0.80 s (was 1.59) | 768 MiB | 2304 MiB | 3072 MiB (was 5120) | 768 MiB |
| spill, lookahead | 0.61 s (was 1.21) | 704 MiB | 1728 MiB | 2432 MiB (was 3968) | 704 MiB |

Each layer now goes to the host once, the first time it is evicted. The rest
of the traffic is reloads, which only asynchronous copies can hide. The cost
is host RAM: clean copies stay until the tensor is written to or
unregistered, or until the host limit (below) needs the room.

## Pinned host memory, a copy stream, and prefetch

Spilled contents now live in page-locked host memory, and every migration
runs on a CUDA stream that belongs to the manager, apart from the streams the
kernels use. That gives two things:

- Copies are faster, because the driver transfers straight to and from the
  buffer instead of staging through its own.
- A reload can be started without waiting for it. `Manager::prefetch(&ids)`
  submits the copies and returns; a later `ensure_resident` waits only for
  what is left. With `Config::prefetch_depth = n`, each `ensure_resident`
  starts reloading the next `n` tensors declared with `expect_accesses`.

A prefetch makes room like any reload, but it never evicts the arguments of
the last `ensure_resident` (they are in use), and an automatic prefetch never
evicts a tensor that is declared to be used sooner than the one it fetches. A
tensor being reloaded counts against the budget from the moment the copy
starts. If it is evicted before it is used, the copy is cancelled and the
host copy stays valid (`Stats::prefetches_cancelled`).

Same benchmark, previous commit against this one, both measured on the same
day (RTX 5080 Laptop, WSL2, 2026-11-12; times vary by about ±10% run to run):

| Mode | 3 epochs, before | 3 epochs, now | 30 epochs, before | 30 epochs, now |
|---|---|---|---|---|
| spill, LRU | 0.67 s | 0.41 s | 3.05 s | 1.45 s |
| spill, lookahead | 0.56 s | 0.45 s | 2.30 s | 1.15 s |
| fits in budget | — | 0.07 s | — | 0.17 s |

A 64 MiB reload now takes about 2.4 ms. What is left in the short run is
mostly page-locking the host buffers. It happens once per layer, the first
time it is spilled, and does not recur, which is why the 30-epoch run gains
more. (This section first put that cost at 29 ms per 64 MiB buffer, about
320 ms per run. Timed directly it is about 18 ms per buffer and 0.2 s per
run; see "Host memory pool" below.)

Prefetch only pays when there is compute to overlap with. One pass of the add
kernel takes about 0.3 ms per layer, far less than the copy, so `--work N`
runs it N times per layer (30 epochs, lookahead):

| Work per layer | Fits in budget | No prefetch | `--prefetch 1` | Overhead hidden |
|---|---|---|---|---|
| 1 kernel (~0.3 ms) | 0.17 s | 1.15 s | 1.10 s | none |
| 8 kernels (~2.7 ms) | 0.97 s | 1.87 s | 1.38 s | about half |
| 32 kernels (~10 ms) | 3.67 s | 4.53 s | 3.99 s | about 60% |

All of these runs still include about 0.2 s of one-time page-locking, which
is part of the 0.32 s that remains with 32 kernels per layer. Prefetching reloads slightly more (10 layers
per epoch instead of 9, because one of the four slots holds the incoming
layer). `--prefetch 2` measured the same as 1: copies on one stream run one
after another.

## Pressure hysteresis

The pressure callback fires when residency rises above the soft limit, then
stays quiet until residency has fallen to `Config::pressure_rearm_bytes`
(60% of the budget by default) and risen again. The benchmark, which
oscillates between three and four resident layers, now reports 1 pressure
event instead of 45.

## Host memory limit

`Config::host_limit_bytes` caps the host RAM held for spilled contents and
clean copies. When a spill would exceed it, the manager first gives up clean
copies of resident tensors (least recently used first) and reuses the freed
page-locked buffer for the spill. If none are left, the eviction fails with
the recoverable `TierError::HostBudgetExceeded` and the tensor stays on the
device.

With `--lookahead --host-limit-mib 576` the benchmark passes in 0.33 s, with
4 clean copies given up and 832 MiB copied to the host instead of 704: a
tensor without a clean copy has to be copied back when it is evicted. (An
earlier version of this section reported 29 clean copies and 2432 MiB. That
was measured before a freed buffer was reused for the next spill, and the
text was not updated when that changed.) 576 MiB
is the minimum here, the 512 MiB that cannot be on the device plus one layer,
because a victim is spilled before the incoming layer's host copy can be
released. With `--prefetch 1` added, the same limit passes in 0.31 s, with
576 MiB copied to the host and no clean copy given up.

## Host memory pool

Page-locked host memory now comes from a pool (`tiermem/src/host.rs`) instead
of one driver allocation per tensor. A block that is given back, because its
tensor was written to, unregistered, or lost its clean copy to the host
limit, serves a later spill without being locked again. The pool hands out
bytes, packed without padding, so tensors of any element type and size can
share it and the host limit counts exactly the bytes held.

`Config::host_alloc` chooses when the memory is locked:

- `HostAlloc::Lazy` (the default) locks a block the first time a spill, or a
  tensor registered from host memory, finds no free one of its size, as
  before. Each block is locked on its own, so blocks of different sizes never
  leave unusable gaps; an unused block of another size is unlocked when the
  host limit needs its room.
- `HostAlloc::Eager` locks one arena of `Config::host_limit_bytes` when the
  first spillable tensor is registered, and never grows it. If its free space
  ends up in pieces too small for a spill, the blocks are moved together.

In both modes a spill fails with `HostBudgetExceeded` only when the bytes
held plus the bytes asked for exceed the limit.

`Manager::release_host_memory()` gives memory back in lazy mode: it unlocks
every block that holds nothing (its tensor was unregistered, written to, or
lost its clean copy) and returns the bytes unlocked. A block that holds a
spilled tensor, a clean copy or a copy in flight is kept, and a later spill
locks a new block as usual. In eager mode it does nothing, since the arena is
locked once on purpose.

`Stats::pinned_bytes` and `Stats::pin_time` report what was locked and how
long it took. The benchmark now splits its time into setup (creating and
registering the layers), run (the epochs) and the final check, because
registering 12 layers under a 4-layer budget already spills 8 of them.

Same benchmark, previous commit against this one (RTX 5080 Laptop, WSL2,
2026-11-12; median of 5 processes after one warmup process, nothing else
excluded; the previous commit only reports a total):

| Mode | Total, before | Total, lazy | Total, eager | Run only, lazy | Run only, eager |
|---|---|---|---|---|---|
| spill, LRU, 3 epochs | 0.42 s | 0.42 s | 0.42 s | 0.20 s | 0.11 s |
| spill, lookahead, 3 epochs | 0.37 s | 0.37 s | 0.40 s | 0.15 s | 0.086 s |
| spill, LRU, 30 epochs | 1.41 s | 1.31 s | 1.38 s | 1.08 s | 1.00 s |
| spill, lookahead, 30 epochs | 1.08 s | 1.08 s | 1.09 s | 0.85 s | 0.77 s |

| One-time cost | Lazy | Eager |
|---|---|---|
| Memory page-locked | 704 MiB, in 11 blocks | 768 MiB, one arena |
| Time page-locking | 0.19 to 0.21 s | 0.21 to 0.27 s |
| Setup phase | 0.19 s | 0.27 to 0.34 s |

What this shows:

- **The total does not change.** Page-locking costs about 0.3 ms per MiB
  whether it is done in one call or eleven, so one arena is not cheaper than
  separate buffers. Eager allocation moves the cost; it does not remove it.
- **The run phase loses it.** With eager allocation nothing is locked after
  setup, and the 3-epoch run drops from 0.15 s to 0.086 s (lookahead) and
  from 0.20 s to 0.11 s (LRU). At 30 epochs the same 0.07 to 0.08 s is less
  than 10% of the run, which is inside the run-to-run variance, so no
  difference is claimed there.
- **Lazy allocation already paid most of it during setup** in this
  benchmark: only the 3 or 4 layers that are first spilled during the first
  epoch are locked inside the run.
- **The cost is smaller than this README said.** The 29 ms per 64 MiB buffer
  quoted earlier does not hold up when the allocation call is timed
  directly: the median is about 18 ms per buffer (0.2 s for 704 MiB), though
  single runs reached 0.35 s.

Under a host limit the arena behaves like lazy allocation:
`--lookahead --host-limit-mib 576` gives the same counters either way (4
clean copies given up, 832 MiB copied to the host) and the same total (0.35 s
lazy, 0.34 s eager).

## Asynchronous write-back and a copy stream per direction

Until now an eviction that had to copy a modified tensor back to the host
waited for the copy. Three changes:

- `Manager::write_back(&ids)` starts the copy and returns. The tensor stays
  resident, counts against the budget and can still be read. When the copy
  has finished the tensor has a clean host copy, so evicting it is only a
  free. A tensor whose copy is in flight cannot be reused until the copy
  finishes: evicting it, unregistering it or calling `tensor_mut` waits for
  what is left, and writing to it then discards the copy.
- Automatic prefetch (`Config::prefetch_depth`) no longer waits for a copy
  in either direction. It makes room only by evicting tensors that are free
  to evict (a clean host copy, or rebuilt), in the policy's order, and only
  if that makes enough room; otherwise it evicts nothing. It starts
  write-backs for the tensors the policy would evict next, so they are free
  by the time the following prefetch needs the room. An access that still
  finds no room evicts as before, waiting if it must.
- A copy made ahead of need (`write_back`, or the write-backs prefetch
  starts) only takes host memory nobody is using. Under a full host limit it
  does not start, rather than give up another tensor's clean copy. An
  eviction that needs host memory can take back the block of a write-back,
  finished or not.
- Copies to the device and copies to the host run on separate streams
  (`Config::copy_streams`, 2 by default; 1 restores the single stream).

The driver reports `asyncEngineCount = 1` for this GPU
(`tiermem::async_engine_count()`, printed by the benchmark): it runs one copy
at a time. So no claim is made that a reload and a write-back overlap each
other, and the measurements below agree: one stream or two makes no
difference here.

The read-only benchmark never writes back after the first spill, so
`--dirty` marks each layer as written after it is used. Run phase only,
30 epochs, lookahead, previous commit against this one (RTX 5080 Laptop,
WSL2, 2026-11-12; median of 5 processes after one warmup process, nothing
else excluded):

| Work per layer | Fits in budget | No prefetch, before | No prefetch, now | `--prefetch 1`, before | `--prefetch 1`, now | now, `--copy-streams 1` |
|---|---|---|---|---|---|---|
| 1 kernel (~0.3 ms) | 0.12 s | 1.41 s | 1.42 s | 1.50 s | 1.63 s | 1.66 s |
| 8 kernels (~2.7 ms) | 0.92 s | 2.26 s | 2.25 s | 1.86 s | 1.79 s | 1.74 s |
| 32 kernels (~10 ms) | 3.57 s | 4.95 s | 5.04 s | 4.53 s | 3.85 s | 4.01 s |

What this shows:

- **Write-back is hidden once a layer's compute is longer than its two
  copies.** A step moves one layer out and one in, about 5 ms together
  because the device runs them one after the other. With 32 kernels per
  layer (10 ms) both fit behind the compute: the run drops from 4.53 s to
  3.85 s, and what is left above the run that fits in the budget falls from
  0.96 s to 0.28 s.
- **With 8 kernels per layer nothing is gained** (1.86 s before, 1.79 s
  now, inside the variance). Before, a step cost its compute plus the copy
  out; now it costs the two copies, which no longer wait for the compute
  but take as long as compute plus one copy did.
- **With almost no compute, prefetching a written workload costs time**
  (1.63 s against 1.42 s without it, and it was 1.50 s before), because it
  reloads more. The layer being written back keeps its slot until its copy
  has finished, next to the slot for the incoming layer, which leaves one
  layer resident for long instead of three: 10.8 reloads per epoch instead
  of 8.8, and 41984 MiB moved instead of 34304. At 8 kernels per layer the
  write-backs fall behind the prefetches, a second outgoing layer is still
  being copied when room is needed, and every access misses: 12 reloads per
  epoch and 46464 MiB. At 32 kernels it is 10.8 again. (This paragraph first
  gave the 8-kernel counters as the 1-kernel ones. The traces behind the
  correction are in issue #7.)
- **A second stream does not help on this device.** The differences between
  one and two streams (1.74 s and 1.79 s, 4.01 s and 3.85 s) are inside the
  variance, as one async engine predicts.
- Without prefetch nothing changes: an eviction forced by an access still
  waits for its copy.

The read-only benchmark, re-run the same way (run phase, 30 epochs,
lookahead; each cell is before / now):

| Work per layer | Fits in budget | No prefetch | `--prefetch 1` | `--prefetch 2` |
|---|---|---|---|---|
| 1 kernel | 0.12 s | 0.87 / 0.87 s | 0.85 / 0.84 s | 0.90 / 0.90 s |
| 8 kernels | 0.92 s | 1.72 / 1.69 s | 1.13 / 1.12 s | 1.15 / 1.16 s |
| 32 kernels | 3.74 s | 4.51 / 4.27 s | 3.84 / 3.90 s | 3.87 / 4.04 s |

Nothing moved, which is the expected result: read-only layers have no
write-backs to make asynchronous. `--prefetch 2` still matches
`--prefetch 1`. Two reloads share the stream for copies to the device, and
with one async engine a stream of their own would not help either; a depth
of 2 only reloads more (320 layers against 289 over the run). Measured on the
run phase alone, prefetching hides about 70% of the overhead at 8 and 32
kernels per layer; the "about half" and "about 60%" above were computed on
totals that included setup.

## Measuring

The benchmark now repeats itself. `--runs N` (default 5) does one warmup run
that is not reported, then N runs, each with a fresh manager, and prints the
median, minimum and maximum of the total, setup, run and page-locking times.
The counters and the trace are those of the last run. A workload that cannot
be admitted at all (`strict`) is reported once and not repeated.

```
time            0.367 s  (min 0.364, max 0.393)
  setup         0.181 s  (min 0.181, max 0.183)
  run           0.146 s  (min 0.145, max 0.172)
page-locking    0.192 s  (min 0.190, max 0.218)  for 704 MiB (as first spilled)
```

The tables above were measured by running the whole process six times and
dropping the first. The in-process medians agree with them (RTX 5080 Laptop,
WSL2, 2026-11-12; `spill --lookahead`, median of 5 after the warmup):

| | Processes | `--runs 5` |
|---|---|---|
| 3 epochs, total | 0.372 s | 0.367 s |
| 3 epochs, run | 0.148 s | 0.146 s |
| 3 epochs, run, `--host-alloc eager` | 0.086 s | 0.089 s |
| 30 epochs, run | 0.853 s | 0.871 s |
| 30 epochs, run, `--host-alloc eager` | 0.769 s | 0.788 s |

Each run page-locks its host memory again, so the one-time costs are still
in every run, reported on their own lines.

**The copies themselves are close to the link's limit.** Taken from the trace
of a 30-epoch run (`--lookahead --host-alloc eager --trace`), a 64 MiB
reload takes 2.46 ms (264 reloads, 10th to 90th percentile 2.44 to 2.50 ms),
which is 27 GB/s, and a 64 MiB copy back to the host takes 2.51 ms (272 of
them with `--dirty`). `nvidia-smi` reports the GPU's link as PCIe 5.0 x8,
which carries 31.5 GB/s before protocol overhead. So there is at most about
15% left to gain from faster copies. What remains has to come from avoiding
copies (fewer misses, clean copies) or hiding them behind compute (prefetch,
write-back).

## One manager for every element type

`Manager` used to be generic over one element type, so a model whose files
hold BF16, F32, F64, I64 and U8 tensors could not share one budget. Now
`register`, `tensor`, `tensor_mut` and `unregister` take the element type as
a parameter, and `Manager::dtype(id)` and `Manager::shape(id)` report what a
tensor is, wherever its contents are. Sizes, the budget, the host limit and
every `Stats` field are in bytes, so a `[1024]` BF16 tensor counts 2048 bytes
and a `[1024]` F64 tensor 8192, and they evict each other like any other
tensors. Copies between the device and host memory move bytes and need no
element type.

For read-only `f32` layers under `spill --lookahead`, which is what was
measured, this changed nothing. The previous commit and this one were run
alternately, 3 rounds of each command (each run `--runs 5` in one process
after its own warmup), because the benchmark varies between sessions and
between cases (issue #12). RTX 5080 Laptop, WSL2, 2026-11-16. Each cell is
the range of the three per-round medians.

| Command | Time, before | Time, after | Run, before | Run, after |
|---|---|---|---|---|
| `spill --lookahead` | 0.367 to 0.374 s | 0.359 to 0.386 s | 0.144 to 0.148 s | 0.142 to 0.155 s |
| `... --epochs 30` | 1.055 to 1.071 s | 1.049 to 1.102 s | 0.838 to 0.848 s | 0.835 to 0.865 s |
| `... --epochs 30 --prefetch 1 --work 8` | 1.309 to 1.367 s | 1.290 to 1.360 s | 1.083 to 1.147 s | 1.065 to 1.136 s |

What this shows:

- **Nothing changed in these three commands.** The before and after ranges
  overlap in every cell.
- **Their counters are identical in all nine pairs**: evictions, clean
  evictions, reloads, prefetches, bytes moved, peak resident and pressure
  events (for example 35 evictions, 27 reloads and 2432 MiB moved for the
  first command). In these runs the change did not alter what the manager
  decides, only how it stores the tensors.
- **Not benchmarked:** copying a modified tensor back (`--dirty`), `rebuild`
  mode, a host limit, eager allocation and the LRU policy all go through code
  that changed. The tests check that they still give the right contents and
  counters; their speed was not measured.
- A mistake that the compiler no longer catches: with `Manager<f32>` gone,
  a bare float literal registers an `f64` tensor. Five arrays of literals in
  the tests did that, and eight tests failed with `WrongDType` because of
  them, before the literals were given a type.

## Registering from host memory

`Manager::register_host(&data, &shape, hint)` registers a tensor whose
contents are in host memory, such as weights read from a file, without
putting it on the device first. It starts spilled, and the first
`ensure_resident` or prefetch copies it to the device. `data` is copied once
into a page-locked block and can be dropped when the call returns. The block
counts against the host limit: clean copies are given up to make room, and if
that is not enough the call returns `HostBudgetExceeded` and registers
nothing. The device budget is not checked at registration, so a tensor larger
than the budget fails when it is first made resident. Empty data, more than
`i32::MAX` elements, or a shape that does not hold exactly `data.len()`
elements is `InvalidArgument`.

`--register host` makes the benchmark hand its layers to the manager this
way. The default, `--register device`, creates each layer on the device and
registers it there, which spills 8 of the 12 before the run starts.

```sh
cargo run --release -p tiermem --example overbudget -- spill --lookahead
cargo run --release -p tiermem --example overbudget -- spill --lookahead --register host
# both again with --epochs 30, and with --host-alloc eager --host-limit-mib 768
```

RTX 5080 Laptop, WSL2, 2026-11-29, `spill --lookahead`. Each command was one
process: a warmup run that is not reported, then 5 runs. Times are the median,
with the minimum and maximum. Building the host vectors for `--register host`
is excluded (it happens before the setup timer starts), while the device rows
create their layers inside setup. Each pair ran device first, then host, and
was not alternated.

| Case | Registered from | Setup | Run | Total |
|---|---|---|---|---|
| 3 epochs, lazy | device | 0.173 s (0.167 to 0.183) | 0.143 s (0.139 to 0.180) | 0.361 s (0.346 to 0.394) |
| 3 epochs, lazy | host | 0.245 s (0.241 to 0.293) | 0.079 s (0.079 to 0.083) | 0.371 s (0.357 to 0.419) |
| 3 epochs, eager | device | 0.255 s (0.252 to 0.258) | 0.085 s (0.084 to 0.093) | 0.379 s (0.374 to 0.393) |
| 3 epochs, eager | host | 0.250 s (0.238 to 0.283) | 0.081 s (0.080 to 0.084) | 0.375 s (0.358 to 0.405) |
| 30 epochs, lazy | device | 0.176 s (0.171 to 0.302) | 0.864 s (0.838 to 0.882) | 1.075 s (1.049 to 1.223) |
| 30 epochs, lazy | host | 0.251 s (0.241 to 0.285) | 0.757 s (0.752 to 0.764) | 1.049 s (1.038 to 1.096) |

Counters of the last run of each. Peak residency was 256 MiB in all six.

| Case | Registered from | Page-locked | To host | To device | Evictions (clean) | Reloads |
|---|---|---|---|---|---|---|
| 3 epochs, lazy | device | 704 MiB | 704 MiB | 1728 MiB | 35 (24) | 27 |
| 3 epochs, lazy | host | 768 MiB | 0 | 1792 MiB | 24 (24) | 28 |
| 3 epochs, eager | device | 768 MiB | 704 MiB | 1728 MiB | 35 (24) | 27 |
| 3 epochs, eager | host | 768 MiB | 0 | 1792 MiB | 24 (24) | 28 |
| 30 epochs, lazy | device | 768 MiB | 768 MiB | 16896 MiB | 272 (260) | 264 |
| 30 epochs, lazy | host | 768 MiB | 0 | 16896 MiB | 260 (260) | 264 |

What this shows:

- **The total does not change.** All three pairs are within 10% of each
  other. In lazy mode what changes is where the time goes.
- **Nothing is copied back to the host.** Registered from the host, a
  read-only layer already has its host copy, so every eviction is clean.
- **In lazy mode setup gets longer and the run shorter.** Setup locks a block
  for all 12 layers instead of the 8 that registering from the device spills,
  and goes from 0.17 to 0.25 s; four more 64 MiB blocks take about 0.07 s to
  lock (0.19 to 0.21 s of page-locking per 704 or 768 MiB in these runs). (In
  the 30-epoch pair the setup ranges overlap because one device run took
  0.30 s.) Registered from the device, the run still has 3 layers (4 in 30
  epochs) to spill for the first time, each needing a new block and a copy
  out. Without that, the 3-epoch run drops from 0.143 to 0.079 s. At 30
  epochs the drop, 0.864 to 0.757 s, is 12%, only just outside the variance.
- **In eager mode no time changes measurably.** The arena is locked in setup
  either way, setup takes the same (0.255 against 0.250 s), and the 3 copies
  out that remain in the device run are inside the variance (0.085 against
  0.081 s). The counters still change: nothing is copied to the host,
  evictions fall from 35 to 24 and reloads rise from 27 to 28.
- **Starting with nothing on the device costs one more reload in 3 epochs**
  (28 against 27) and none in 30.
- **Registering from the host locks memory for every layer at once.** In lazy
  mode, registering from the device locks only for the layers it has spilled:
  704 MiB after 3 epochs, where one layer never leaves the device, and all
  768 MiB after 30.

## Cost-aware eviction for accesses

`Config::free_victim_slack` (default 0) applies to `Policy::EvictLookahead`.
When an access needs room and the tensor the policy would evict first needs a
copy to the host, the manager evicts instead the first tensor in the policy's
order that is free to evict (it has a host copy or can be rebuilt), has the
same hint rank, and is needed at most `free_victim_slack` positions sooner. A
tensor with no declared use is traded only for another with none.
`Stats::free_victims_chosen` counts these evictions. Automatic prefetch is not
affected: it only evicts tensors that are free to evict anyway. Issue #7
describes the case it is for: with `--dirty --prefetch 1`, an access falls
back to evicting the layer it has just written and waits for its copy.

```sh
cargo run --release -p tiermem --example overbudget -- \
  spill --lookahead --dirty --epochs 30 --prefetch 1 --work 8 --free-victim-slack 2
```

RTX 5080 Laptop, WSL2, 2026-12-03, `spill --lookahead --dirty --epochs 30
--prefetch 1`, 12 x 64 MiB layers in a 256 MiB budget. Each command was one
process: a warmup run that is not reported, then 5 runs. There were three
rounds, each running slack 0, 1 and 2 in turn at each work level, so that the
slack values alternate (issue #12). Run is the run phase: the range of the
three per-round medians. The counters are from the last run of each command;
where they differ between rounds the range is given.

| Kernels per layer | Slack | Run | Reloads per epoch | Free victims | Moved |
|---|---|---|---|---|---|
| 1 | 0 | 1.645 to 1.693 s | 10.8 | 0 | 41984 MiB |
| 1 | 1 | 1.634 to 1.704 s | 10.8 | 0 | 41984 MiB |
| 1 | 2 | 1.674 to 1.707 s | 10.8 | 0 | 41984 MiB |
| 8 | 0 | 1.790 to 1.843 s | 12.0 | 0 | 46464 MiB |
| 8 | 1 | 1.811 to 1.836 s | 12.0 (11.9 in round 3) | 0 (3 in round 3) | 46080 to 46464 MiB |
| 8 | 2 | 1.671 to 1.773 s | 10.6 to 10.8 | 138 to 158 | 41344 to 41984 MiB |

What this shows:

- **Slack 0 is unchanged.** Its counters are identical in all three rounds
  at both work levels, as the default should be.
- **At 1 kernel per layer the slack never applies.** No access found a layer
  within 2 positions that was free to evict: free victims is 0 in all six
  runs with a slack, and every counter matches slack 0. 114 of the 332
  evictions still copy to the host at eviction.
- **At 8 kernels a slack of 2 moves less, but is not measurably faster.**
  Reloads fall from 12.0 to 10.6 to 10.8 per epoch, the bytes moved by about
  10%, and prefetches from 348 to 150 to 176. The fewer reloads were not
  expected: a nearer victim is needed again sooner, so it could have cost
  reloads instead. No trace was taken, so why is not confirmed. 10.8 is
  also the count at 1 kernel, and issue #7 traced 12.0 to write-backs
  falling behind the prefetches. The per-round run medians do not overlap
  (1.671 to 1.773 s against 1.790 to 1.843 s), but the medians of them,
  1.705 and 1.800 s, differ by 5%, below the 10% run-to-run variance, and
  one slack-2 run reached 1.820 s. It is not claimed as a speedup.
- **A slack of 1 is too small here.** It chose a free victim 3 times in the
  three counted runs (90 epochs), and its times are inside slack 0's range.

The default stays 0.

## Estimating an access plan

`Manager::estimate(&declared, &calls)` says what
`clear_expected`, `expect_accesses(&declared)` and one `ensure_resident` per
entry of `calls` would cost from the manager's present state, without moving or
changing anything. It runs the manager's own eviction and prefetch code on a
copy of its bookkeeping, so there is no second version of the policy. The result
holds a `Stats` (evictions, reloads, rebuilds, bytes each way, the peak
residency of the plan, and the other counters), the call that would fail with
`BudgetExceeded` or `HostBudgetExceeded` if one would, and a flag, `exact`.

- **`exact` is not always true.** A decision can depend on whether an
  asynchronous copy has finished, which no estimate knows. When one does,
  `exact` is false and the numbers rest on an assumption (write-backs finished,
  prefetches still in flight); they are not bounds. With `prefetch_depth` 0 and
  no `write_back` outstanding it is true.
- **The time figure is not a latency.** `Estimate::copy_engine_busy_time` is
  how long the copy engine would be busy, from rates the caller gives or
  `Manager::copy_rates` measured. Kernels running meanwhile can hide it.

`tiermem/tests/estimate.rs` compares estimates with real runs, counter by
counter. ARC's trunk pass (the order `arcmodel::trunk_with` declares, copied
into a throwaway program; embedding rows read on the host; 64 tokens) was also
estimated and then run at 240 and 120 MiB with LRU, lookahead, and lookahead
with `prefetch_depth` 14 and 28: all 48 estimates were exact and equal to the
run on every counter.

Median time of one `estimate` of that pass, in microseconds (the first of two
runs with 581 tensors; the second gave up to 913):

| Budget (MiB) | Tensors registered | LRU | lookahead | prefetch 14 | prefetch 28 |
|---|---|---|---|---|---|
| 240 | 581 (all that `arc::load` registers) | 881 | 645 | 478 | 532 |
| 120 | 581 | 719 | 632 | 439 | 490 |
| 240 | 161 (the trunk's) | 768 | 491 | 335 | 378 |
| 120 | 161 | 545 | 489 | 308 | 358 |

What this shows: the counts for a trunk pass can be had before it runs, for under
a millisecond of CPU time (2001 calls each, release build, Core Ultra 9 275HX
under WSL2). Most of that is the decision code: an estimate of an empty plan,
which only copies the bookkeeping, took 101 to 125 us with 581 tensors and 30 to
36 us with 161. No routing decision is built on it yet.

## Loading safetensors files

`weights::load_file(&mut manager, path, &hint)` registers every tensor of a
safetensors file with `register_host`, in file order, with the hint that
`hint(name)` returns. Nothing goes to the device. The header is read and
checked with the `safetensors` crate (offsets contiguous, each shape matching
its bytes, the file exactly as long as the header says), and then each tensor
is read on its own and dropped once registered, so the extra host memory is
about twice the largest tensor. BF16, F32, F64, I64 and U8 are supported; any
other element type is refused before anything is registered. A tensor with no
elements is listed with no id, since the manager cannot hold it. If a tensor
fails part way, the ones that call registered are unregistered again and, in
lazy mode, the host memory they held is unlocked (`release_host_memory`).
`weights::load_file_as` does the same and also takes the type to load each
tensor as. The one change it makes is F32 to BF16, rounding to nearest with
ties to even (subnormals kept, a NaN stays a NaN); any other is refused before
anything is registered.

`weights::arc::load` loads ARC 1.0's three files (`model.safetensors` and the
question head's `upper.safetensors` and `pointer.safetensors`, release
`20261111`). It keeps the shared lower layers 0 to 11, the final norm and the
signal heads `Hot`, and everything else `Evictable`, including the 485 MiB
embedding table, of which a request reads only a few rows. `layer(i)` gives
the ids of decoder layer `i`, from either file.

The upper layers, 12 to 23, are stored in F32 and loaded in BF16. Rayline's
public plugin casts them too, each tensor to the base model's type
(`rayline-ai/vllm-arc` at `a7128a1`, `vllm_arc/eq/addon.py`). Their
`linear_attn.A_log` and `linear_attn.norm.weight` stay F32 (18 tensors, 5,184
bytes), the two kinds `model.safetensors` holds in F32 in the lower layers; the
pointer stays F32 too. This halves `upper` from 996,224,640 to 498,114,912
bytes. In the reference, over 12 question rows, the rounding moved no
probability by more than 0.001019 and changed no top option
([docs/design/arc-forward.md](docs/design/arc-forward.md), "The question
head"). That is a measurement of the Python reference, not of this code; how
the Rust code compares with it is in "The question head" below.

The check is an ignored test that reads the real files (downloaded and
sha256-checked as in [docs/design/arc-weights.md](docs/design/arc-weights.md)):

```sh
ARC_DIR=$HOME/models/arc-1.0-20261111 \
  cargo test --release -p weights --test arc -- --ignored --nocapture
```

It loads the three files into a manager with a 768 MiB budget
(`Policy::EvictLru`, lazy page-locking, no host limit), then makes each group
resident in turn and compares every registered tensor with the file, byte for
byte (a rounded one with the file's values, rounded in the test by integer
arithmetic): the embedding, layers 0 to 11, the final norm, the 21 signal-head
tensors, layers 12 to 23, the pointer, then the vision tower and the two
routing heads. RTX 5080 Laptop, WSL2, 2026-12-20, commit `90718ab`. These are
counts, not times: loading is not timed.

| | `model` | `upper` | `pointer` | All |
|---|---|---|---|---|
| Tensors | 421 | 159 | 3 | 583 |
| Registered | 419 | 159 | 3 | 581 |
| Bytes in the files' tensors | 1,292,575,776 | 996,224,640 | 2,097,156 | 2,290,897,572 |
| Bytes held on the host | 1,292,575,776 | 498,114,912 | 2,097,156 | 1,792,787,844 |
| `Hot` tensors (bytes) | 181 (501,321,656) | 0 | 0 | 181 (501,321,656) |

| Counter after the walk | Value |
|---|---|
| Budget | 805,306,368 bytes (768 MiB, 45% of the 1710 MiB registered) |
| Peak resident | 805,086,200 bytes |
| Page-locked | 1,792,787,844 bytes |
| Evictions (clean) | 153 (153) |
| Reloads | 581 |
| Bytes to device | 1,792,787,844 |
| Bytes to host | 0 |
| `Hot` tensors resident at the end | 181 of 181 |

What this shows:

- **Every byte comes back.** All 581 registered tensors, in all five element
  types and including the rank-0 `log_scale`, are identical after a trip to
  the device to the file, or to its values rounded to BF16. The two tensors
  not registered are `stage_one.ens_draws` and `stage_one.ens_owner`, which
  have no elements.
- **Loading puts nothing on the device.** After loading, resident bytes are
  0 and the bytes held on the host equal the data as loaded (the three files'
  data, less what rounding saves in `upper`). In lazy mode they are
  page-locked as they are registered, so page-locked bytes equal them too.
- **The `Hot` set stays.** The lower layers, final norm and signal heads,
  478 MiB, were resident at the end of the walk, and the embedding table was
  not: the 153 evictions made room among the `Evictable` tensors.
- **Nothing is copied back.** Every tensor was registered from the host, so
  each eviction reused its host copy, and each tensor was copied to the device
  once (the walk visits each group once).

## Tile kernels

`tilekernels` holds kernels written in cuTile Rust, each tested against a
single-threaded CPU loop in `f64` (`tilekernels/src/reference.rs`). The
design, and the order they are built in, is in
[docs/design/kernels.md](docs/design/kernels.md). The four kernels it was designed with are there: softmax, RMSNorm,
embedding gather and a linear layer. The linear layer and gather also run on
tensors the manager holds under a budget too small for all of them
([`tiermem/tests/kernels.rs`](tiermem/tests/kernels.rs)).

### Softmax

`tilekernels::softmax(&x)` normalizes each row of a `[rows, cols]` tensor.
BF16 and F32 input give F32 output; F64 gives F64. One tile spans a whole
row, its width rounded up to a power of two with the padding masked out, and
up to 16 rows share a tile while it stays within 4096 elements. The tests
hold every element to within 1e-6 of the reference for F32 output and 1e-14
for F64.

```sh
cargo run --release -p tilekernels --example kernelbench -- softmax
cargo run --release -p tilekernels --example kernelbench -- softmax --first-call
```

The first command measures latency per call. RTX 5080 Laptop, WSL2,
2026-11-14. Latency and CPU are medians of 5 measurements after a warmup
call, with min to max in brackets. A measurement is the average of 20 calls.
Latency is end to end for one `softmax_into` call: the argument checks, the
kernel cache lookup, the launch, and waiting for the stream. It is not the
kernel's own time. The second command measures the first call of each case,
which includes compiling the kernel, in 5 separate processes (median, min to
max). A kernel for another case is compiled first in each process, so
cutile's one-time check of the toolchain is not counted.

| Case | Tile | First call | Latency per call | CPU reference |
|---|---|---|---|---|
| F32, 4096 × 1024 | 4 × 1024 | 0.22 s (0.22 to 0.22) | 0.106 ms (0.105 to 0.112) | 22.0 ms (21.7 to 22.4) |
| F32, 16 × 32768 | 1 × 32768 | 0.80 s (0.79 to 0.82) | 0.069 ms (0.066 to 0.075) | 1.8 ms (1.7 to 2.1) |
| BF16 in, 4096 × 1024 | 4 × 1024 | 0.20 s (0.20 to 0.20) | 0.081 ms (0.078 to 0.089) | 21.8 ms (21.5 to 22.0) |

What this shows:

- **The latency barely follows the size.** 16 × 32768 has an eighth of the
  elements of 4096 × 1024 and takes 0.069 ms against 0.106 ms, a third
  less, not an eighth. So most of the 0.07 to 0.1 ms is what any call costs,
  not the kernel's work, and this column cannot say how fast the kernel
  itself is.
- **BF16 against F32 is not claimed.** In this run BF16 input is 24% lower
  (0.081 against 0.106 ms), which would fit it reading half the bytes. But
  cases are not comparable with each other to better than about 35% (see
  Limitations and issue #12), and a run on 2026-11-13 gave 0.084 and
  0.086 ms, no difference, while the F32 figure itself moved from 0.086 to
  0.106 ms between the two runs.
- **Against the CPU loop**, a call is about 200 times faster at
  4096 × 1024 and about 26 times at 16 × 32768. The CPU loop is a naive
  single-threaded baseline in `f64`, not an optimized library, so the ratios
  show the kernel is worth having, not how fast softmax can be.
- **The first call is the compile**: 0.20 to 0.22 s for a 4096-element tile
  and 0.80 s for a 32,768-element one, steady from process to process (the
  ranges are 0.01 to 0.03 s wide).

### RMSNorm

`tilekernels::rmsnorm(&x, &gain, eps)` computes
`x / sqrt(mean(x²) + eps) * gain` along each row of a `[rows, d]` tensor,
with `gain` of length `d`. Element types and tiles are as for softmax. The
tests hold every element to within `1e-6 + 1e-5 × |reference|` for F32
output and `1e-12 + 1e-12 × |reference|` for F64; the worst element in any
test reached 1.6% of its limit.

```sh
cargo run --release -p tilekernels --example kernelbench -- rmsnorm
cargo run --release -p tilekernels --example kernelbench -- rmsnorm --first-call
```

RTX 5080 Laptop, WSL2, 2026-11-14, `eps = 1e-6`, measured as for softmax.

| Case | Tile | First call | Latency per call | CPU reference |
|---|---|---|---|---|
| F32, 4096 × 1024 | 4 × 1024 | 0.21 s (0.21 to 0.22) | 0.098 ms (0.083 to 0.103) | 12.6 ms (11.9 to 14.2) |
| BF16 in, 4096 × 1024 | 4 × 1024 | 0.19 s (0.19 to 0.19) | 0.057 ms (0.046 to 0.069) | 12.7 ms (12.6 to 12.9) |
| F32, 4096 × 1000 | 4 × 1024 | 0.21 s (0.21 to 0.21) | 0.064 ms (0.058 to 0.066) | 6.2 ms (4.7 to 9.5) |

What this shows:

- **The cases cannot be compared with each other.** F32 4096 × 1000 runs
  the same tile as F32 4096 × 1024 on 2% fewer elements, yet its latency is
  35% lower, and its CPU reference took half the time on the same 2% less
  work. That is the machine changing between cases, not the code. The BF16
  case being 42% lower than F32 4096 × 1024 is only a little beyond that
  35%, and the softmax runs above disagreed with each other about BF16 too,
  so it is not claimed either.
- **Against the CPU loop**, a call is about 100 to 220 times faster. As for
  softmax, the CPU loop is a naive single-threaded baseline in `f64`, so
  this shows the kernel is worth having, not how fast RMSNorm can be.
- **The first call is the compile**: 0.19 to 0.21 s, steady from process to
  process, about what the softmax kernels with a 4096-element tile take.

### Embedding gather

`tilekernels::gather(&table, &ids)` returns the rows of a `[v, d]` table
picked by a vector of `i32` ids, for any element type. A block copies up to
16 ids by up to 256 columns. An id outside `0..v` gives a row of zeros: the
ids are on the device, and checking them would cost a copy back. The tests
compare every element bit for bit for BF16, F32, F64, I64 and U8, including
ids just outside the table and as far out as `i32::MIN` and `i32::MAX`.

```sh
cargo run --release -p tilekernels --example kernelbench -- gather
cargo run --release -p tilekernels --example kernelbench -- gather --first-call
```

RTX 5080 Laptop, WSL2, 2026-11-14, measured as for softmax. Each case
gathers 4096 ids, `(i × 7919) mod 65536`, from a 65536 × 1024 table (256 MiB
in F32).

| Case | Tile | First call | Latency per call | CPU reference |
|---|---|---|---|---|
| F32 | 16 × 256 | 0.16 s (0.16 to 0.16) | 0.041 ms (0.039 to 0.056) | 1.9 ms (1.3 to 7.6) |
| BF16 | 16 × 256 | 0.16 s (0.16 to 0.16) | 0.077 ms (0.064 to 0.100) | 0.5 ms (0.4 to 1.0) |

What this shows:

- **This is a warm gather.** Every call reads the same 4096 rows (16 MiB in
  F32) and writes the same 16 MiB of output, so after the first call they may
  come from the GPU's L2 cache. The latency says what a repeated gather of
  the same rows costs, not what a gather that reads the table from memory
  costs. Not measured: a gather with different ids on every call.
- **BF16 against F32 is not claimed.** BF16 moves half the bytes and measured
  higher (0.077 against 0.041 ms), with a wide spread; the cases are not
  comparable with each other to better than about 35% (issue #12).
- **The CPU reference is a plain row copy**, not a computation. It also
  allocates the output on every call, and its spread is wide (1.3 to 7.6 ms
  for F32). The ratio to it (about 46 times for F32, 6 for BF16) says little.
- **The first call is the compile**: 0.16 s, the same in every process, a
  little less than softmax and RMSNorm with their 4096-element tiles.

### Linear

`tilekernels::linear(&x, &w, bias)` computes `x @ wᵀ + bias` for `x` of
`[m, k]` and `w` of `[n, k]`, one row per output as weight files store it,
so no transposed copy is made. BF16 and F32 input give F32 output, F64 gives
F64. Each block computes a `bm × bn` output tile with cuTile's `mma`
operation, stepping `bk` along `k`. The tests hold each element to within
`16 × unit roundoff × Σ|terms|` of the reference; the worst F32 element
reached 16% of that, BF16 9%, and F64 was exact.

```sh
cargo run --release -p tilekernels --example kernelbench -- linear
cargo run --release -p tilekernels --example kernelbench -- linear --first-call
```

RTX 5080 Laptop, WSL2, 2026-11-14, with a bias, measured as for softmax.
The CPU reference was timed once per shape and is shared by the tiles of the
sweep. TFLOP/s counts `2 m k n` operations against the latency per call, so
it understates what the kernel alone does.

| Case | Tile | First call | Latency per call | TFLOP/s | CPU reference |
|---|---|---|---|---|---|
| F32, 256 × 1024 × 4096 | 64 × 64 × 32 (default) | 0.33 s (0.33 to 0.34) | 1.216 ms (1.180 to 1.232) | 1.8 | 937 ms (926 to 971) |
| F32, same | 16 × 16 × 16 | 0.19 s (0.19 to 0.19) | 2.497 ms (2.452 to 2.512) | 0.9 | (same) |
| F32, same | 32 × 32 × 32 | 0.24 s (0.23 to 0.24) | 1.257 ms (1.222 to 1.279) | 1.7 | (same) |
| F32, same | 64 × 64 × 64 | 0.65 s (0.64 to 0.65) | 2.312 ms (1.811 to 2.349) | 0.9 | (same) |
| BF16 in, 256 × 1024 × 4096 | 64 × 64 × 32 (default) | 0.25 s (0.25 to 0.27) | 0.082 ms (0.075 to 0.087) | 26 | 923 ms (915 to 931) |
| F32, 100 × 1000 × 3000 | 64 × 64 × 32 (default) | 0.33 s (0.32 to 0.34) | 0.548 ms (0.519 to 0.552) | 1.1 | 206 ms (193 to 212) |
| F32, 1 × 1024 × 4096 | 16 × 64 × 32 (default) | 0.24 s (0.24 to 0.24) | 0.150 ms (0.144 to 0.167) | 0.06 | 3.7 ms (3.4 to 3.9) |

What this shows:

- **The default tile stays.** 32 × 32 × 32 is 3% slower than 64 × 64 × 32,
  which is no difference. 16 × 16 × 16 and 64 × 64 × 64 take about twice as
  long, outside any variance seen so far.
- **BF16 input is about 15 times faster than F32** on the same shape
  (0.082 against 1.216 ms), far more than the noise between cases (issue
  #12). The F32 results are accurate to F32 rounding, well inside a
  tolerance that single-pass TF32 would fail by a factor of hundreds, so the
  F32 kernel is not taking BF16's fast path. Which instructions each one
  compiles to was not checked. BF16's 0.082 ms is close to the per-call cost
  seen for the other kernels, so its kernel time may be smaller still.
- **One input row is mostly overhead.** `m = 1` pads to a 16-row tile, and
  0.150 ms moves 16 MiB of F32 weight for 8 million operations.
- **The first call grows with the tile**: from 0.19 s at 16³ to 0.65 s at
  64 × 64 × 64, steady from process to process.
- **Against the CPU loop**, F32 is about 770 times faster and BF16 about
  11,000 times. The CPU loop is a naive single-threaded baseline in `f64`
  that also sums the magnitudes of the terms for the test tolerance, about
  twice the work a plain product needs, so these ratios are not a speed
  claim.

### Kernels for ARC's layers

These work on F32 activations, and read BF16 weights where ARC stores them in
BF16. Only `linear_bf16w` and `linear_bf16w_split` have been timed on their own
([log](docs/experiments/milestone-2.5-log.md)); ARC's layers use the second.

| Function | What it computes | Test limit per element |
|---|---|---|
| `linear_bf16w` | `x @ wᵀ + bias` with F32 `x` and BF16 `w` | `16 × 2⁻²⁴ × Σ\|terms\|` |
| `linear_bf16w_split` | the same from three BF16 products, so on the tensor cores | `16 × 2⁻²⁴ × Σ\|terms\|` |
| `rmsnorm_zero_centered` | RMSNorm whose gain is `1 + w` | `1e-6 + 1e-5 × \|reference\|` |
| `silu_mul`, `sigmoid_mul`, `add` | gates and residual connections | `1e-6 + 1e-5 × \|reference\|` |
| `take_blocks`, `rotate_pairs` | splitting heads; rotary positions | `1e-5 + 1e-5 × \|reference\|` |
| `grouped_causal_attention` | causal attention with several query heads per key-value head | `1e-5 + 1e-5 × \|reference\|` |
| `causal_conv_silu` | causal depthwise convolution over the tokens, then SiLU | `1e-5 + 1e-5 × \|reference\|` |
| `sigmoid`, `delta_decay`, `gated_delta` | the gates and the recurrence of linear attention | `1e-5 + 1e-5 × \|reference\|` |

What this shows: each kernel agrees with a plain CPU loop in `f64` to within
F32 rounding, on sizes below, at and above a tile. It says nothing about how
fast they are.

`grouped_causal_attention`, `causal_conv_silu` and `gated_delta` take 1 to 512
tokens. Their tiles stay at most 64 tokens long, the longest that has been
compiled and tested, so a longer sequence means more blocks or more loop
rounds, not a larger tile (see "Sequence lengths" in
[docs/design/kernels.md](docs/design/kernels.md)). Each of the three is tested
against its reference at 1, 16, 17, 63, 64, 65, 66, 67, 100, 128, 129, 321 and
512 tokens. **Attention's work grows with the square of the length**, since
each query reads every key before it; the convolution's and the delta rule's
grow in proportion to the length. That is how they are built, not a
measurement. Heads stop at 256 wide in attention and 128 in `gated_delta`, the
widest tiles tested.

## Running ARC 1.0's trunk

`arcmodel::trunk(&mut manager, &arc, &ids)` runs the part of ARC 1.0 that
every request goes through: the embedding rows of the token ids, decoder
layers 0 to 11 and the final norm. Layers 3, 7 and 11 use full attention and
the other nine linear attention (a gated delta rule). The weights are the
ones `weights::arc::load` registered; each layer is made resident as the pass
reaches it, and the order is given to the manager with `expect_accesses`.

The reference is the same model in `transformers` 5.26.0 with `torch` 2.15.0,
in F32 on the CPU, run on 23 fixed token ids by
[`tools/arc_reference.py`](tools/arc_reference.py), which saves every layer's
input, intermediates and output. For the longer checks it saves only the ids
and the final norm, at 321 tokens (the longest golden request) and 512 (the 23
ids repeated). It differs from stock `transformers` in one
thing: the rotary frequencies are Rayline's published table for ARC (YaRN over
pairs 16 to 24), not the 14 to 22 that `transformers` computes (see below).

```sh
uv run tools/arc_reference.py ~/models/arc-1.0-20261111 ~/models/arc-ref/trunk.safetensors
uv run tools/arc_reference.py --long ~/models/arc-goldens ~/models/arc-1.0-20261111 \
  ~/models/arc-ref/long.safetensors
ARC_DIR=$HOME/models/arc-1.0-20261111 ARC_REF=$HOME/models/arc-ref/trunk.safetensors \
ARC_LONG=$HOME/models/arc-ref/long.safetensors \
  cargo test --release -p arcmodel --test trunk -- --ignored --nocapture --test-threads=1
```

RTX 5080 Laptop, WSL2, 2026-12-20, commit `7775e38` (the raw output is in
[docs/benchmarks/reference/2026-12-20-trunk-tests-long-sequences.txt](docs/benchmarks/reference/2026-12-20-trunk-tests-long-sequences.txt)).
Each error is the largest absolute difference over the largest magnitude in
the reference tensor; each half and layer runs on the reference's own input.
The table gives the worst layer of each kind at 23 tokens; the raw output has all
twelve.

| Layers | Mixer half | MLP half | Whole layer |
|---|---|---|---|
| Linear attention (0–2, 4–6, 8–10) | 3.2e-7 | 4.3e-7 | 6.6e-7 |
| Full attention (3, 7, 11) | 5.9e-7 | 1.2e-6 | 1.3e-6 |

| Check | Result |
|---|---|
| Intermediates inside layers 0 and 3 | within 2.0e-6 |
| Embedding rows | bit for bit |
| 512 tokens (the 23, then repeats of them), first 23 rows against the 23-token reference | 9.3e-7 |
| Final norm at 321 tokens, every row | 3.3e-6 (1.5e-4 absolute) |
| Final norm at 512 tokens, every row | 3.2e-6 (1.4e-4 absolute) |
| Token ids through the final norm, chained (23 tokens) | 8.8e-7 (3.6e-5 absolute) |
| `trunk` against its layers run one by one, 65 tokens | bit for bit |
| 768 MiB budget against room for everything, 23 and 512 tokens | bit for bit, on two requests in a row |
| At 768 MiB, after both requests, the same at both lengths | 66 evictions (66 clean), 226 reloads, 1,717,979,264 bytes to the device, 0 to the host, peak resident 803,932,736 bytes |

What this shows:

- **The trunk computes what `transformers` computes with ARC's rotary
  frequencies**, for these inputs, to within F32 rounding. The limit was set
  at 1e-4 before the first run; the worst layer is more than 70 times under it,
  and the two long sequences 30 times. At 321 and 512 tokens only the final
  norm was compared, not each layer or intermediate.
- **Evicting does not change the answer.** At 768 MiB the embedding table
  and the lower layers do not fit together, so tensors are dropped and copied
  in again between and during requests, and the output has the same bits.
- **Nothing is copied back to the host**: the pass writes no weight, so every
  eviction reuses the copy made at registration.
- **It does not show speed.** Nothing in this section is timed; the trunk is timed under a budget in "ARC's trunk under a budget" below.

**The rotary range was wrong until 2026-12-15 (issue #30).** Until commit
`fd0814b` the trunk and its reference both computed YaRN's correction range as
`transformers` does, from 262144 positions: pairs 14 to 22. ARC was trained and
served with a positions factor of 4, which gives pairs 16 to 24
(`rayline-ai/vllm-arc` at `a7128a1`, `docs/vllm-internals.md` section 1, and its
table of the 32 inverse frequencies, which the formula now matches to within
one F32 step; a unit test holds it to 1.2e-7 relative). So until then the
trunk matched `transformers`, not ARC. Inverse frequencies 15 to 23 were off by
up to 43%. On the golden requests the trunk's output moved by 2.3e-5 of its
largest value at 23 tokens, 5.7e-5 at 61 and 4.6e-4 at 321 (a throwaway probe;
not in the repository).

What this does not show: that the new range is right. The public signal
goldens come from a BF16 engine and cannot tell the two ranges apart; the
evidence is Rayline's written statement and their table. What the tests do
show is that they notice the range: against the old 14-to-22 reference the new
code fails the rotary-table test (1.3e-5 against a limit of 2e-6) and the
full-attention step test (`q_rope`, 5.2e-4 against 1e-4), but not the chained
check, which moves by 1.8e-5 and stays under its limit. At 23 tokens only
those two tests see it. The 321-token check, added on 2026-12-19, sees it
too: with the old range it fails (4.6e-4 against 1e-4).

### The signal heads

`arcmodel::signals(&mut manager, &arc, &normed, row)` runs ARC's three signal
heads (`pii.payload` with 15 classes, `topic.domain` with 6, `topic.operation`
with 9) on one row of the trunk's output, normally the last token's, and gives
one probability per class. Each head standardizes the row with its stored mean
and scale, applies a 1024-to-256 linear layer, an activation, a 256-to-classes
linear layer and a Platt sigmoid. The matrix work runs in F32 on the device, the
Platt step on the host in F64. The result is probabilities only: what a server
does with them (thresholds, routing) is not here, and neither is turning a
request into token ids.

**The activation is inferred, not published.** Rayline's release holds the
heads' tensors but not the function between their two layers. ReLU is the
closest of 11 candidates to the 26 published results: largest difference 0.0254,
against 0.0319 for the next (a leaky ReLU with slope 0.01), 0.0909 for GELU and
0.1577 for SiLU. The whole table, and how it was made, is in
[docs/design/arc-forward.md](docs/design/arc-forward.md), "The signal heads'
activation". It is a fit, not a statement from Rayline.

```sh
uv run tools/arc_reference.py --signals ~/models/arc-goldens ~/models/arc-1.0-20261111 \
  ~/models/arc-ref/signals.safetensors
ARC_DIR=$HOME/models/arc-1.0-20261111 ARC_SIGNALS=$HOME/models/arc-ref/signals.safetensors \
  cargo test --release -p arcmodel --test signals -- --ignored --nocapture --test-threads=1
```

RTX 5080 Laptop, WSL2, 2026-12-20, commit `7775e38` (raw output in
[docs/benchmarks/reference/2026-12-20-signals-test-26-requests.txt](docs/benchmarks/reference/2026-12-20-signals-test-26-requests.txt)).
The test runs the trunk and the heads on all 26 published requests (23 to 274
tokens), starting from their token ids, and compares 780 probabilities:

| Check | Result | Limit |
|---|---|---|
| Trunk's last row against `transformers` | within 2.9e-6, relative | 1e-4 |
| Heads against the reference's own heads (F64, ReLU) | largest difference 3.5e-6 | 1e-4 |
| Heads against Rayline's published probabilities | largest 0.0254, mean 0.0012 | 0.04, 0.003 |
| Most likely class of each head against the published one | 78 of 78 | none |

What this shows:

- **The code computes the formula.** It agrees with the same formula in F64 on
  `transformers`' trunk output to 3.5e-6.
- **It stays close to Rayline's numbers.** The published probabilities come from
  a BF16 engine; in `tools/signal_activation.py`, the same heads in F32 and in
  BF16 differ from each other by 0.0256 at most (mean 0.0012), the same size as
  what is left against the published results (0.0254 and 0.0012). The limits
  against them were set from this fit, not from anything Rayline states.

What this does not show:

- **That ReLU is what Rayline uses.** It was chosen with the same published
  numbers the test compares to, so a good fit here is the inference agreeing
  with itself.
- **Speed.** Nothing here is timed.

### ARC's trunk under a budget (trunk only)

**Scope: the trunk alone, not the whole model.** `arcmodel/examples/trunkbench.rs`
times a request when the weights do not fit the budget. The embedding table
(485 MiB) moves whole, so there are two series. `trunk` runs `arcmodel::trunk`
(960 MiB of weights) at 1024 MiB (fits), 768 and 512. `layers` runs layers 0 to
11 alone (475 MiB) at 512 MiB (fits), 240 and 120. Each configuration is a new
manager: 3 untimed warmup requests, then 20 timed ones. Not timed: loading and
page-locking the weights, compiling the kernels, reading the output back.

```sh
export ARC_DIR=$HOME/models/arc-1.0-20261111
cargo run --release -p arcmodel --example trunkbench -- --series trunk
cargo run --release -p arcmodel --example trunkbench -- --series trunk --tokens 512
cargo run --release -p arcmodel --example trunkbench -- --series layers
```

RTX 5080 Laptop (driver 621.47), WSL2, 2026-12-24, commit `e636548`, run by the
user, the nine commands taking turns, with 2.4 to 3.0 GiB of the GPU in use by
other programs before each run. 3 processes per table at 64 tokens, except 2 for
`layers`; 2 at 512 tokens. Times are each process's median request, lowest to
highest; [the script](tools/trunkbench_tables.py) makes the tables from the raw
outputs. Nothing was copied to the host, so that column is left out. "Stall" is
the time per request spent waiting for copies (the `Reload` events). "Evicting"
and "Starting prefetches" are host time outside the stall. "Hidden" is
`(lookahead - prefetch) / (lookahead - fits)`, one figure per process; "none" is
below 10%.

Series `trunk`, 64 tokens:

| Budget (MiB) | Configuration | Median per request (ms), over the processes | Reloads | To device (MiB) | Prefetches (cancelled) | Stall (ms) | Hidden (share of the overhead), over the processes | Peak resident (MiB) | Evicting (ms) | Starting prefetches (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | fits | 44 to 55 | 0 | 0.0 | 0 (0) | 0.0 | — | 960 | 0.0 | 0.0 |
| 768 | LRU | 75 to 79 | 66 | 677.5 | 0 (0) | 27.4 to 27.8 | — | 767 | 0.1 | 0.0 |
| 768 | lookahead | 76 to 85 | 65 | 678.4 | 0 (0) | 27.9 to 28.1 | — | 766 | 0.1 | 0.0 |
| 768 | lookahead, prefetch 14 | 70 to 78 | 65 | 678.4 | 64 (0) | 17.9 to 18.6 | 18%, 26%, 15% | 766 | 0.1 | 2.2 to 2.6 |
| 768 | lookahead, prefetch 28 | 72 to 80 | 65 | 678.4 | 64 (0) | 18.0 to 19.2 | none, 26%, 16% | 766 | 0.1 | 2.2 to 2.7 |
| 512 | LRU | 96 to 100 | 152 | 939.0 | 0 (0) | 41.5 to 42.1 | — | 506 | 0.2 to 0.3 | 0.0 |
| 512 | lookahead | 89 to 97 | 151 | 939.9 | 0 (0) | 41.0 to 41.3 | — | 505 | 0.2 | 0.0 |
| 512 | lookahead, prefetch 14 | 78 to 87 | 151 | 939.9 | 146 (0) | 19.0 to 19.1 | 20%, 41%, 24% | 505 | 0.2 to 0.3 | 5.0 to 6.1 |
| 512 | lookahead, prefetch 28 | 76 to 88 | 151 | 939.9 | 146 (0) | 19.1 to 19.2 | 18%, 40%, 28% | 505 | 0.2 | 4.7 to 6.2 |

Raw: [1](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-trunk-device-64-run1.txt), [2](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-trunk-device-64-run2.txt), [3](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-trunk-device-64-run3.txt).

Series `trunk`, 512 tokens:

| Budget (MiB) | Configuration | Median per request (ms), over the processes | Reloads | To device (MiB) | Prefetches (cancelled) | Stall (ms) | Hidden (share of the overhead), over the processes | Peak resident (MiB) | Evicting (ms) | Starting prefetches (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | fits | 177 to 189 | 0 | 0.0 | 0 (0) | 0.0 | — | 960 | 0.0 | 0.0 |
| 768 | LRU | 211 to 212 | 66 | 677.5 | 0 (0) | 28.1 to 28.3 | — | 767 | 0.1 to 0.2 | 0.0 |
| 768 | lookahead | 202 to 211 | 65 | 678.4 | 0 (0) | 28.0 | — | 766 | 0.1 | 0.0 |
| 768 | lookahead, prefetch 14 | 194 to 205 | 65 | 678.4 | 64 (0) | 18.0 to 18.1 | 29%, 25% | 766 | 0.1 | 2.5 to 2.9 |
| 768 | lookahead, prefetch 28 | 198 to 203 | 65 | 678.4 | 64 (0) | 18.1 | 14%, 36% | 766 | 0.1 | 2.5 to 2.8 |
| 512 | LRU | 226 to 239 | 152 | 939.0 | 0 (0) | 41.9 to 42.5 | — | 506 | 0.3 | 0.0 |
| 512 | lookahead | 227 to 235 | 151 | 939.9 | 0 (0) | 41.9 to 42.4 | — | 505 | 0.3 | 0.0 |
| 512 | lookahead, prefetch 14 | 207 to 211 | 151 | 939.9 | 146 (0) | 19.1 | 48%, 41% | 505 | 0.2 to 0.3 | 6.0 to 6.3 |
| 512 | lookahead, prefetch 28 | 207 to 211 | 151 | 939.9 | 146 (0) | 19.1 to 19.3 | 48%, 42% | 505 | 0.3 | 5.9 to 6.3 |

Raw: [1](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-trunk-device-512-run1.txt), [2](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-trunk-device-512-run2.txt).

Series `layers`, 64 tokens:

| Budget (MiB) | Configuration | Median per request (ms), over the processes | Reloads | To device (MiB) | Prefetches (cancelled) | Stall (ms) | Hidden (share of the overhead), over the processes | Peak resident (MiB) | Evicting (ms) | Starting prefetches (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | fits | 47 | 0 | 0.0 | 0 (0) | 0.0 | — | 475 | 0.0 | 0.0 |
| 240 | LRU | 71 to 74 | 159 | 475.0 | 0 (0) | 24.0 to 25.0 | — | 239 | 0.4 | 0.0 |
| 240 | lookahead | 58 to 64 | 53.3 | 266.4 | 0 (0) | 12.2 to 12.6 | — | 239 | 0.1 | 0.0 |
| 240 | lookahead, prefetch 14 | 52 to 54 | 67.8 | 289.4 | 67.8 (0) | 0.1 | 61%, 53% | 239 | 0.1 | 2.6 to 2.8 |
| 240 | lookahead, prefetch 28 | 51 to 53 | 70.8 | 319.4 | 70.8 (0) | 0.1 | 65%, 68% | 239 | 0.1 | 2.6 to 2.9 |
| 120 | LRU | 73 to 74 | 159 | 475.0 | 0 (0) | 24.0 to 25.6 | — | 119 | 0.3 | 0.0 |
| 120 | lookahead | 64 to 67 | 78.2 | 394.8 | 0 (0) | 18.1 to 18.6 | — | 119 | 0.1 | 0.0 |
| 120 | lookahead, prefetch 14 | 52 to 58 | 87.6 | 433.2 | 87.6 (0) | 0.1 | 44%, 70% | 119 | 0.1 to 0.2 | 3.3 to 3.9 |
| 120 | lookahead, prefetch 28 | 53 to 56 | 93 | 474.0 | 93 (0) | 0.1 | 53%, 64% | 119 | 0.1 to 0.2 | 3.6 to 3.9 |

Raw: [1](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-layers-64-run1.txt), [2](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-layers-64-run2.txt).

The tables these replace: `trunk` and `layers` from 2026-12-15, commit `d41565f`
(`trunk` [1](docs/benchmarks/2026-12-15-trunkbench-trunk-run1.txt),
[2](docs/benchmarks/2026-12-15-trunkbench-trunk-run2.txt),
[3](docs/benchmarks/2026-12-15-trunkbench-trunk-run3.txt),
[4](docs/benchmarks/2026-12-15-trunkbench-trunk-run4.txt); `layers`
[1](docs/benchmarks/2026-12-15-trunkbench-layers-run1.txt),
[2](docs/benchmarks/2026-12-15-trunkbench-layers-run2.txt)). One later `trunk` run is from
2026-12-22, commit `9c35ae1` ([raw](docs/benchmarks/2026-12-22-trunkbench-trunk-run1.txt)).

What this shows:

- **Evicting does not change the answer.** All 63 configuration runs have the
  bits of the run that fits, and the counters are the same in every process.
- **The stall is the steady number.** A row's stall differs by at most 1.6 ms
  between processes, its median by up to 14 ms.
- **Not fitting costs time, and prefetch wins back only part of it.** The trunk
  takes 44 to 55 ms when it fits; under LRU or lookahead 75 to 85 at 768 MiB and
  89 to 100 at 512, with prefetch 70 to 80 and 76 to 88. At 512 tokens: 177 to
  189, then 202 to 212 and 226 to 239, with prefetch 194 to 205 and 207 to 211.
  `layers` takes 47; at 240 MiB 58 to 74 without prefetch and 51 to 54 with, at
  120 64 to 74 and 52 to 58. Every budgeted row is slower than the run that
  fits, ranges apart.
- **Prefetch shortens the wait**: from about 28 to 18 ms at 768 MiB and 42 to
  19 ms at 512 in `trunk`, and from 12 to 19 ms down to 0.1 in `layers`. A depth
  of 28 is no better than 14. At 768 MiB the request time ranges with and
  without prefetch overlap.
- **Prefetch has a cost the stall does not count**: starting the copies takes 2
  to 6 ms per request, about 40 microseconds each, on the thread that launches
  the kernels. (Without prefetch that is inside the stall.) Evicting takes at
  most 0.4 ms.
- **Lookahead beats LRU in `layers`**, where the order is declared across
  requests: 53 reloads against 159 at 240 MiB, 78 against 159 at 120, and faster
  at both. In `trunk` it reloads one tensor fewer.
- **512 tokens do not hide more of the copy time than 64.** The stall is the
  same to within about 1.5 ms, while a request under a budget takes 2.2 to 2.9
  times as long.
- **With the table in the budget, 18 to 19 ms of stall stay with prefetch**, and
  2 to 3 ms with the rows read on the host
  ([below](#trunkbench---series-trunk---embedding-host-rows)). The table is never
  prefetched, and 485 MiB takes about that long at 25 GB/s. This points to the
  table's copy but does not isolate it: the two have no budget with prefetch in
  common, and stall is not printed per tensor.

What this does not show:

- **A reliable "hidden" figure**: none to 48% in `trunk`, 44% to 70% in `layers`.
- **Where the rest of the time goes.** A process's median, less its run that
  fits, stall, evicting and starting prefetches, leaves -7 to 20 ms. In `trunk`
  that changes sign, and the runs that fit alone differ by up to 12 ms. In
  `layers` they differ by 0.1 ms, and with prefetch 1 to 7 ms are left in every
  process. Why is not known.
- **A whole-model number** (no vision tower, upper layers or heads), or a
  comparison with another implementation. One machine.

## The question head

`arcmodel::question(&mut manager, &arc, &question)` answers one question about a
conversation with ARC's question head: the embedding, the trunk's layers 0 to
11, the upper layers 12 to 23 (15, 19 and 23 use full attention), the trunk's
final norm, and a pointer from the question to each option.

```text
hidden  = final norm of layer 23's output (the trunk's norm weight)
query   = hidden at the last token
options = hidden at each option line's last token
logits  = (k(options) @ q(query)) / sqrt(256) * exp(log_scale)
p       = softmax(logits / T)     T: noul 1.20193, choice 1.03859, score 1.8292
```

The formula, the temperatures and the number of options are what the head's
`manifest.json` states. Layer 12 takes layer 11's output before the norm. A
`Noul` (yes or no) question has exactly 2 options, a `Choice` 1 to 64 and a
`Score` 1 to 10; the conversation and the question together are 1 to 512 tokens.
The result is one logit and one probability per option. The matrix work runs on
the device in F32; the dot products, the scale and the softmax on the host in
F64.

**Rendering is not implemented.** The caller passes token ids and, for each
option, the offset in them of the last token of its line. The reference renders
this after the conversation:

```text
<|im_start|>user\nQuestion about the text above: {question}\n{header}\n
{id}: {text}\n            one per option; just {id}\n if text is empty or equals id
<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```

The header is "Answer true or false." (noul), "Score on this scale (low to
high):" (score) or "Choose one option:" (choice).

**Each question runs the whole conversation again**, through all 24 layers.
There is no KV cache, and nothing is kept from one question to the next.

The reference is the same formula in `transformers` 5.26.0 with `torch` 2.15.0
on the CPU, with the upper weights rounded to BF16 as the loader rounds them
([`tools/arc_reference.py`](tools/arc_reference.py) `--question`; the tokenizer
is downloaded as in
[docs/design/arc-forward.md](docs/design/arc-forward.md), "The question head").

```sh
uv run tools/arc_reference.py --question ~/models/arc-goldens \
  ~/models/arc-tokenizer/tokenizer.json ~/models/arc-1.0-20261111 \
  ~/models/arc-ref/question.safetensors
ARC_DIR=$HOME/models/arc-1.0-20261111 ARC_QUESTION=$HOME/models/arc-ref/question.safetensors \
  cargo test --release -p arcmodel --test question -- --ignored --nocapture --test-threads=1
```

RTX 5080 Laptop, WSL2, 2026-12-20, commit `d26c676` (raw output in
[docs/benchmarks/reference/2026-12-20-question-tests.txt](docs/benchmarks/reference/2026-12-20-question-tests.txt)).
The 12 questions are four of the published conversations with one question of
each kind, 57 to 368 tokens.

| Check | Result | Limit |
|---|---|---|
| Each upper layer on the reference's own input, 69 tokens | largest 1.4e-6, relative | 1e-4 |
| All 24 layers chained from the token ids, 69 tokens | 1.3e-6, relative | 1e-4 |
| Logits of the 12 questions | largest 4.5e-6, relative, per logit | 1e-4 |
| Probabilities of the 12 questions | largest difference 1.1e-6 | 1e-4 |
| Most likely option | the reference's in 12 of 12 | the same |
| 600 MiB budget against room for everything, two questions in a row (69 and 368 tokens) | bit for bit | the same bits |
| At 600 MiB, after both | 404 evictions (404 clean), 607 reloads, 2,899,125,864 bytes to the device, 0 to the host, peak resident 628,501,120 bytes | |

A layer's error is the largest absolute difference over the largest magnitude
in the reference tensor.

What this shows:

- **The Rust code computes the manifest's formula**, on these 12 inputs, as
  `transformers` does, to within F32 rounding.
- **Evicting does not change the answer**, and nothing is copied back to the
  host.

What cannot be checked, and what was not:

- **That these are the answers Rayline gives.** We found no public goldens for
  this head. The reference is our own script, written from the manifest, so
  agreement shows that Rust computes that formula, not that the formula gives
  Rayline's answers.
- **Three things the release does not say**, which the reference and this code's
  callers assume:
  1. the suffix is tokenized in pieces: one for the opening, one per option
     line, one for the tail (on the 12 questions, tokenizing it in one piece
     gives the same ids);
  2. a noul question's option ids are `true` and `false`;
  3. where the manifest writes a backslash and an `n`, it means a newline. This
     one matters: in a run of the reference that read the opening literally,
     probabilities differed by up to 0.048.
- **That the release's trunk is the one the head was trained on.** The manifest
  gives a digest of that trunk (`base_model.trunk_lower_digest`); it could not
  be reproduced.
- **More than 3 options on real weights.** 10 and 64 are only checked to be
  accepted.

#### ARC's question path under a budget (whole question path)

**Scope: the whole question path, not the whole model, and not the trunk.** Do
not set these numbers beside the trunk's. `questionbench` times one question (64
or 512 token ids, 3 options) under 1536 MiB (fits; the working set is about 1437
MiB), 768 and 512. There is no quarter budget: the embedding table alone is 485
MiB. Warmup, timed questions, machine, day, commit and columns are as for the
trunk; 3 processes at 64 tokens, 2 at 512.

```sh
export ARC_DIR=$HOME/models/arc-1.0-20261111
cargo run --release -p arcmodel --example questionbench
cargo run --release -p arcmodel --example questionbench -- --tokens 512
```

64 tokens:

| Budget (MiB) | Configuration | Median per request (ms), over the processes | Reloads | To device (MiB) | Prefetches (cancelled) | Stall (ms) | Hidden (share of the overhead), over the processes | Peak resident (MiB) | Evicting (ms) | Starting prefetches (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1536 | fits | 98 to 111 | 0 | 0.0 | 0 (0) | 0.0 | — | 1437 | 0.0 | 0.0 |
| 768 | LRU | 159 to 170 | 228 | 1154.5 | 0 (0) | 53.1 to 54.2 | — | 767 | 0.4 to 0.5 | 0.0 |
| 768 | lookahead | 150 to 153 | 227 | 1155.4 | 0 (0) | 51.9 to 53.8 | — | 766 | 0.4 | 0.0 |
| 768 | lookahead, prefetch 14 | 129 to 150 | 227 | 1155.4 | 226 (0) | 18.1 to 18.4 | 47%, none, 43% | 766 | 0.3 to 0.5 | 7.2 to 9.1 |
| 768 | lookahead, prefetch 28 | 131 to 152 | 227 | 1155.4 | 226 (0) | 18.4 to 19.3 | 43%, none, none | 766 | 0.4 to 0.5 | 8.5 to 9.5 |
| 512 | LRU | 161 to 181 | 315 | 1416.1 | 0 (0) | 65.1 to 69.4 | — | 511 | 0.5 to 0.6 | 0.0 |
| 512 | lookahead | 160 to 185 | 319 | 1415.1 | 0 (0) | 64.8 to 67.7 | — | 511 | 0.5 to 0.6 | 0.0 |
| 512 | lookahead, prefetch 14 | 133 to 160 | 322 | 1433.1 | 317 (0) | 19.5 to 19.7 | 32%, 56%, 40% | 511 | 0.5 to 0.6 | 11.0 to 14.2 |
| 512 | lookahead, prefetch 28 | 140 to 164 | 322 | 1433.1 | 317 (0) | 19.8 to 19.9 | 27%, 42%, 44% | 511 | 0.5 to 0.7 | 10.5 to 13.9 |

Raw: [1](docs/benchmarks/2026-12-24-m2-e636548-questionbench-device-64-run1.txt), [2](docs/benchmarks/2026-12-24-m2-e636548-questionbench-device-64-run2.txt), [3](docs/benchmarks/2026-12-24-m2-e636548-questionbench-device-64-run3.txt).

512 tokens:

| Budget (MiB) | Configuration | Median per request (ms), over the processes | Reloads | To device (MiB) | Prefetches (cancelled) | Stall (ms) | Hidden (share of the overhead), over the processes | Peak resident (MiB) | Evicting (ms) | Starting prefetches (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1536 | fits | 362 to 364 | 0 | 0.0 | 0 (0) | 0.0 | — | 1437 | 0.0 | 0.0 |
| 768 | LRU | 419 to 421 | 228 | 1154.5 | 0 (0) | 53.1 to 53.4 | — | 767 | 0.5 | 0.0 |
| 768 | lookahead | 423 to 433 | 227 | 1155.4 | 0 (0) | 53.7 to 54.2 | — | 766 | 0.5 | 0.0 |
| 768 | lookahead, prefetch 14 | 395 to 410 | 227 | 1155.4 | 226 (0) | 18.3 to 18.6 | 55%, 21% | 766 | 0.5 to 0.6 | 9.4 to 10.6 |
| 768 | lookahead, prefetch 28 | 393 to 410 | 227 | 1155.4 | 226 (0) | 18.5 to 18.6 | 58%, 22% | 766 | 0.5 | 9.4 to 10.0 |
| 512 | LRU | 424 to 444 | 315 | 1416.1 | 0 (0) | 66.6 to 69.1 | — | 511 | 0.6 to 0.7 | 0.0 |
| 512 | lookahead | 463 to 464 | 319 | 1415.1 | 0 (0) | 69.2 to 69.9 | — | 511 | 0.7 to 0.8 | 0.0 |
| 512 | lookahead, prefetch 14 | 401 to 472 | 322 | 1433.1 | 317 (0) | 19.8 to 20.1 | 63%, none | 511 | 0.7 to 0.9 | 13.9 to 14.6 |
| 512 | lookahead, prefetch 28 | 418 to 477 | 322 | 1433.1 | 317 (0) | 20.0 to 20.3 | 46%, none | 511 | 0.7 to 1.0 | 13.6 to 14.8 |

Raw: [1](docs/benchmarks/2026-12-24-m2-e636548-questionbench-device-512-run1.txt), [2](docs/benchmarks/2026-12-24-m2-e636548-questionbench-device-512-run2.txt).

Replaced: one process, 2026-12-21, `9c35ae1`
([raw](docs/benchmarks/2026-12-21-questionbench-device-run1.txt)).

What this shows:

- **Every timed answer had the bits of the run that fits**, in all 45
  configuration runs.
- **Not fitting costs time, and prefetch wins back only part of it.** A question
  takes 98 to 111 ms when it fits; without prefetch 150 to 170 at 768 MiB and 160
  to 185 at 512, with prefetch 129 to 152 and 133 to 164. At 512 tokens: 362 to
  364; then 419 to 433 and 424 to 464, with prefetch 393 to 410 and 401 to 477.
- **Prefetch cuts the stall to about a third**: from 52 to 54 ms to 18 to 19 at
  768 MiB, and from 65 to 70 ms to 20 at 512, at either length. Starting the
  copies costs 7 to 15 ms per question, evicting at most 1 ms.
- **The gain in request time is not always clear.** With and without prefetch,
  the ranges are apart at 768 MiB with 512 tokens and just overlap with 64
  tokens at both budgets. At 512 MiB with 512 tokens one process gained and the
  other did not.
- **Lookahead reloads about as many tensors as LRU** (227 against 228, 319
  against 315), yet at 512 tokens it is slower in both processes: 423 to 433 ms
  against 419 to 421 at 768 MiB, 463 to 464 against 424 to 444 at 512. At 64
  tokens it is faster at 768 MiB (150 to 153 against 159 to 170) and not clearly
  different at 512 MiB. Why is not known. A depth of 28 is no better than 14.

What this does not show:

- **Why 512 MiB at 512 tokens is so uneven.** With prefetch the two processes
  differ by 60 to 70 ms, with the same stall and counters. After stall, evicting
  and starting prefetches, lookahead without prefetch has 30 ms left in both, and
  the prefetch runs 2 to 79 ms. The cause is not known. In the other rows -16 to
  27 ms is left and changes sign.
- **A reliable "hidden" figure**: none to 63%.

### Embedding rows read on the host

`arcmodel::trunk_with` and `arcmodel::question_with` take an `Embedding`:
`Device` (what `trunk` and `question` do: the 485 MiB table is made resident and
gathered on the device) or `HostRows`, which reads the rows of the token ids from
the table's copy in host memory (`Manager::host_rows`), uploads them and never
declares the table or makes it resident, so the budget only has to hold the
largest layer. A table with no host copy is `ModelError::Input`; there is no
silent fallback to the device.

Checked on the real weights, 2026-12-21 (RTX 5080 Laptop, WSL2; the output of the
three tests is not saved in `docs/benchmarks`):

| Check | Result |
|---|---|
| Trunk, 23 and 321 tokens, budget 64 MiB, two requests each, against `Device` with room for everything | bit for bit; the table was never resident; peak resident 66,186,336 bytes |
| One short and one long question (the 69 and 368 token ones), budget 128 MiB, against `Device` with room for everything | bit for bit; the table was never resident; peak resident 133,422,276 bytes |
| Table written to (no host copy), `HostRows` | `ModelError::Input`, no plan left behind; `Device` still works |

The benchmarks take `--embedding device|host-rows` (default `device`).
`trunkbench --series layers` refuses `host-rows`, as it has no embedding. With
`host-rows` the first line says "embedding rows read on the host" and the
budgets are 512, 240 and 120 MiB for the trunk and 1024, 480 and 240 MiB for the
question. The three checks above timed nothing.

#### `questionbench --embedding host-rows`

**Scope: the whole question path with the embedding rows read on the host.** Its
working set is about 952 MiB, so its budgets are 1024, 480 and 240 MiB (a
quarter). Do not set them beside the `device` tables': the weights in the budget
differ, and so does the embedding path. The rest is as for those (2026-12-24,
`e636548`).

```sh
export ARC_DIR=$HOME/models/arc-1.0-20261111
cargo run --release -p arcmodel --example questionbench -- --embedding host-rows
cargo run --release -p arcmodel --example questionbench -- --embedding host-rows --tokens 512
```

64 tokens:

| Budget (MiB) | Configuration | Median per request (ms), over the processes | Reloads | To device (MiB) | Prefetches (cancelled) | Stall (ms) | Hidden (share of the overhead), over the processes | Peak resident (MiB) | Evicting (ms) | Starting prefetches (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | fits | 91 to 109 | 0 | 0.0 | 0 (0) | 0.0 | — | 952 | 0.0 | 0.0 |
| 480 | LRU | 126 to 136 | 176 | 518.2 | 0 (0) | 26.8 to 28.0 | — | 479 | 0.2 to 0.3 | 0.0 |
| 480 | lookahead | 127 to 139 | 175 | 518.2 | 0 (0) | 26.6 to 28.2 | — | 479 | 0.2 to 0.3 | 0.0 |
| 480 | lookahead, prefetch 14 | 112 to 134 | 189 | 559.3 | 175 (0) | 2.3 to 2.4 | 43%, 16%, 50% | 479 | 0.3 to 0.4 | 5.8 to 7.3 |
| 480 | lookahead, prefetch 28 | 107 to 117 | 203 | 600.4 | 189 (0) | 2.4 to 2.6 | 55%, 74%, 47% | 479 | 0.3 to 0.5 | 6.0 to 8.9 |
| 240 | LRU | 146 to 152 | 322 | 952.1 | 0 (0) | 48.7 to 50.9 | — | 239 | 0.5 to 0.7 | 0.0 |
| 240 | lookahead | 136 to 142 | 256 | 758.7 | 0 (0) | 39.2 to 40.2 | — | 239 | 0.3 to 0.5 | 0.0 |
| 240 | lookahead, prefetch 14 | 110 to 117 | 276 | 805.8 | 262 (0) | 2.4 | 48%, 95%, 53% | 239 | 0.3 to 0.4 | 8.5 to 9.6 |
| 240 | lookahead, prefetch 28 | 113 to 120 | 290 | 847.0 | 276 (0) | 2.6 to 2.7 | 42%, 85%, 56% | 239 | 0.4 to 0.6 | 9.1 to 10.3 |

Raw: [1](docs/benchmarks/2026-12-24-m2-e636548-questionbench-host-rows-64-run1.txt), [2](docs/benchmarks/2026-12-24-m2-e636548-questionbench-host-rows-64-run2.txt), [3](docs/benchmarks/2026-12-24-m2-e636548-questionbench-host-rows-64-run3.txt).

512 tokens:

| Budget (MiB) | Configuration | Median per request (ms), over the processes | Reloads | To device (MiB) | Prefetches (cancelled) | Stall (ms) | Hidden (share of the overhead), over the processes | Peak resident (MiB) | Evicting (ms) | Starting prefetches (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | fits | 348 to 371 | 0 | 0.0 | 0 (0) | 0.0 | — | 952 | 0.0 | 0.0 |
| 480 | LRU | 394 to 401 | 176 | 518.2 | 0 (0) | 29.2 to 29.9 | — | 479 | 0.4 | 0.0 |
| 480 | lookahead | 387 to 395 | 175 | 518.2 | 0 (0) | 28.1 to 29.8 | — | 479 | 0.3 to 0.4 | 0.0 |
| 480 | lookahead, prefetch 14 | 367 to 370 | 189 | 559.3 | 175 (0) | 2.6 to 2.7 | 44%, 117% | 479 | 0.4 | 6.2 to 6.3 |
| 480 | lookahead, prefetch 28 | 365 to 369 | 203 | 600.4 | 189 (0) | 2.6 to 2.7 | 45%, 125% | 479 | 0.5 | 7.5 to 7.6 |
| 240 | LRU | 403 to 423 | 322 | 952.1 | 0 (0) | 50.0 to 51.0 | — | 239 | 0.7 to 0.9 | 0.0 |
| 240 | lookahead | 400 to 423 | 256 | 758.7 | 0 (0) | 39.9 to 40.9 | — | 239 | 0.6 | 0.0 |
| 240 | lookahead, prefetch 14 | 398 to 405 | 276 | 805.8 | 262 (0) | 2.7 to 2.8 | 34%, none | 239 | 0.6 | 10.9 to 11.4 |
| 240 | lookahead, prefetch 28 | 394 to 417 | 290 | 847.0 | 276 (0) | 3.0 | 39%, none | 239 | 0.6 to 0.7 | 9.9 to 12.0 |

Raw: [1](docs/benchmarks/2026-12-24-m2-e636548-questionbench-host-rows-512-run1.txt), [2](docs/benchmarks/2026-12-24-m2-e636548-questionbench-host-rows-512-run2.txt).

Replaced: one process, 2026-12-21, `9c35ae1`
([raw](docs/benchmarks/2026-12-21-questionbench-host-rows-run1.txt)).

What this shows:

- **Every timed answer had the bits of the run that fits**, in all 45
  configuration runs.
- **Not fitting costs time.** A question takes 91 to 109 ms when it fits and,
  without prefetch, 126 to 139 at 480 MiB and 136 to 152 at 240; at 512 tokens
  348 to 371, then 387 to 401 and 400 to 423. With prefetch 240 MiB stays slower
  than fitting (110 to 120; 394 to 417), and the ranges at 480 MiB reach the run
  that fits (107 to 134; 365 to 370).
- **With prefetch the stall is 2 to 3 ms**, from 27 to 30 ms without it at
  480 MiB and 39 to 51 ms at 240. Starting the copies costs 6 to 12 ms per
  question, evicting at most 0.9 ms.
- **Prefetch clearly shortens the request in two of four cases**, ranges apart:
  240 MiB with 64 tokens and 480 MiB with 512. At 480 MiB with 64 only depth 28
  is apart (107 to 117 against 126 to 139); at 240 MiB with 512 none is.
- **Lookahead reloads fewer tensors than LRU at 240 MiB** (256 against 322), not
  at 480 (175 against 176).

What this does not show:

- **Why prefetch saves no clear time at 512 tokens and 240 MiB.** After stall,
  evicting and starting prefetches, 20 to 35 ms are left in every prefetch run
  there. The cause is not known. In the other rows -17 to 34 ms is left and changes sign.
- **That `host-rows` is faster or slower than `device`.** The runs that fit
  overlap, and no budget is in both sets of tables.
- **A reliable "hidden" figure**: none to 125%.

#### `trunkbench --series trunk --embedding host-rows`

**Scope: the trunk alone, with the embedding rows read on the host.** Its working
set is 475 MiB, so its budgets are 512 (fits), 240 and 120 MiB (a quarter). The
rest is as for the other trunk tables (2026-12-24, `e636548`): 3 processes at
64 tokens, 2 at 512.

```sh
export ARC_DIR=$HOME/models/arc-1.0-20261111
cargo run --release -p arcmodel --example trunkbench -- --embedding host-rows
cargo run --release -p arcmodel --example trunkbench -- --embedding host-rows --tokens 512
```

64 tokens:

| Budget (MiB) | Configuration | Median per request (ms), over the processes | Reloads | To device (MiB) | Prefetches (cancelled) | Stall (ms) | Hidden (share of the overhead), over the processes | Peak resident (MiB) | Evicting (ms) | Starting prefetches (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | fits | 46 to 51 | 0 | 0.0 | 0 (0) | 0.0 | — | 475 | 0.0 | 0.0 |
| 240 | LRU | 73 to 81 | 160 | 475.0 | 0 (0) | 24.5 to 26.1 | — | 239 | 0.4 to 0.5 | 0.0 |
| 240 | lookahead | 61 to 65 | 94 | 282.6 | 0 (0) | 14.4 to 15.2 | — | 239 | 0.1 to 0.2 | 0.0 |
| 240 | lookahead, prefetch 14 | 54 to 58 | 108 | 323.7 | 94 (0) | 2.2 to 2.3 | 44%, 42%, 46% | 239 | 0.2 | 3.3 to 3.9 |
| 240 | lookahead, prefetch 28 | 56 to 59 | 122 | 364.8 | 108 (0) | 2.2 to 2.4 | 24%, 50%, 40% | 239 | 0.2 | 3.7 to 4.4 |
| 120 | LRU | 71 to 79 | 160 | 475.0 | 0 (0) | 24.1 to 26.1 | — | 119 | 0.3 | 0.0 |
| 120 | lookahead | 66 to 74 | 133 | 399.8 | 0 (0) | 20.3 to 21.8 | — | 119 | 0.2 | 0.0 |
| 120 | lookahead, prefetch 14 | 58 to 59 | 147 | 440.9 | 133 (0) | 2.2 to 2.3 | 34%, 59%, 68% | 119 | 0.2 | 4.4 to 5.2 |
| 120 | lookahead, prefetch 28 | 56 to 62 | 152 | 474.9 | 138 (0) | 2.2 to 2.4 | 50%, 55%, 52% | 119 | 0.2 | 4.8 to 5.8 |

Raw: [1](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-trunk-host-rows-64-run1.txt), [2](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-trunk-host-rows-64-run2.txt), [3](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-trunk-host-rows-64-run3.txt).

512 tokens:

| Budget (MiB) | Configuration | Median per request (ms), over the processes | Reloads | To device (MiB) | Prefetches (cancelled) | Stall (ms) | Hidden (share of the overhead), over the processes | Peak resident (MiB) | Evicting (ms) | Starting prefetches (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | fits | 174 to 184 | 0 | 0.0 | 0 (0) | 0.0 | — | 475 | 0.0 | 0.0 |
| 240 | LRU | 200 to 211 | 160 | 475.0 | 0 (0) | 25.0 to 25.1 | — | 239 | 0.4 to 0.5 | 0.0 |
| 240 | lookahead | 191 to 200 | 94 | 282.6 | 0 (0) | 15.0 | — | 239 | 0.2 | 0.0 |
| 240 | lookahead, prefetch 14 | 184 to 194 | 108 | 323.7 | 94 (0) | 2.5 | 44%, 36% | 239 | 0.2 | 3.4 to 3.5 |
| 240 | lookahead, prefetch 28 | 185 to 196 | 122 | 364.8 | 108 (0) | 2.5 | 39%, 27% | 239 | 0.2 to 0.3 | 3.7 to 4.0 |
| 120 | LRU | 202 to 213 | 160 | 475.0 | 0 (0) | 25.4 to 25.5 | — | 119 | 0.4 | 0.0 |
| 120 | lookahead | 197 to 209 | 133 | 399.8 | 0 (0) | 21.1 to 21.6 | — | 119 | 0.3 | 0.0 |
| 120 | lookahead, prefetch 14 | 184 to 195 | 147 | 440.9 | 133 (0) | 2.4 to 2.5 | 56%, 56% | 119 | 0.3 | 4.6 to 5.5 |
| 120 | lookahead, prefetch 28 | 186 to 195 | 152 | 474.9 | 138 (0) | 2.6 | 49%, 54% | 119 | 0.3 | 4.9 to 5.6 |

Raw: [1](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-trunk-host-rows-512-run1.txt), [2](docs/benchmarks/2026-12-24-m2-e636548-trunkbench-trunk-host-rows-512-run2.txt).

Replaced: one process, 2026-12-23, `19b4f15`
([raw](docs/benchmarks/2026-12-23-trunkbench-trunk-host-rows-run1.txt)).

What this shows:

- **Every timed output had the bits of the run that fits**, in all 45
  configuration runs.
- **Not fitting costs time, and prefetch wins back only part of it.** The trunk
  takes 46 to 51 ms when it fits and, without prefetch, 61 to 81 at 240 MiB and
  66 to 79 at 120; at 512 tokens 174 to 184, then 191 to 211 and 197 to 213.
  With prefetch: 54 to 59 and 56 to 62, then 184 to 196 and 184 to 195, still
  slower than the run that fits in every process.
- **With prefetch the stall is 2 to 3 ms**, from 14 to 26 ms without it. Starting
  the copies costs 3 to 6 ms per request. Against lookahead the request time
  ranges are apart, except at 240 MiB with 512 tokens.
- **Lookahead reloads fewer tensors than LRU** (94 against 160 at 240 MiB, 133
  against 160 at 120).
- **At 512 MiB this fits and the `device` path does not**: 46 to 51 ms against 76
  to 100 at 64 tokens, 174 to 184 against 207 to 239 at 512. The budget is the
  same; the weights in it are not.

What this does not show:

- **That `host-rows` is faster or slower than `device`** when both fit: the
  ranges overlap.
- **Where the rest of the time goes.** After stall, evicting and starting
  prefetches, -4 to 6 ms is left at 64 tokens and 1 to 5 ms at 512.

## Limitations

- `Manager::estimate` covers a sequence of `ensure_resident` calls only: not
  writes through `tensor_mut`, or `prefetch`, `write_back` or registration in
  between. It does not predict device or driver failures. Where it depends on
  copy timing it says so (`exact` false) and gives no bounds. Its time figure
  leaves out page-locking and rebuilding. `copy_rates` looks at the first 256
  copies each way that had to be waited for, and has no rate for a direction if
  none of them was alone, which may be so for a workload that prefetches.
- The budget is the manager's own accounting, not the driver's free-memory
  counter, and unmanaged allocations (the benchmark's two accumulators, the
  trunk's activations) are outside it.
- Single GPU, single thread. The manager holds tensors of any element type
  under one byte budget; the benchmark still uses only `f32`.
- The element type is checked when a tensor is read back, not when the code
  is compiled: `tensor::<T>`, `tensor_mut::<T>` and `unregister::<T>` return
  `TierError::WrongDType` if `T` is not the type the tensor was registered
  with. Tensors with no elements are not supported: `register_host` refuses
  them, and cutile's allocator does not make one for `register`. Tensors of
  rank 0 are (tested by `rank_zero_tensors_round_trip`).
- `register_host` copies the data once more, from the caller's memory into a
  page-locked block, and every tensor registered this way needs such a block,
  including one that would never have been evicted.
- `register_host` takes at most `i32::MAX` elements in one tensor: cutile 0.4
  holds tensor dimensions as `i32`.
- `weights::load_file` copies each tensor twice on the host before it is
  page-locked: the bytes read from the file, then the values converted from
  them. Loading is not timed.
- `weights::load_file` handles five element types (BF16, F32, F64, I64, U8),
  and lists tensors with no elements without managing them.
- With `Embedding::Device` (the default), ARC's embedding table (485 MiB) moves
  as a whole, although a request reads a few of its rows. `Embedding::HostRows`
  avoids that (see "Embedding rows read on the host"); it is checked bit for bit
  on the trunk and the question path, and timed on both, in 2 or 3 processes each.
- The places where the trunk, the signal heads and the question head depart
  from what Rayline publishes, or assume what it does not say (F32 activations,
  token ids instead of requests, the 512-token limit, the inferred activation,
  the question head's three assumptions and its F64 dot products, and the
  rotary range until 2026-12-15) are listed in
  [docs/design/arc-forward.md](docs/design/arc-forward.md), "Deviations from
  the published reference behavior".
- Under a host limit, `register_host` can succeed and leave tensors that
  cannot be loaded. It takes the clean copies of resident tensors to make
  room, so evicting one of those needs a new copy. If the limit is then full,
  `ensure_resident` of a tensor on the host returns `HostBudgetExceeded` until
  something is unregistered. Loading needs host room for what cannot be on the
  device plus one more tensor (see "Host memory limit"), and registration does
  not check for it.
- A modified tensor is copied back ahead of time only alongside automatic
  prefetch or when `write_back` is called. An eviction forced by an access
  still waits for the copy, and rebuilding a reconstructible tensor is
  synchronous.
- This GPU reports `asyncEngineCount = 1`: it runs one copy at a time, so
  uploads (reloads) and write-backs cannot overlap. They take turns even on
  separate streams. Whether they overlap on a device with more async
  engines is untested.
- Prefetching a workload that writes reloads more (10.8 to 12 layers per
  epoch here instead of 8.8, see issue #7), and is slower than not
  prefetching when a layer's compute is shorter than its copies (see the
  `--dirty` table). `free_victim_slack` 2 brings 8 kernels per layer from
  12.0 back to 10.8 reloads per epoch, with no measurable change in time,
  and does nothing at 1 kernel (see "Cost-aware eviction for accesses").
- With `Policy::EvictLru`, a written workload gets write-backs from
  automatic prefetch but no prefetches: the tensor written back is the one
  the next access evicts. Seen in review, not measured in the benchmark.
- In lazy mode a write-back started by prefetch can page-lock a block, which
  takes as long as it would have at eviction.
- Writing to a tensor whose write-back is in flight waits for the copy and
  then throws it away.
- Page-locked host memory is unlocked only when the host limit needs the
  room for a block of another size, when `release_host_memory` is called
  (lazy mode only), or when the manager is dropped. Eager mode keeps its
  arena locked until the manager is dropped. Nothing calls
  `release_host_memory` automatically.
- The eager arena needs a host limit. With tensors of different sizes its
  free space can end up in pieces; the manager then moves blocks together,
  which waits for every copy in flight and copies host memory. That cost is
  not measured: the benchmark's layers are all the same size.
- Eager allocation moves page-locking into setup but does not make it
  cheaper (about 0.3 ms per MiB either way).
- Automatic prefetch and its write-behind are best effort: `ensure_resident`
  succeeds once the tensors it was asked for are resident. A failure after
  that is only counted, in `Stats::prefetch_failures`, or in
  `Stats::write_behind_skipped` for lack of host memory; a prefetch that
  finds no room is not counted. A copy that was started and then fails is
  reported by the next `ensure_resident` of that tensor, which leaves it
  spilled.
- No test makes a real copy fail; that needs a faulting device.
- A tensor that a kernel may still be writing, such as the output of a queue
  not yet waited for, is not copied to the host: an eviction or `write_back`
  that needs the copy fails with `TierError::Device` until the writer has been
  waited for, and a write-behind only counts the failure. `estimate` does not
  see kernels in flight, so it does not predict this.
- The trace holds `Config::trace_capacity` events (a million by default).
  Later ones are only counted (`Trace::dropped`, and in the Chrome export)
  until `clear_trace`.
- Softmax and RMSNorm need a row to fit in one tile (at most 16,777,216 columns): in
  cutile 0.4 a block can only store its own tile, so a row cannot be reduced
  across blocks. The first call's compile time grows with the row width
  (0.20 s for a 4096-element tile, 0.80 s for 32,768).
- The kernels write F32 for BF16 input; there is no BF16 output.
- An `inf` or NaN in one token does not reach earlier tokens, or elements
  that do not read it, but it does reach later ones that read it (a bad key or
  value in attention and in the delta rule, the next three rows of the
  convolution). `causal_conv_silu` and the `v` input of
  `grouped_causal_attention` turn an `inf` into NaN, not `inf`: they take a
  second matrix product on a flag of where the bad values are, because
  `0 * inf` is NaN. Checked with one bad element at a time, `inf` or NaN, in
  `tilekernels/tests/delta.rs` and `attention.rs`: all three kernels at 8
  tokens; at 129 tokens, attention with it in token 3, 70 or 128, the
  convolution in token 62 (read across a block boundary) and the delta rule in
  a key at token 70. A very large finite value (3e38) in the convolution input
  or in attention's `v` is not taken for a bad one. Other lengths were not
  checked with bad values.
- The F32 linear layer reaches 1.8 TFLOP/s against about 26 for BF16 input
  on the same shape.
- The linear layer pads a short input to a 16-row tile, so `m = 1` uses a
  sixteenth of each block's work.
- Gather takes `i32` ids only: cutile 0.4 cannot narrow `i64` to `i32` in a
  kernel. An id outside the table gives a row of zeros, not an error.
- Gather needs the whole table on the device; the manager moves whole
  tensors, so it cannot keep only the rows in use resident. (ARC's
  `Embedding::HostRows` reads the rows on the host instead of gathering.)
- The gather benchmark reads the same rows on every call, so it may measure
  a cache-warm gather.
- `kernelbench` cases are not comparable with each other to better than
  about 35%: one case of the RMSNorm run was 35% faster than another doing
  the same work, on the GPU and on the CPU alike. Only a case's own spread
  (min to max) is narrow.
- No benchmark runs these kernels on managed tensors; only tests do. Softmax
  on its own has not been run on them (attention has its own inside the
  kernel).
- `arcmodel` runs the trunk, the three signal heads and the question head. The
  vision tower and the routing heads load but do not run. The signal heads'
  activation (ReLU) is inferred from the published results, not published.
- The question head has no published goldens: it is checked only against a
  reference of the same formula (see "The question head"). It does not render
  a question, and each question runs the whole conversation again.
- The trunk and the question head take one sequence of 1 to 512 token ids,
  with no batching and no KV cache. There is no tokenizer. Rayline's published
  limit is 32,768; nothing over 512 has been run
  ([issue #34](https://github.com/JuL-sezaR/rustile/issues/34)).
- Full attention (layers 3, 7 and 11, and 15, 19 and 23 in the question head)
  reads every earlier token for every token, so its work grows with the square
  of the sequence length.
- The trunk keeps ARC's weights in BF16 (two small tensors per linear
  attention layer are F32) and computes activations in F32. It was compared
  with an F32 reference on inputs of 23, 321 and 512 tokens (layer by layer
  only at 23), and through the signal heads on all 26 published requests (23
  to 274 tokens); not with a BF16 run.
- The timings of ARC here are of the trunk (and of its layers 0 to 11 alone)
  and of the whole question path, each under a budget, at 64 and 512 tokens
  (layers 0 to 11 at 64 only): 2 or 3 processes per table, 20 timed requests
  each, all on one laptop on 2026-12-24 with 2.4 to 3.0 GiB of its GPU in use by
  other programs. There is no whole-model number.
- **Those timings are out of date.** They were taken when a pass waited for every
  kernel and for a zero-fill of every output, and multiplied its matrices in
  F32. An agent's run on 2026-12-26, before and after in turns, measured 31 to 63%
  less time in all 36 configurations, for example 40.0 to 15.7 ms for the trunk
  at 64 tokens with room for everything
  ([log](docs/experiments/milestone-2.5-log.md)). The tables stay as they are
  until the user has run them again.
- The accuracy tables of ARC were also made with the F32 product. With
  `linear_bf16w_split` the largest differences are 4.0e-6 for the trunk, 3.8e-6
  for the signal heads and 5.5e-6 for the question's logits, against the same
  limit of 1e-4.
- A pass launches one kernel per step. A decoder layer now waits once for all
  of its kernels and fills no output first; the embedding, the final norm and
  the heads still wait for each call. A layer's intermediate tensors stay
  allocated until that wait, outside the manager's budget. The peak of the
  device's used memory was the same at 64 tokens and 32 MiB higher at 512,
  sampled every 100 ms.

## Building

Requires an NVIDIA GPU and CUDA toolkit supported by `cutile` 0.4. The cutile
crates are pinned exactly in the workspace `Cargo.toml` because they are pre-1.0.

```sh
cargo test -p tiermem       # runs on the GPU
cargo test -p tilekernels   # runs on the GPU
cargo test -p weights       # runs on the GPU; the header tests do not need one
# ARC's real files, downloaded as in docs/design/arc-weights.md:
ARC_DIR=$HOME/models/arc-1.0-20261111 \
  cargo test --release -p weights --test arc -- --ignored
cargo test -p arcmodel      # the unit tests; they do not need a GPU
# The trunk against the reference: see "Running ARC 1.0's trunk".
# The question head against its reference: see "The question head".
```
