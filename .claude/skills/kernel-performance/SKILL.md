---
name: kernel-performance
description: Speed up or analyse Rustile's cuTile GPU kernels (softmax, linear, attention, gated_delta and others). Always load for any "too slow" or "where is the time going" question here, together with any debugging skill. Use when a kernel is slow, for tile size, occupancy or latency choices, reading nsys or benchmark timings, or JIT compile time.
---

# Kernel performance in Rustile

## Rules

- **The user runs the benchmarks.** Give the exact commands and say what result
  would confirm or refute the idea. Do not run `kernelbench`, `trunkbench`,
  `questionbench` or `overbudget`.
- Label each claim **measured** (with the run it came from), **expected** (from
  an argument) or **untested**. Never give a speed-up figure nobody measured.
- A change that alters results is a bug: the CPU reference tests must pass first.

## Find what bounds it before changing it

Count, per launch: bytes read and written, floating-point operations, number of
blocks, and launches per call. Then:

| Symptom | Likely bound | Look at |
|---|---|---|
| Time flat as input shrinks | launch and host overhead | launches per call, `.sync()` between kernels |
| Time follows bytes, little math | memory bandwidth | repeated loads of the same data, element type |
| Time follows FLOPs | compute | `mma` tile shape, work done on padding |
| Only the first call is slow | JIT compile | tile size, number of distinct shapes |
| Work grows faster than data | the algorithm | e.g. causal attention walks key blocks `0..=p` |

Padding costs real work: a tile much larger than the data computes zeros.

## Levers in 0.4.0

- Tile shape, in `tilekernels/src/tiles.rs`. Only sizes already compiled and
  tested; larger tiles can exhaust host memory in `ptxas`. A default changes only
  if another shape is faster by more than the ±10% run variance.
- `CompileOptions::new().occupancy(n)` and `max_divisibility(n)`.
- `Latency<N>` on raw pointer loads and stores.
- `cutile::tune` exists for searching configurations; Rustile does not use it.

Check any other knob in the pinned source first: the TileGym skills describe
Python cuTile, whose options do not carry over by name.

## Measuring

Release profile only: debug builds compile kernels unoptimised.

```sh
cargo run --release -p tilekernels --example kernelbench -- <softmax|rmsnorm|gather|linear> [--runs N] [--reps R] [--rounds N] [--order reverse] [--clocks]
cargo run --release -p tilekernels --example kernelbench -- <kernel> --first-call [--processes N]
```

`kernelbench` times whole calls, not kernel time, and covers only those four
kernels. ARC's trunk is timed by `arcmodel/examples/trunkbench.rs`; keep its
trunk-only numbers separate from whole-model numbers.

Attention, the convolution and `gated_delta` have no benchmark of their own.
Profile a release test binary with `nsys`, naming one test with `--exact`.

For time per kernel, `nsys` works here (verified on `vecadd`):

```sh
/usr/local/cuda-13.3/bin/nsys profile -o /tmp/trace --force-overwrite=true <release binary>
/usr/local/cuda-13.3/bin/nsys stats --report cuda_gpu_kern_sum /tmp/trace.nsys-rep
```

Hardware counters (`ncu`) fail with `ERR_NVGPUCTRPERM` until the user allows
them in the NVIDIA Control Panel on Windows.

Change one thing at a time, and compare before and after on the same machine
state (laptop GPU: clocks move; `--clocks` shows them).
