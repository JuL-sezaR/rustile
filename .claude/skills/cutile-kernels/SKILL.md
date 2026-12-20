---
name: cutile-kernels
description: Write or change cuTile Rust GPU kernels in Rustile. Use for anything touching tilekernels, #[cutile::entry], tiles, partitions, kernel launches, CompileOptions, kernel compile errors, or running a kernel on tiermem tensors, even if "cuTile" is not said.
---

# cuTile kernels in Rustile (cutile 0.4.0)

## Check the API first

cuTile is pre-1.0 and `Cargo.toml` pins `=0.4.0`. Names from memory, from the
online book (newer releases), from Python cuTile or from CUDA C++ are often
wrong here. Before using a call, find it in the pinned source:

```sh
grep -n "fn NAME" ~/.cargo/registry/src/*/cutile-0.4.0/src/_core.rs
```

`cutile-0.4.0/tests/` shows working uses. If it is not there, say that 0.4.0
does not have it; do not invent a substitute or upgrade the crate unasked.
See `references/api-0.4.md` for known limits and newer-version features.

## Where things live

| File | What |
|---|---|
| `tilekernels/src/kernels.rs` | every `#[cutile::entry]`, inside one `#[cutile::module]` |
| `tilekernels/src/<op>.rs` | safe host wrapper: shape checks, tile choice, launch |
| `tilekernels/src/tiles.rs` | tile-shape rules, pure functions with unit tests |
| `tilekernels/src/reference.rs` | CPU reference for every kernel |
| `docs/design/kernels.md`, `arc-forward.md` | why each shape and limit exists |

A new kernel follows the same split: entry, wrapper returning
`Result<_, KernelError>` that rejects bad shapes before launching, tile rule,
CPU reference, test. Softmax (`softmax.rs` plus its two entries) is the
smallest complete example.

## Behavior that surprises

- Every tile dimension is a positive power of two; at most 16,777,216 elements.
- Reads through `partition`, `load_like` and padded views give **0** past the end
  of a tensor, and stores past the end are **dropped**. A wrong index gives wrong
  numbers, not a crash. Raw pointer access has no such padding.
- Padding zeros take part in reductions. Mask them when they matter (softmax
  replaces them with `-inf`).
- With a direct partition a block can store only its own tile, so a row reduction
  needs the whole row in the tile. A mapped partition with an `OWNED` axis lets
  one block loop over and store many tiles (`gated_delta`).
- `0 * inf` is NaN: an `mma` against a zero or one-hot matrix can spread one bad
  value to unrelated rows. Use `select` where that matters.
- `.generics(..)` is positional: the element type name (`E::DTYPE.as_str()`)
  first, then each const generic as a string.
- `.sync()` returns after the kernel has finished.
- `unsafe` entries and calls (gather views, raw pointers) need a safety comment
  saying who keeps the memory alive and unaliased.

## Tile sizes and compile memory

`ptxas` memory grows steeply with tile size. A few-hundred-token tile has used
all 31 GiB of the development machine, and `cargo test` builds in debug, where
cuTile adds device debug information (the 64 × 256 attention kernel then needed
over 12 GiB).

- Do not compile a tile larger than the limits in `tiles.rs` (`SEQUENCE_TILE`,
  `MAX_HEAD`, `MAX_DELTA_HEAD`). Longer input means more blocks or loop rounds.
- A kernel with a loop over large tiles needs
  `CompileOptions::new().device_debug(false)`, as `attention.rs` and `delta.rs`
  do. Most kernels do not set it.
- Run every cargo command that can reach a kernel under the guard, from the repo
  root. It exits 99 if it had to kill the build:

```sh
.claude/skills/cutile-kernels/scripts/guard.sh cargo test -p tilekernels
```

Give each worktree or copy of the repo its own target directory. With a shared
`CARGO_TARGET_DIR`, cargo can reuse another copy's build, and a test then reports
on code that is not yours.

## With tiermem

Make tensors resident, then borrow them for the launch:

```rust
mgr.ensure_resident(&[a])?;
let out = tilekernels::gather(mgr.tensor::<f32>(a)?, &ids)?;
```

Write results through `mgr.tensor_mut`, which marks the tensor dirty so that
eviction copies it back. `arcmodel/src/mlp.rs` shows a whole layer.

## Limits of the task

Run no benchmarks: give the user the commands. A kernel task does not redesign
`tiermem` or move module boundaries. README states only what is implemented and
measured; ideas go to `NOVELTIES.md`.

For tests and debugging use `kernel-verification`; for speed,
`kernel-performance`. `references/cuda-oxide.md` covers the thread-level (SIMT)
alternative, which Rustile does not use.
