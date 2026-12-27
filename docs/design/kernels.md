# Design: four tile kernels and the manager changes they need

Written 2026-11-13 (design phase). This is a spec to implement from, one step
at a time. It is not a result: nothing here is measured, and nothing from it
goes into the README until the step that implements it has numbers.

Rules for whoever implements a step:

- Implement exactly one step from "Steps" below, in order. Do not redesign.
- If something here is wrong, unclear or does not compile as written, stop,
  write the question under "Open questions" at the end, and hand back.
- The project ground rules apply: medians of 5 runs after a warmup, no claim
  inside ±10%, the README only gets what is implemented and measured, small
  commits, a test for every behavior change, and if `cutile` 0.4 cannot
  express something, write down what is missing instead of working around it.
- Do not touch `NOVELTIES.md`. Do not pick a model for Milestone 2. The
  shapes used in tests and benchmarks below are arbitrary sizes, not a
  model's.
- Run only the tests of the step while working, and the full suite
  (`cargo test --workspace`) once before committing.
- Do not run `kernelbench` or `overbudget`, not even once with `--runs 1` to
  see that it starts. Hand over the command; the user's run is the first run.
- Work on the `tile-kernels` branch. When a file is finished, commit it with
  a brief, simple message and push the branch. Do not push to `main` or open
  a pull request unless asked. Commit messages carry no `Co-Authored-By`
  line.
- A step that has a benchmark is two commits: the code and tests first, then
  the README once the user has pasted the numbers.

## Progress

| Step | State |
|---|---|
| 1 | Done, `ae60794`. |
| 2 | Done: code, tests, review fixes and README table. |
| 3 | Done: code, tests and README table. |
| 4 | Done: code, tests and README table. |
| 5 | Done: code, tests and README table. The tile sweep kept the default 64 × 64 × 32 (32 × 32 × 32 was 3% slower, 16³ and 64 × 64 × 64 about twice as slow). |
| 6 | Done: code, tests, benchmark (no change, counters identical) and README, on `manager-any-dtype`. |
| 7 | Done: code, tests, benchmark and README, on `register-host`. |
| 8 | Done: `tiermem/tests/kernels.rs` and the README sentence, on `register-host`. Reviewed with step 7 on 2026-11-29; the one fix required is in (step 7's element limit). |

## State on 2026-11-13

- `tiermem-arena-streams` is merged into `main` (PR #9, merge commit
  `6ce0ea2`); the working tree was clean and no branch is unmerged.
- Of the three model-independent parts of Milestone 2 step b (issue #4):
  - **Element types beyond `f32`: not done.** `Manager<T: DType>` holds one
    element type, so BF16, F32, F64, I64 and U8 tensors cannot share one
    budget. The host pool already hands out bytes, so only the manager needs
    to change. Designed in step 6.
  - **Registering from host memory: not done.** `register` takes a device
    tensor. Designed in step 7.
  - **Residency hints: done.** `Hint::{Pinned, Hot, Evictable}` with eviction
    ranks, tested by `evictable_goes_before_hot_and_pinned_never_goes` and
    `fails_when_only_pinned_tensors_remain`. One gap, left alone because
    nothing below needs it: a hint is fixed at registration.
- No kernel other than the benchmark's vector add exists in the repo.

## What cutile 0.4 can and cannot express

Checked on the development machine (RTX 5080 Laptop, CUDA 13.3, `tileiras`
bytecode versions 13.1 to 13.3) with a throwaway probe that compiled and ran
every kernel body in this document and compared it with a CPU loop. The probe
is not in the repository. Its results are quoted where they decide something;
they are single runs and are not benchmark numbers.

Facts the design rests on:

1. **Every tile dimension must be a positive power of two**, and a tile holds
   at most 16,777,216 elements (`cutile-ir` `verify_target.rs`).
2. **Reads past the end of a tensor are zero.** `x.partition(shape)`,
   `x.load_like(y)` and `x.load_tile(..)` build their view with
   `padding::Zero`.
3. **Stores past the end of the output are dropped.** A host-side
   `(&mut y).partition([bm, bn])` accepts a shape that is not a multiple of
   the tile, launches `ceil(M/bm) × ceil(N/bn)` blocks, and the last blocks
   write only the part that exists (cutile's own `slice_non_divisible` tests,
   and the probe).
4. **`mma` takes BF16, F32 or F64 operands.** BF16 and F32 operands with an
   F32 accumulator, and F64 with F64, all ran and matched the reference.
5. **`GatherScatterView` works on this toolchain** (it needs Tile IR 13.3).
   Its dense index is an element offset, not a tile index. With
   `padding::Zero`, an index outside the table (negative, or past the last
   row) reads zeros.
6. **Float conversion inside a kernel works** (`convert_tile` from BF16 to
   F32). A kernel generic over `E: ElementType` is instantiated by passing
   the type's name first in `.generics(..)`.
7. **`.sync()` returns after the kernel has finished** (it synchronizes the
   stream), so timing a `.sync()` call times the kernel.
8. First-call (JIT) time grows with the tile's element count: about 0.3 s for
   tiles up to 4096 elements, 0.9 s at 32,768 and 20 s at 262,144 (softmax
   probe, one run each).

What is missing. Per the ground rules these are written down, not worked
around:

- **I64 token ids cannot be narrowed inside a kernel.** The gather view takes
  a `Tile<i32>` index. `convert_tile::<i32, i64>` fails with
  `Conversion "i64" -> "i32" not yet implemented`, and
  `trunci(x, overflow::None)` fails with `missing attribute 'overflow' on op
  TruncI`. `trunci` with `overflow::NoSignedWrap` was not tried: it promises
  the value fits, which a kernel cannot promise for caller data.
  **Decision: `gather` takes `Tensor<i32>` ids only.**
- **A scalar broadcast to a shape written with a const generic does not
  type-check** in a generic kernel (`df.broadcast(shape![BM])` gives
  `Tile<f32, {[2]}>` against `Tile<f32, {[BM]}>`). Broadcasting to
  `y.shape()` works, which is what the kernels below do.
- **No reduction across tiles in one launch with a direct partition.** With
  one, a block can only store its own tile, so the row kernels here (softmax,
  RMSNorm) keep a whole row in one tile. See "Tile-shape rules" for the
  consequence. This is not so for a mapped partition: with an `OWNED` map axis
  a block owns that axis, walks its tiles in a loop and may store each one.
  `gated_delta` does that along the tokens.
- BF16 output is not designed: kernels that compute write F32 (or F64 for F64
  input). Converting F32 to BF16 on store was not probed.

`make_gather_scatter_view` and `load_gather_scatter_view_tko` are `unsafe`
functions of cutile's DSL. Using them is the documented way to gather in
cutile 0.4 (its own tests do), not a workaround. The safe host wrapper is
sound because both tensors are borrowed for the whole call, the call waits
for the kernel, and out-of-range lanes are padded instead of read.

## Layout

A new workspace crate, `tilekernels`, which depends only on `cutile`. The
kernels take `&Tensor<T>` and know nothing about tiermem; step 8 shows them
running on managed tensors.

```
tilekernels/
  Cargo.toml            name = "tilekernels", cutile.workspace = true,
                        edition/license from the workspace
  src/lib.rs            KernelError, the Float trait, re-exports
  src/tiles.rs          tile-shape rules (pure functions)
  src/reference.rs      CPU references (pure functions)
  src/kernels.rs        `#[cutile::module] pub(crate) mod entries` with every
                        DSL entry
  src/softmax.rs        one file per kernel (then rmsnorm.rs, gather.rs,
                        linear.rs): the public wrappers, the shape checks and
                        the `launch_*` functions that call `entries`
  tests/common/mod.rs   shared test helpers
  tests/softmax.rs, rmsnorm.rs, gather.rs, linear.rs
  examples/kernelbench.rs
```

Add `"tilekernels"` to `members` in the workspace `Cargo.toml`. BF16 is
`cutile::half::bf16`; do not add a `half` dependency.

### Common API

```rust
#[derive(Debug)]
pub enum KernelError {
    /// The arguments do not fit together. Nothing was launched.
    Shape(String),
    /// A cutile or CUDA failure, including a kernel that does not compile.
    Device(cutile::error::Error),
}
// Display, std::error::Error, From<cutile::error::Error>,
// From<DeviceError> (through cutile::error::Error, as tiermem's `dev` does).

/// Element types the computing kernels accept, with the type they write.
/// Sealed: implemented for bf16 (Out = f32), f32 (Out = f32), f64 (Out = f64).
/// The supertrait is in a module no other crate can name; it also carries the
/// crate-private launch methods (see "Common API" below).
pub trait Float: sealed::Launch<<Self as Float>::Out> {
    type Out: DType;
}
```

The first four kernels have two entry points: `name(..) ->
Result<Tensor<Out>, _>`, which allocates the output and calls the second, and
`name_into(y, ..) -> Result<(), _>`, which writes into a tensor the caller
owns. `_into` overwrites every element of `y` and does not read it. The
benchmark uses `_into` so that allocation is not timed.

No output is filled before its kernel runs (see "The queue"). The one fill
left is the zero bias `linear_into` allocates for `bias: None`, which the
kernel reads.

All tensors are 2-D (`[rows, columns]`) except vectors named below. A caller
with `[batch, seq, d]` reshapes to `[batch * seq, d]` first. Every wrapper
checks ranks and sizes before launching and returns `KernelError::Shape` with
a message naming the argument. A dimension of 0 anywhere is a `Shape` error.

Launch pattern (verified):

```rust
kernels::softmax_f32((&mut *y).partition([bm, bn]), x)
    .generics(vec![E::DTYPE.as_str().to_string(), bm.to_string(), bn.to_string()])
    .sync()
    .map(|_| ())?;
```

The kernels for F64 are separate, non-generic entries (`*_f64`), because the
accumulator type and the constants differ. A wrapper picks the entry for `E`
through a method on the sealed supertrait `sealed::Launch<O>`, one per
computing kernel, as step 2 did with `launch_softmax` (decision 1 under "Open
questions"). `O` is the output type. The trait lives in a module no other
crate can name, so the methods are crate-private and no other type can
implement `Float`; `Float` itself declares `type Out`, and requires
`sealed::Launch<<Self as Float>::Out>`, so `<E as Float>::Out`,
`<f32 as Float>::Out` and `E::Out` all work from another crate (a test in
`tests/float_out.rs` compiles them from outside). Steps 3 and 5 add
`launch_rmsnorm` and `launch_linear` there. Gather needs none: it has one
entry, generic over any `DType`.

### Tile-shape rules (`tiles.rs`)

`pow2(n)` is `n.next_power_of_two()`.

| Function | Result | Used by |
|---|---|---|
| `row_tiles(rows, cols) -> (bm, bn)` | `bn = pow2(cols)`; `bm = min(pow2(rows), clamp(4096 / bn, 1, 16))` | softmax, RMSNorm |
| `gather_tiles(n_ids, d) -> (bm, bd)` | `bd = min(pow2(d), 256)`; `bm = min(pow2(n_ids), 16)` | gather |
| `LinearTiles::for_shape(m, k, n)` | `bm = clamp(pow2(m), 16, 64)`, `bn = clamp(pow2(n), 16, 64)`, `bk = clamp(pow2(k), 16, 32)` | linear |
| `sequence_blocks(tokens) -> bt` | `bt = clamp(pow2(tokens), 16, 64)`; refuses over 512 (`MAX_SEQUENCE`) | the sequence kernels, see "Sequence lengths" |

Each returns `Err(KernelError::Shape)` if a tile would exceed 16,777,216
elements or a dimension does not fit in `i32`.

Why these shapes:

- Powers of two are required (fact 1). Sizes that are not tile multiples need
  no special code path: reads are zero-padded and stores are clipped (facts 2
  and 3). Each kernel section says why zero padding is harmless there, or how
  the padding is masked.
- **Row kernels** (softmax, RMSNorm) reduce over a whole row, and a block can
  only write its own tile. Splitting a row across blocks would make every
  block recompute the row's sum, so the tile spans the row: `bn = pow2(cols)`.
  `bm` rows share a block as long as the tile stays at 4096 elements or
  fewer, which is where the probe's first-call time was still about 0.3 s.
- **Gather** only copies, so its columns can be split: 256 columns by up to
  16 ids, again 4096 elements.
- **Linear** tiles are at least 16 on every axis, the smallest size the probe
  ran `mma` with. The output tile is at most 64 × 64 so a short input (a few
  rows) is not padded to a large tile of zero rows, and `bk` is at most 32 so
  the loop body holds two 64 × 32 operands. The probe ran 16 × 16 × 16 and
  32 × 64 × 32. **These defaults are a starting point. Step 5's benchmark
  sweeps the tile shape, and the default changes only if another shape is
  faster by more than the ±10% variance.**

### Sequence lengths (added 2026-12-20, issue #26)

The sequence kernels of ARC's layers are not among this document's four; they
are described in [arc-forward.md](arc-forward.md). Their tile rule is here.

They take 1 to 512 tokens (`MAX_SEQUENCE`). The token side of a tile stays at
`sequence_blocks(tokens)`, at most 64 (`SEQUENCE_TILE`), so a longer sequence
means more blocks or more loop rounds, not a larger tile. Each does that in
its own way:

- `grouped_causal_attention`: block `(p, head)` takes the queries from
  `p * bt` and walks the key blocks `0..=p`, carrying a running softmax (the
  largest score so far, the denominator and the unnormalised output). Its work
  therefore grows with the square of the length.
- `causal_conv_silu`: block `p` reads its own tile of rows and the one before
  (zeros for `p = 0`), through `[bt, bt]` band matrices. So a window is at most
  `bt + 1` tokens. ARC's is 4.
- `gated_delta`: a mapped partition with an owned token axis, one block per
  head, which carries the `[head, head]` state from tile to tile and stores
  each tile.

Host memory when compiling. In a debug profile cutile compiles with device
debug information and no optimisation. For the 64 x 256 attention kernel
`ptxas` then took over 12 GiB (it was stopped, still growing) against about
3 GiB without, and for `gated_delta` about 4 GiB per compile. Both launches
therefore set `CompileOptions::new().device_debug(false)`
(`attention.rs`, `delta.rs`). Measured on the development machine
(2026-12-19), largest single process.

### CPU references (`reference.rs`)

Plain single-threaded loops over slices, accumulating in `f64`, row-major.
They are the oracle for the tests and the naive baseline for the benchmark.
The caller converts stored values to `f64` first (`bf16::to_f64`,
`f32 as f64`), so the reference sees exactly the values the device sees.

```rust
/// Row-wise softmax of a `rows × cols` matrix.
pub fn softmax(x: &[f64], rows: usize, cols: usize) -> Vec<f64>;
/// y[i][j] = x[i][j] / sqrt(mean_j(x[i][j]^2) + eps) * gain[j]
pub fn rmsnorm(x: &[f64], gain: &[f64], rows: usize, cols: usize, eps: f64) -> Vec<f64>;
/// out[i] = table[ids[i]], or a row of `zero` when ids[i] is negative or
/// >= the number of table rows (`table.len() / d`).
pub fn gather<T: Copy>(table: &[T], ids: &[i32], d: usize, zero: T) -> Vec<T>;
/// y[i][j] = sum_p x[i][p] * w[j][p] + bias[j]; `w` is `n × k`.
/// Also returns scale[i][j] = sum_p |x[i][p] * w[j][p]| + |bias[j]|.
pub fn linear(x: &[f64], w: &[f64], bias: Option<&[f64]>, m: usize, k: usize, n: usize)
    -> (Vec<f64>, Vec<f64>);
```

Softmax subtracts the row maximum before `exp`, like the kernel.

### Test helpers (`tests/common/mod.rs`)

```rust
/// Deterministic values in [-1, 1): xorshift64 seeded with
/// seed.wrapping_mul(0x9E3779B97F4A7C15) | 1, steps `s ^= s << 13;
/// s ^= s >> 7; s ^= s << 17`, value ((s >> 40) as f32 / 16777216.0) * 2 - 1.
pub fn rnd(n: usize, seed: u64) -> Vec<f32>;
/// Uploads a host vector as a tensor of `shape`.
pub fn dev<T: DType>(v: Vec<T>, shape: &[usize]) -> Tensor<T>;   // copy_host_vec_to_device + reshape
/// Reads a tensor back.
pub fn host<T: DType>(t: &Tensor<T>) -> Vec<T>;                  // t.dup().to_host_vec().sync()
```

Tests run on the GPU, like `tiermem/tests/manager.rs`. Every numeric test
prints the largest error it saw, so a tolerance that is far too loose or
nearly violated is visible in the test output.

### Tolerances

`got` is the device result converted to `f64`; `want` is the reference.

| Kernel | Output F32 (input BF16 or F32) | Output F64 |
|---|---|---|
| softmax | `abs(got - want) <= 1e-6`, and each row sums to 1 within `1e-5` | `1e-14`, row sum within `1e-13` |
| RMSNorm | `abs(got - want) <= 1e-6 + 1e-5 * abs(want)` | `1e-12 + 1e-12 * abs(want)` |
| gather | bit-exact (`==`), all five element types | bit-exact |
| linear | `abs(got - want) <= 16 * 2^-24 * scale + 1e-30` | `16 * 2^-53 * scale + 1e-300` |

BF16 has no tolerance of its own. BF16 inputs are converted exactly to `f64`
for the reference, the kernel computes in F32, and a product of two BF16
values is exact in F32, so the F32 column applies. What BF16 loses is in the
inputs, before either side computes.

The probe's largest errors, for orientation: softmax `1.5e-8` (F32),
`1.6e-9` (BF16 in), `1.4e-17` (F64); RMSNorm `1.2e-7` (F32 and BF16 in),
`1.1e-14` (F64); linear `1.9e-6` with a scale of about 25 (F32), `9.5e-7`
(BF16 in), 0 (F64). If a tolerance in the table fails on correct-looking
output, that is an open question, not a number to loosen.

One such open question (2026-12-26, RTX 5080 Laptop, driver 621.47):
`linear::<bf16>` misses the linear limit on long rows whose terms share a
sign. With all-positive `x` and `w` the error is 2.3, 5.3 and 12.1 times the
limit at `k` = 1024, 2048 and 3584. It grows with `k`, and that kernel carries
one `mma` accumulator along the whole row; the likely cause is that the tensor
cores' accumulator truncates, which is inferred from the errors, not shown.
`linear_bf16w` (0.31 to 0.55 on the same rows) and `linear_bf16w_split`
(below) pass. Issue #42; the ignored test in `tests/same_sign.rs` fails until
it is fixed.

## The kernels

The bodies below compiled and ran in the probe. Copy them; rename freely.
All sit in one `#[cutile::module] mod kernels { use cutile::core::*; use
cutile::tileir::*; .. }`.

### Softmax

`softmax<E: Float>(x: &Tensor<E>) -> Tensor<E::Out>`, along the columns of a
`[rows, cols]` tensor. Tiles from `row_tiles(rows, cols)`.

The padded columns of the tile read as 0, and `exp(0 - max)` would be added
to the sum, so they are replaced by `-inf` first: `iota` gives the column
index, `lt_tile` against the real column count gives a mask, `select` applies
it. Padded rows compute garbage that the clipped store drops.

```rust
#[cutile::entry()]
fn softmax_f32<E: ElementType, const BM: i32, const BN: i32>(
    y: &mut Tensor<f32, { [BM, BN] }>,
    x: &Tensor<E, { [-1, -1] }>,
) {
    let tx: Tile<E, { [BM, BN] }> = x.load_like(y);
    let tx: Tile<f32, { [BM, BN] }> = convert_tile(tx);
    let n: i32 = x.shape()[1];
    let idx: Tile<i32, { [BN] }> = iota(shape![BN]);
    let nn: Tile<i32, { [BN] }> = n.broadcast(shape![BN]);
    let mask: Tile<bool, { [BN] }> = lt_tile(idx, nn);
    let mask: Tile<bool, { [BM, BN] }> = mask.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
    let ninf: Tile<f32, { [BM, BN] }> = constant(f32::NEG_INFINITY, shape![BM, BN]);
    let tx: Tile<f32, { [BM, BN] }> = select(mask, tx, ninf);
    let mx: Tile<f32, { [BM] }> = reduce_max(tx, 1i32);
    let mx: Tile<f32, { [BM, BN] }> = mx.reshape(shape![BM, 1]).broadcast(shape![BM, BN]);
    let num: Tile<f32, { [BM, BN] }> = exp(tx - mx);
    let den: Tile<f32, { [BM] }> = reduce_sum(num, 1i32);
    let den: Tile<f32, { [BM, BN] }> = den.reshape(shape![BM, 1]).broadcast(shape![BM, BN]);
    y.store(num / den);
}
```

`softmax_f64` is the same with `f64` for `E` and `f32`, no `convert_tile`,
and `f64::NEG_INFINITY`. Generics: `[E, BM, BN]` and `[BM, BN]`. The probe
ran the generic entry with BF16 and the F64 entry; the F32 case ran as a
non-generic entry without the `convert_tile` line. `convert_tile` from F32 to
F32 does compile: the generic RMSNorm entry below ran with `E = f32`.

Element types: BF16 and F32 (output F32), F64 (output F64). I64 and U8 are
not accepted: `Float` is not implemented for them.

Tests (`tests/softmax.rs`), each against `reference::softmax` with the table's
tolerance:

- F32, sizes `(5, 1000)`, `(4, 64)` (exact tile), `(3, 65)` (one over),
  `(3, 63)` (one under), `(1, 1)` (result exactly 1.0), `(17, 7)` (more rows
  than `bm`), `(3, 4096)`. Inputs `rnd * 8`.
- BF16 input and F64, size `(5, 1000)`.
- Large values: a row holding `1e4`, `1e4 - 1`, `-1e4` gives finite results
  matching the reference (no overflow).
- `-inf` entries: a row with some `-inf` gives exactly 0 there and still sums
  to 1.
- Shape errors: a 1-D input, a 3-D input, and an `_into` output of the wrong
  shape each return `KernelError::Shape`.
- One `#[ignore]`d test, `wide_row`, size `(3, 248_320)`: run it once
  (`cargo test -p tilekernels --test softmax -- --ignored --nocapture`) and
  report its error and time in the step's hand-back. It is ignored because
  its first call took about 20 s in the probe.

Unspecified and untested: a row that is all `-inf` or contains NaN or `+inf`.

Benchmark baseline: `reference::softmax` on the same data.

### RMSNorm

`rmsnorm<E: Float>(x: &Tensor<E>, gain: &Tensor<E>, eps: f64) ->
Tensor<E::Out>`: `y[i][j] = x[i][j] * rsqrt(mean_j(x[i][j]^2) + eps) *
gain[j]`, with `x` `[rows, d]` and `gain` `[d]`. Tiles from
`row_tiles(rows, d)`.

Zero padding is harmless: padded columns add 0 to the sum of squares, and
the mean divides by the real `d`, read from `x.shape()[1]`. `gain` is loaded
as one zero-padded tile.

```rust
#[cutile::entry()]
fn rmsnorm_f32<E: ElementType, const BM: i32, const BD: i32>(
    y: &mut Tensor<f32, { [BM, BD] }>,
    x: &Tensor<E, { [-1, -1] }>,
    g: &Tensor<E, { [-1] }>,
    eps: f32,
) {
    let tx: Tile<E, { [BM, BD] }> = x.load_like(y);
    let tx: Tile<f32, { [BM, BD] }> = convert_tile(tx);
    let d: i32 = x.shape()[1];
    let df: f32 = convert_scalar(d);
    let ss: Tile<f32, { [BM] }> = reduce_sum(tx * tx, 1i32);
    let ss: Tile<f32, { [BM, BD] }> = ss.reshape(shape![BM, 1]).broadcast(y.shape());
    let dt: Tile<f32, { [BM, BD] }> = df.broadcast(y.shape());
    let et: Tile<f32, { [BM, BD] }> = eps.broadcast(y.shape());
    let inv: Tile<f32, { [BM, BD] }> = rsqrt(ss / dt + et, ftz::Disabled);
    let tg: Tile<E, { [BD] }> = g.partition(shape![BD]).load([0i32]);
    let tg: Tile<f32, { [BD] }> = convert_tile(tg);
    let tg: Tile<f32, { [BM, BD] }> = tg.reshape(shape![1, BD]).broadcast(y.shape());
    y.store(tx * inv * tg);
}
```

`rmsnorm_f64` is the same in `f64` without the two `convert_tile` calls. The
wrapper passes `eps as f32` to the F32 entry. This generic entry ran in the
probe with both F32 and BF16.

Element types: as softmax.

Tests (`tests/rmsnorm.rs`), against `reference::rmsnorm`, `eps = 1e-6`:

- F32, sizes `(7, 1000)`, `(4, 1024)` (exact), `(3, 1025)`, `(3, 1023)`,
  `(1, 1)`, `(33, 16)`. `x` and `gain` from `rnd` with different seeds.
- BF16 input and F64, size `(7, 1000)`.
- A row of zeros gives a row of exact zeros (`0 * rsqrt(eps) * g`).
- A gain of all ones on a row of constant `c` gives `c / sqrt(c^2 + eps)`.
- Shape errors: `gain` of the wrong length, `gain` 2-D, `x` 1-D, wrong
  `_into` shape.

Benchmark baseline: `reference::rmsnorm`.

### Embedding gather

`gather<E: DType>(table: &Tensor<E>, ids: &Tensor<i32>) -> Tensor<E>`:
`out[i] = table[ids[i]]`, with `table` `[v, d]`, `ids` `[n]`, output
`[n, d]`. Tiles from `gather_tiles(n, d)`.

Block `(p0, p1)` loads `bm` ids and copies columns `p1 * bd ..` of those
rows. Ids past the end of `ids` read as 0 (row 0 exists), and the rows they
produce are clipped. Columns past `d` read as zero and are clipped.

```rust
#[cutile::entry()]
unsafe fn gather<E: ElementType, const BM: i32, const BD: i32>(
    y: &mut Tensor<E, { [BM, BD] }>,
    table: &Tensor<E, { [-1, -1] }>,
    ids: &Tensor<i32, { [-1] }>,
) {
    let pid: (i32, i32, i32) = get_tile_block_id();
    let tid: Tile<i32, { [BM] }> = ids.partition(shape![BM]).load([pid.0]);
    let view: GatherScatterView<E, { [BM, BD] }, 0> =
        unsafe { make_gather_scatter_view(table, shape![BM, BD], padding::Zero) };
    let (t, _tok): (Tile<E, { [BM, BD] }>, Token) = unsafe {
        load_gather_scatter_view_tko(
            &view, tid, pid.1 * BD, new_token_unordered(),
            ordering::Relaxed, scope::TileBlock,
        )
    };
    y.store(t);
}
```

The host wrapper is a safe function; its `unsafe` block around the launch
carries a `// SAFETY:` comment with the argument from "What cutile 0.4 can
and cannot express".

Element types: any `DType`; tested for BF16, F32, F64, I64 and U8 (all five
ran bit-exact in the probe). Ids: I32 only (see the missing-API list).

**An id outside `0..v` gives a row of zeros**, not an error: the ids are on
the device and checking them would cost a copy back. This is documented on
the function and tested.

Tests (`tests/gather.rs`), against `reference::gather`, bit-exact:

- F32, `v = 50`, `d = 100`, 13 ids `(i * 17 + 3) % v`, table value
  `row * d + col`; again with explicit tiles `(4, 32)`, `(1, 128)` and
  `(16, 16)` through a `gather_into_with_tiles` that the public functions
  call.
- BF16, F64, I64, U8 with the same ids.
- `d` of 256 (exact), 257, 255, 1; `n` of 1, 16, 17.
- Repeated ids, the first row and the last row.
- Ids `-1` and `v` give zero rows; the rows around them are right.
- Shape errors: `ids` 2-D, `table` 1-D, wrong `_into` shape.

Benchmark baseline: `reference::gather`.

### Linear

`linear<E: Float>(x: &Tensor<E>, w: &Tensor<E>, bias: Option<&Tensor<E::Out>>)
-> Tensor<E::Out>`: `y[i][j] = sum_p x[i][p] * w[j][p] + bias[j]`, with `x`
`[m, k]`, `w` `[n, k]`, `bias` `[n]`, output `[m, n]`. `linear_into` takes
the same plus `y` and a `LinearTiles { bm, bn, bk }`; `linear` uses
`LinearTiles::for_shape`.

`w` is `[n, k]`, one row per output, which is how weight files store a linear
layer. The kernel transposes each weight tile as it loads it, so no
transposed copy of the weight is ever made.

The loop over `k` runs `ceil(k / BK)` times. The last `x` tile and the last
`w` tile are both zero-padded along `k`, so the padding adds 0. Padded rows
and columns of the output are clipped. With `bias: None` the wrapper passes a
zero tensor of `[n]` that it allocates for the call (documented; a caller who
minds allocates one zero bias and reuses it). `linear_bf16w`, added for ARC,
does not: with no bias it launches `linear_mixed_f32_no_bias`, which has no
bias term.

```rust
#[cutile::entry()]
fn linear_f32<E: ElementType, const BM: i32, const BN: i32, const BK: i32>(
    y: &mut Tensor<f32, { [BM, BN] }>,
    x: &Tensor<E, { [-1, -1] }>,
    w: &Tensor<E, { [-1, -1] }>,
    b: &Tensor<f32, { [-1] }>,
) {
    let part_x = x.partition(shape![BM, BK]);
    let part_w = w.partition(shape![BN, BK]);
    let pid: (i32, i32, i32) = get_tile_block_id();
    let k: i32 = x.shape()[1];
    let nk: i32 = ceil_div(k, BK);
    let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
    for i in 0i32..nk {
        let tx: Tile<E, { [BM, BK] }> = part_x.load([pid.0, i]);
        let tw: Tile<E, { [BN, BK] }> = part_w.load([pid.1, i]);
        let twt: Tile<E, { [BK, BN] }> = tw.transpose();
        acc = mma(tx, twt, acc);
    }
    let tb: Tile<f32, { [BN] }> = b.partition(shape![BN]).load([pid.1]);
    let tb: Tile<f32, { [BM, BN] }> = tb.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
    y.store(acc + tb);
}
```

`linear_f64` is the same with `f64` throughout (the probe ran it without the
bias lines; add them as above). Generics: `[E, BM, BN, BK]` and
`[BM, BN, BK]`. The generic entry ran in the probe with F32 and BF16.

Element types: BF16 and F32 (output and bias F32), F64 (output and bias F64).

Tests (`tests/linear.rs`), against `reference::linear` with the scaled
tolerance:

- F32 with default tiles, sizes `(m, k, n)`: `(37, 100, 70)`,
  `(64, 32, 64)` (exact), `(65, 33, 65)`, `(63, 31, 63)`, `(1, 1, 1)`,
  `(1, 1024, 16)`, `(200, 8, 3)` (`k` below `bk`).
- F32 `(37, 100, 70)` with explicit tiles `(16, 16, 16)` and `(32, 64, 32)`.
- BF16 input and F64, `(37, 100, 70)`.
- `bias: None` equals a zero bias; a non-zero bias is added.
- An identity weight (`n = k`, `w = I`) with no bias returns `x` exactly
  (F32).
- Shape errors: `w` columns differ from `x` columns, bias of the wrong
  length, bias 2-D, wrong `_into` shape, a tile that is not a power of two.

Benchmark baselines: `reference::linear`, and the kernel itself at tiles
`(16, 16, 16)` as the naive tile shape.

#### `linear_bf16w_split`

`linear_bf16w_split(x: &Tensor<f32>, w: &Tensor<bf16>,
bias: Option<&Tensor<f32>>) -> Tensor<f32>`, also on `Queue`: the same
operation, shapes, tiles (`LinearTiles::for_shape`) and limit as
`linear_bf16w`, from three BF16 `mma`s where that one has one F32 `mma`, so
the products run on the tensor cores. The bits differ from `linear_bf16w`'s.
The entries are `linear_split` and `linear_split_no_bias`. `arcmodel` calls
it for all of its linear layers since 2026-12-26.

**The split.** Clearing the low 16 bits of an `f32` leaves 8 significant bits
and the same exponent range, which `bf16` holds exactly. Each `x` tile is cut
into three such pieces inside the kernel: `high` from `x`, `mid` from
`x - high`, and `x - high - mid`. For `|x| >= 2^-110` they are exact and add
up to `x`, all have the sign of `x` and none is larger than `x`. So each
product with a `bf16` weight is exact in F32, and no partial sum of the three
overflows before the whole does. A non-finite `x` stays whole in `high`, with
the other two pieces 0. Rounding to nearest instead would need a clamp to
keep `f32::MAX` finite and can overflow a partial sum; `ftof` with
`rounding::Zero` to `bf16` is rejected by Tile IR 13.3, hence the bit mask.

**The accumulation.** With one accumulator carried along the row, the error of
same-sign rows grows with `k` (likely because the tensor cores' accumulator
truncates; inferred, not shown). So each `k` tile gets its own accumulator
from zero (`x3`, then `x2`, then `x1`), and the tiles are added in F32 with
Knuth's two-sum, which carries what each addition rounds away. Measured with a
throwaway probe of the variants on all-positive rows at `k = 3584`, as error
over the limit: one accumulator along the row 42, an accumulator per tile
added plainly 0.70, with the two-sum 0.10
([raw](../benchmarks/2026-12-26-m2.5-split-variants.txt)). Of the three,
`tests/same_sign.rs` runs only the built kernel.

**The ends of F32.** Where a running sum of the tile sums passes `f32::MAX`,
also by rounding up, the result is `inf` although the whole sum may be finite;
`linear_bf16w` gave `inf` on the same rows (`tests/linear_split.rs`), so the
sums are not scaled to avoid it.

This is held by tests, not proved: what the tensor cores' accumulator does is
not documented. Non-finite weights are out of scope and nothing checks for
them: a zero piece times an `inf` weight gives NaN, where `linear_bf16w` gives
`inf`.

Tests (`tests/linear_split.rs`, `tests/same_sign.rs`, and the bit tests of
`tests/queue.rs`): the reference at the tile edges and at ARC's row lengths,
with and without bias; negative, cancelling and wide-range rows; a same-sign
row of `k = 16384`; an identity `w`, which returns `x` bit for bit only if all
three pieces arrive; `inf`, NaN and `f32::MAX` in `x`; and sums at the ends of
F32 over several `k` tiles.

## The queue (`src/queue.rs`, Milestone 2.5)

`one_wait(|queue| ..)` runs kernels on one stream and waits for them once,
when the body is done: on success, on an error and on a panic. `Queue` has a
method for every kernel ARC's decoder layers use; the free wrappers call them
with a queue of their own, so there is one copy of each check and launch.
`arcmodel` puts a whole decoder layer on one queue.

**Every element of an output must be stored.** A queue's outputs, and those
of the other allocating wrappers, start uninitialized. With a direct partition
the grid is `ceil(shape / tile)` per axis and each block stores its own tile,
clipped, outside any branch, so the tiles cover the tensor. `gated_delta`,
with a mapped partition, stores every chunk of every head. A new kernel has to
keep this, or be given a filled output. An output with no elements is a
`Shape` error.

Why not waiting is safe (cutile and cuda-async 0.4.0, read in their source):

- A launch registers every tensor argument with the execution context, which
  keeps the memory allocated and refuses a conflicting access from another
  stream until the context is finished or dropped. So dropping an intermediate
  frees nothing early, and reading an output on the host before the wait is an
  error, not a race.
- Dropping a context waits for its stream, and keeps the memory if it cannot.
- The refusal is cutile's, for accesses made through it. `tiermem`'s copy to
  the host takes cutile's read access too, so **a result is given to a
  `tiermem::Manager` only after the wait**: until then the copy, to evict it or
  to write it back, fails with `TierError::Device` and the tensor stays
  resident. A raw copy from a tensor's pointer by other code is not checked;
  that code has to wait first.
- The queue owns its context until it has waited, and returns nothing if the
  wait failed. `Queue::wait` synchronizes and starts a new context, which is
  what releases the registrations.
- `DeviceOp::async_on` is not used: it releases them as soon as the work is
  submitted, and a tensor's memory is freed on a stream of its own.

Weights are borrowed for the whole `one_wait` call, so a `tiermem::Manager`
whose tensors a queue reads cannot be called mutably before the wait. The
other arguments are not tied that way: a managed tensor passed as one must not
be evicted before the wait.

`tests/queue.rs` and `arcmodel/tests/waits.rs` run the present code three ways
and compare the results bit for bit: with outputs filled with zeros and a wait
after every step, as production does, and with outputs filled with NaN. They
show that results do not depend on an output's initial contents or on waiting,
and the NaN run is what shows an element no kernel stored. They do not run the
code from before the queue. Equality with it was checked by running
`arcmodel/examples/outputbits.rs` (the trunk, the signal heads and the question
path) on `41325ca` and on `a0d48b8`, whose hash lines are the same:
`docs/benchmarks/2026-12-26-m2.5-41325ca-outputbits.txt` and
`docs/benchmarks/2026-12-26-m2.5-a0d48b8-outputbits.txt`.

`tilekernels::testing` holds the switch between the three ways; it is hidden
and not part of the API.

## The benchmark (`examples/kernelbench.rs`)

`cargo run --release -p tilekernels --example kernelbench -- <kernel>
[--runs N] [--reps R]`, where `<kernel>` is `softmax`, `rmsnorm`, `gather` or
`linear`. Defaults: `--runs 5`, `--reps 20`. Each step adds its subcommand.
With `--first-call [--processes N]` (default 5) it measures first calls
instead, see below.

Before anything is timed, a throwaway kernel (F32, a 1 × 1 tile, which no
case uses) is compiled and launched, so that cutile's one-time check of the
toolchain, done when the first kernel of a process is compiled, is not part
of any case. Each step's example keeps the throwaway kernel valid by
launching one of its own kernels at a 1 × 1 tile.

For each case of the kernel:

1. Build the inputs on the host with the same xorshift generator as the
   tests, upload them, and allocate the output. Not timed.
2. **Warmup**: one `_into` call, which includes the JIT. It is not reported
   here (see "First call" below).
3. **Latency**: `runs` measurements. One measurement is the wall time of
   `reps` consecutive `_into` calls divided by `reps`. A call is the whole
   `_into`: argument checks, kernel cache lookup, launch, and waiting for the
   stream (fact 7). It is not kernel time, and the README must not call it
   that.
4. **CPU**: one unreported warmup call of the reference, then `runs` timed
   calls on the same data, already converted to `f64` (the conversion is not
   timed).
5. Print one line per case:

```
softmax f32 4096x1024 tiles 4x1024: latency 0.123 ms/call (min 0.120, max 0.140) | cpu 45.6 ms (min 45.1, max 47.0)
```

(The numbers in that line are placeholders that show the format.) `latency`
and `cpu` are medians. Nothing is excluded except the warmups named above. The
output of the last GPU call is checked against the reference with the test
tolerance, and a mismatch prints `MISMATCH <case>: ...` and makes the
example exit non-zero. A NaN in the result is a mismatch.

**First call.** A compile happens once per process, so it is measured over
processes: `--first-call` starts `--processes` copies of the program, each of
which times only the first call of every case (after the throwaway kernel),
and prints one line per case with the median, min and max over the
processes:

```
softmax f32 4096x1024 tiles 4x1024: first call 0.22 s (min 0.20, max 0.30) over 5 processes
```

**Comparing cases.** Cases have differed by more than their own min-to-max
spread (issue #12). Three options of the latency mode are there to find out
why. They are refused with `--first-call`.

- `--order forward|reverse` (default `forward`): `reverse` runs the cases, and
  the tiles of each linear case, last to first, so the result lines come out in
  the opposite order.
- `--rounds N` (default 1): the whole list runs `N` times in the same process,
  each round under a `# round i of N` line, so a case can be compared with
  itself. cutile caches kernels per process, so only the first round's warmups
  should compile; this has not been observed.
- `--clocks`: before each case's warmup and after its result line, outside
  every timer, one `nvidia-smi` sample of the SM clock, memory clock, power
  draw, temperature and performance state:
  `clocks: 2100 MHz, 8001 MHz, 80.00 W, 55, P0 (before <case> tiles <t>)`
  (placeholder numbers), or `clocks: unavailable (...)` if `nvidia-smi` fails.
  These are samples between cases, not during them: the GPU may change its
  clocks in between.

Cases:

| Kernel | Cases |
|---|---|
| softmax | F32 `4096 × 1024`; F32 `16 × 32768`; BF16 `4096 × 1024` |
| rmsnorm | F32 `4096 × 1024`; BF16 `4096 × 1024`; F32 `4096 × 1000` |
| gather | F32 and BF16, table `65536 × 1024`, 4096 ids `(i * 7919) % 65536` |
| linear | F32 and BF16 `(m, k, n) = (256, 1024, 4096)`; F32 `(100, 1000, 3000)`; F32 `(1, 1024, 4096)`; and F32 `(256, 1024, 4096)` at tiles `(16, 16, 16)`, `(32, 32, 32)`, `(64, 64, 32)`, `(64, 64, 64)` |

The example's argument parsing and its median function have unit tests, like
`overbudget` (`[[example]] name = "kernelbench" test = true` in
`tilekernels/Cargo.toml`).

What a README table for a kernel step contains: the cases as rows; latency
per call and CPU median as columns, and the first call (median and range over
5 processes) in the same table or one beside it; the date, GPU and "median of
5 after a warmup call, 20 calls per measurement" in the caption, and a
sentence saying what a call includes. The "what
this shows" paragraph may say how the kernel compares with the single-threaded
CPU loop, and must say that the CPU loop is a naive baseline, not an
optimized library. Tile-shape or element-type differences inside ±10% are
reported as no difference.

## Manager changes (tiermem)

### One manager for every element type (step 6)

Branch: start from `main` (a new branch, say `manager-any-dtype`); step 6
does not touch `tilekernels`, so it does not depend on any open pull request.

`Manager<T>` becomes `Manager`. The methods that touch a tensor take the
element type instead. `Backing<T>` stays a public generic enum, because the
caller's rebuild closure is typed.

```rust
use cutile::DTypeId;   // not in cutile's prelude

impl Manager {
    pub fn register<T: DType>(&mut self, tensor: Tensor<T>, hint: Hint) -> Result<TensorId, TierError>;
    pub fn register_reconstructible<T: DType>(&mut self, tensor: Tensor<T>, hint: Hint,
        rebuild: impl Fn() -> Result<Tensor<T>, Error> + 'static) -> Result<TensorId, TierError>;
    pub fn register_with<T: DType>(&mut self, tensor: Tensor<T>, hint: Hint, backing: Backing<T>)
        -> Result<TensorId, TierError>;
    pub fn unregister<T: DType>(&mut self, id: TensorId) -> Result<Option<Tensor<T>>, TierError>;
    pub fn tensor<T: DType>(&self, id: TensorId) -> Result<&Tensor<T>, TierError>;
    pub fn tensor_mut<T: DType>(&mut self, id: TensorId) -> Result<&mut Tensor<T>, TierError>;
    pub fn dtype(&self, id: TensorId) -> Result<DTypeId, TierError>;
    pub fn shape(&self, id: TensorId) -> Result<&[usize], TierError>;
    // everything else is unchanged
}
```

`dtype` and `shape` work for a tensor in any state (resident, loading,
spilled, dropped) and return `UnknownTensor` for an id that was never
registered or was unregistered. `Manager::new` is not generic. Update the
crate-level docs, which say a manager owns "device tensors", to say of any
element type.

**Errors.**

- New `TierError::WrongDType { id: TensorId, stored: DTypeId, requested: DTypeId }`,
  not recoverable (`is_recoverable` stays true only for the two budget
  errors). `Display`: `tensor {id:?} holds {stored}, not {requested}` (the
  `DTypeId` display is lowercase, like `f32`).
- **Check order** for `tensor`, `tensor_mut` and `unregister`: first
  `UnknownTensor`, then `WrongDType`, then (for `tensor` and `tensor_mut`)
  `NotResident`. The type is checked in every location, so a spilled tensor
  asked for as the wrong type is `WrongDType`, not `NotResident`. **Nothing
  may change before the check passes:** no `finish_save`, no `finish_load`,
  the clean host copy is kept, the entry stays registered. Compare
  `TypeId::of::<T>()` with a `TypeId` stored in the entry's table (below),
  not `T::DTYPE` alone, so two types that share a `DTypeId` could not be
  mixed up; report the two `DTypeId`s.
- `EntrySnapshot` gains `pub dtype: DTypeId`. `Snapshot`'s `Display` line
  becomes `  {id:?} {hint:?} {dtype} {mib} {device|off-device} last_use={n}`,
  the dtype right after the hint. No existing test matches this text.

**Element size and the budget.** A tensor's size is `tensor.num_bytes()`,
elements times `size_of::<T>()`, which the manager already uses. The budget,
the soft limit, the host limit and every `Stats` field stay in bytes, so a
`[1024]` BF16 tensor counts 2048 bytes and a `[1024]` F64 tensor 8192, and
they evict each other under the one budget. Nothing in the policy looks at
the element type. `HostPool` and `HostBlock` are already byte-based and
unaligned; they do not change.

**Internals.** These were compiled and run in a throwaway prototype on
2026-11-16 (outside the repository): all five element types, a copy to the
host and back through the erased types on the GPU, `downcast_ref`,
`Arc::get_mut` then `downcast_mut`, `Arc::downcast` then `Arc::into_inner`,
and `Box::downcast` for the reshape, all bit-exact. The manager itself was
not changed. Anything with the same public behavior is acceptable; this is
the shape that is known to compile:

```rust
type Erased = dyn Any + Send + Sync;

#[derive(Clone, Copy)]
struct DTypeOps {
    type_id: TypeId,
    id: DTypeId,
    elem_bytes: usize,                              // size_of::<T>()
    device_ptr: fn(&Erased) -> CUdeviceptr,         // downcast_ref::<Tensor<T>>().device_pointer().cu_deviceptr()
    alloc: fn(&ExecutionContext, usize) -> Result<Box<Erased>, DeviceError>,   // elements -> Tensor::<T>::uninitialized
    reshape: fn(Box<Erased>, &[usize]) -> Result<Arc<Erased>, Error>,          // Box::downcast, Tensor::reshape, Arc::new
}
fn ops<T: DType>() -> DTypeOps { /* non-capturing closures coerce to the fn pointers */ }
```

- `Entry` stores `ops: DTypeOps`. `Location::Device` holds `Arc<Erased>`
  that is always an `Arc<Tensor<T>>` (`Arc::new(tensor)` coerces).
  `Entry.backing` becomes a private erased enum: `Spill`, or
  `Reconstruct(Box<dyn Fn() -> Result<Arc<Erased>, Error>>)`, which
  `register_with` makes by wrapping the caller's closure
  (`move || Ok(Arc::new(f()?))`). A rebuilt tensor is not reshaped, as today.
- `alloc` keeps the existing `SAFETY` comment (every element is initialized
  by the copy before the submission completes). `Tensor::uninitialized(0)`
  panics (`assert!(len > 0)`), so the existing "cannot reload an empty
  tensor" error stays, checked before `alloc`.
- `tensor::<T>` is `downcast_ref`. `tensor_mut::<T>` does the checks, then
  `finish_save`, then drops the clean copy, then `Arc::get_mut(..).expect("no
  copy holds the tensor")` and `downcast_mut`. `unregister::<T>` does the
  checks, then the existing flow, then `Arc::downcast::<Tensor<T>>` and
  `Arc::into_inner`. The `expect`s on a downcast cannot fire once the
  `TypeId` check has passed.

**`copy.rs`.** A copy needs no element type, only bytes. All of these lose
their `<T>`:

- `SaveToHost { keep: Arc<Erased>, src: CUdeviceptr, bytes: usize, host:
  HostBlock }`. `execute` checks `host.bytes() == bytes`, calls
  `ctx.retain(keep)`, and copies with `memcpy_dtoh_async::<u8>(host.as_ptr(),
  src, bytes, ..)` (the count argument is a number of elements, so with `u8`
  it is `bytes`), skipping the call when `bytes == 0`, as today.
  `src` is `(ops.device_ptr)(&*keep)`, taken by the manager.
- `LoadFromHost { host: Arc<HostBlock>, ops: DTypeOps }`, `Output =
  Box<Erased>`: `elements = host.bytes() / ops.elem_bytes`, the empty check,
  `tensor = (ops.alloc)(ctx, elements)?`, `dst = (ops.device_ptr)(&*tensor)`,
  `ctx.retain(host)`, `memcpy_htod_async::<u8>(dst, src, host.bytes(), ..)`.
- **`impl_into_future!` and the `PendingLoad`/`PendingSave` aliases lose
  their `<T>` too.** `DeviceOp` requires `IntoFuture`, and the prototype did
  not compile until the macro was kept for the erased ops. `Started<Op>` and
  `Pending<Op>` stay generic over `Op`.
- The three places that reshaped a typed tensor after a load, `reload`,
  `start_prefetch` (the `Started::Done` case) and `finish_load`, call
  `(entry.ops.reshape)(boxed, &entry.shape)?` instead.

Not designed, because only the on-hold ARC files need them: tensors with no
elements and tensors of rank 0. Their behavior stays what it is today.

**Existing code to update.**

- `tiermem/tests/manager.rs`: four `Manager<f32>` annotations (`manager`,
  `reloaded_spill`, `big_manager`, `contents`) become `Manager`. The file has
  9 calls of `.tensor(`, 5 of `.tensor_mut(` and 23 of `.unregister(`; add
  `::<f32>` wherever inference no longer finds the type.
- **Trap, found in step 6:** `Manager<f32>` used to force every registered
  tensor to `f32`. Now an unconstrained float literal defaults to `f64`, and
  the code still compiles: `[7.0, 1.0].map(|v| m.register(api::full(v, ..)))`
  registered `f64` tensors in five tests (found by 8 failures that looked like
  prefetch bugs; the message was `WrongDType { stored: F64, requested: F32 }`).
  Write `7.0f32` in those arrays.
- `tiermem/examples/overbudget.rs` has no `Manager<..>` annotation. It has
  two calls, `mgr.tensor(id)?` (line 278) and `mgr.tensor_mut(id)?` (line
  282), which may need `::<f32>`.
- `tiermem/src/lib.rs`, `copy.rs`, `error.rs` as above.

**Tests** added to `tiermem/tests/manager.rs`. Build every tensor with
`api::copy_host_vec_to_device` (checked for all five element types; do not
rely on `api::full` for BF16, I64 or U8). Element `i` of a test tensor is
BF16 `bf16::from_f32(i as f32 * 0.37)`, F32 `i as f32 * 0.37`, F64 `i as f64
* 0.37`, I64 `i as i64 * 1_000_003 - 7`, U8 `(i * 31 % 251) as u8`. Use
`Policy::EvictLru` unless a test says otherwise.

- `mixed_dtypes_share_one_budget`: budget 8192 bytes; register a `[1024]` F32
  (4096) and a `[2048]` BF16 (4096), then a `[1024]` U8 (1024). The F32 (least
  recently used) is not resident; the BF16 and the U8 are; `evictions == 1`
  and `resident_bytes == 5120`.
- `spill_round_trip_per_dtype`, for each of the five types: shape `[6, 7]`,
  budget equal to one tensor's bytes. Register `a`, then a second tensor of the
  same type and shape (which evicts `a`), then `ensure_resident(&[a])`.
  `m.tensor::<T>(a)` read back (`to_host_vec`) equals the original values,
  and its shape is `[6, 7]`; `stats().reloads == 1` and `bytes_to_device`
  equals one tensor's bytes.
- `wrong_dtype_is_reported`: budget of two `[N]` F32 tensors. Register `a`, `b`,
  `c` (evicts `a`), `ensure_resident(&[a])` (reloads `a`, which keeps a clean
  host copy). Then `tensor::<f64>(a)`, `tensor_mut::<f64>(a)` and
  `unregister::<f64>(a)` each return `WrongDType { id: a, stored: F32,
  requested: F64 }`. Afterwards `a` is still registered and resident,
  `tensor::<f32>(a)` works, `host_bytes` is unchanged, and forcing `a` out
  again counts one `clean_evictions` (the clean copy survived `tensor_mut`).
  Then spill `a` and repeat `tensor::<f64>(a)` and `unregister::<f64>(a)`:
  both are `WrongDType`, not `NotResident`, and `a` stays registered.
- `dtype_and_shape_are_reported`: `dtype` and `shape` of a `[6, 7]` BF16
  tensor are `BF16` and `[6, 7]` while resident, while spilled, and for an
  unknown id `UnknownTensor`.
- `snapshot_reports_the_dtype`: under `Policy::Strict`, a failed registration
  returns `BudgetExceeded`, whose snapshot lists each entry with its `dtype`,
  and whose `Display` text contains `bf16` for a BF16 entry.
- `reconstructible_bf16_is_rebuilt`: `register_reconstructible` with a BF16
  tensor and a closure that makes the same BF16 tensor; force it out and back:
  `reconstructions == 1`, `bytes_to_host == 0`, `host_bytes == 0`, contents
  equal.
- `element_size_drives_eviction_count`: `n = 1024`, budget 8192 bytes. Four
  `[n]` BF16 tensors fill it; registering one `[n]` F64 tensor evicts all four:
  `evictions == 4`, `resident_bytes == 8192`.

**Benchmark.** No behavior should change; this is a regression check, and
issue #12 (the same work measured differently in different runs, 35% between
two cases, 23% between two days) is why it is built this way: the baseline and
the new binary run **alternately**, so that drift in the machine hits both.
The implementer hands the user these commands (the implementer does not run
them):

```sh
# from the repo root, on the step 6 branch with the work committed
git worktree add ../rustile-before $(git merge-base HEAD origin/main)
cargo build --release -p tiermem --example overbudget
(cd ../rustile-before && cargo build --release -p tiermem --example overbudget)

for round in 1 2 3; do
  for a in "spill --lookahead" "spill --lookahead --epochs 30" \
           "spill --lookahead --epochs 30 --prefetch 1 --work 8"; do
    for which in before after; do
      echo "== round $round, $which: $a"
      if [ $which = before ]; then bin=../rustile-before/target/release/examples/overbudget
      else bin=./target/release/examples/overbudget; fi
      $bin $a | grep -E '^(time|  setup|  run|page-locking|peak resident|evictions|clean evictions|reloads|prefetches|reconstructions|moved|pressure events)'
    done
  done
done
git worktree remove ../rustile-before    # when done
```

The user pastes the whole output (about 200 lines). Each run is `--runs 5`
in one process after its own warmup, so a round's `time`, `setup` and `run`
lines are medians. What to claim:

- **The counters** (`evictions`, `clean evictions`, `reloads`, `prefetches`,
  `moved`, `reconstructions`, `pressure events`, `peak resident`) must be
  identical before and after in every round. A difference is a behavior
  change: stop, find it, and fix it with a test, not with a README sentence.
- **The times:** per command, take the three per-round medians of `time`
  and of `run` for each binary. If the before and after ranges (min to max of
  the three medians) overlap, the README says nothing changed; if they do not
  overlap, it reports the difference and what was checked about the cause.
  Do not use ±10%: #12 shows two cases doing the same work differing by 35%.

**README:** a short section with the before/after table (the three medians of
`time` and `run` for each command, before and after, with the ranges) and a
"what this shows" paragraph, mentioning that before and after were
alternated for the reason above. Update Limitations: replace "`f32` tensors
only in the benchmark" (README, Limitations) with what is now true (the
manager holds any element type under one byte budget; the benchmark still
uses F32), and update the crate table's description of `tiermem`.

### Registering from host memory (step 7)

```rust
/// Registers a tensor whose contents are in host memory, without touching
/// the device. The tensor starts spilled; the first `ensure_resident` or
/// prefetch copies it to the device.
pub fn register_host<T: DType>(&mut self, data: &[T], shape: &[usize], hint: Hint)
    -> Result<TensorId, TierError>;
```

- `data` is copied once into a page-locked block from the pool and can be
  dropped when the call returns. The entry is `Backing::Spill`, location
  `Host`, no clean copy, no copy in flight, `last_use` from the clock like
  any registration.
- Accounting: `spilled_bytes` and `host_bytes` grow by the tensor's bytes.
  `resident_bytes`, `evictions`, `bytes_to_host` and `bytes_to_device` do
  not change; nothing is evicted and no pressure fires. The block comes from
  `alloc_host(bytes, .., reclaim = true)` after `reserve_host()`, so it obeys
  `host_limit_bytes` and works with both `HostAlloc` modes. If the host limit
  cannot hold it, the call returns the recoverable `HostBudgetExceeded` and
  registers nothing.
- The first access is an ordinary reload: it makes room, copies, counts in
  `reloads` and `bytes_to_device`, and leaves the block as the clean copy.
  A tensor larger than the budget registers fine and fails at that access
  with `BudgetExceeded`, as a spilled tensor would.
- Any hint is allowed. `Pinned` takes effect once the tensor is on the
  device.
- New error `TierError::InvalidArgument(String)`, not recoverable, when the
  product of `shape` is not `data.len()` or `data` is empty.
  **Added after review:** also when `data` has more than `i32::MAX` elements.
  cutile 0.4 holds tensor dimensions as `i32`, and the 1-D allocation of a
  reload panics above that and leaks the device memory it allocated.
- The byte copy lives in one new method, `HostBlock::fill_from(&mut self,
  bytes: &[u8])` in `host.rs` (it asserts equal lengths), and `register_host`
  views `data` as bytes with `slice::from_raw_parts(data.as_ptr().cast::<u8>(),
  size_of_val(data))`. Both need a `// SAFETY:` comment: `DType` types are
  plain data without padding, and the block is exclusively owned and not yet
  reachable. Update `HostBlock`'s doc comment, which says a block is only
  filled by the device.
  **Revised in [manager-followups.md](manager-followups.md), step 9c:** the
  view is `&[MaybeUninit<u8>]` and `fill_from` takes that, so it no longer
  assumes `DType` types have no padding.
- Trace: a new `EventKind::AdmitHost`, named `admit_host`, as a span over the
  call with the tensor's bytes.

Tests added to `tiermem/tests/manager.rs`:

- `register_host_does_not_touch_the_device`: `Policy::Strict`, a budget of
  three tensors, six tensors registered from host: all succeed,
  `resident_bytes == 0`, `spilled_bytes == host_bytes == 6 * BYTES`,
  `evictions == 0`, `bytes_to_host == 0`, none resident.
- `register_host_round_trip`: a 2-D F32 tensor and a BF16 tensor come back
  with the right contents and shape after `ensure_resident`; `reloads == 1`
  each.
- `host_registered_tensor_evicts_cleanly`: after the first access, evicting
  it is a clean eviction and `bytes_to_host` stays 0.
- `register_host_obeys_the_host_limit`: with a host limit of two tensors, the
  third returns `HostBudgetExceeded`, is recoverable, and the snapshot still
  has two entries. Run for `HostAlloc::Lazy` and `HostAlloc::Eager`.
- `register_host_rejects_bad_arguments`: wrong shape product and empty data
  give `InvalidArgument`.
- `register_host_rejects_more_elements_than_a_tensor_holds` (added after
  review): `i32::MAX + 1` elements give `InvalidArgument`, and `i32::MAX` get
  as far as asking for host memory.
- `host_registered_tensors_can_be_prefetched`: `prefetch(&[id])` starts the
  load and a later `ensure_resident` finds it.
- `fill_from` has no unit test of its own, because blocks only come from a
  pool with a device; the round-trip test covers it.

Benchmark: add `--register device|host` to `overbudget` (default `device`,
the current behavior; `spill` mode only, an error with `rebuild`). With
`host`, the layers are built as host vectors before the setup timer starts
(they stand in for weights that were read from a file; say so in the README
caption as the thing excluded) and registered with `register_host`. The
argument parser's tests cover the new flag.

```sh
cargo run --release -p tiermem --example overbudget -- spill --lookahead
cargo run --release -p tiermem --example overbudget -- spill --lookahead --register host
cargo run --release -p tiermem --example overbudget -- spill --lookahead --host-alloc eager --host-limit-mib 768
cargo run --release -p tiermem --example overbudget -- spill --lookahead --host-alloc eager --host-limit-mib 768 --register host
cargo run --release -p tiermem --example overbudget -- spill --lookahead --epochs 30
cargo run --release -p tiermem --example overbudget -- spill --lookahead --epochs 30 --register host
```

README: a section with setup, run and total medians for both ways of
registering, plus memory page-locked, bytes copied to the host and reloads.
What is expected, to be confirmed or contradicted by the numbers: setup no
longer allocates device memory or copies device to host, all 12 layers are
page-locked instead of only the ones that were spilled, and the run reloads
up to four layers more because nothing starts on the device. Add a
limitation: `register_host` copies the data once more, from the caller's
memory into the page-locked block.

### Kernels on managed tensors (step 8)

No new API. A new test file, `tiermem/tests/kernels.rs`, with `tilekernels`
as a dev-dependency of `tiermem` (`tilekernels = { path = "../tilekernels" }`
under `[dev-dependencies]`):

- `linear_runs_on_weights_registered_from_host`: three BF16 weights of
  `[64, 256]` and three F32 biases of `[64]` registered with `register_host`
  under a budget that holds one weight and one bias, `Policy::EvictLookahead`
  with the access order declared. For each layer: `ensure_resident(&[w, b])`,
  `tilekernels::linear(&x, m.tensor::<bf16>(w)?, Some(m.tensor::<f32>(b)?))`
  with an unmanaged BF16 `x` of `[5, 256]`, compare with
  `tilekernels::reference::linear` at the linear tolerance. Then check
  `peak_resident_bytes <= budget` and `reloads == 6`.
- `gather_runs_on_a_managed_table`: an I64 table and an F32 table registered
  from host under a budget that holds one of them; gather from each in turn,
  twice; results bit-exact; the second round's evictions are clean.

No benchmark. README: one sentence in the `tilekernels` section saying the
kernels run on tensors the manager holds, pointing at the test. No table.

## Steps

Smallest first. Each is one commit series and is testable alone. Steps 2 to
5 depend on step 1; step 7 on step 6; step 8 on steps 4, 5 and 7. Steps 6
and 7 do not depend on the kernels.

| Step | What | Tests | Benchmark and README |
|---|---|---|---|
| 1 | The `tilekernels` crate: `Cargo.toml`, workspace member, `KernelError`, `Float`, `tiles.rs`, `reference.rs`. No kernel yet. | Unit tests, no GPU: `tiles.rs` (each rule at 1, a power of two, one over, one under; the 16,777,216 limit) and `reference.rs` (softmax of `[0, ln 2]` is `[1/3, 2/3]`; rmsnorm of `[3, 4]` with gain 1 and eps 0 is `[3, 4] / sqrt(12.5)`; gather with an out-of-range id; linear of a 2 × 3 by 2 × 3 case worked by hand, with its scale). | None. README: add the crate to the Crates table as "CPU references and tile-shape rules for the kernels; kernels follow", and link this document next to the feasibility report. |
| 2 | Softmax: kernel entries, `softmax`, `softmax_into`, `tests/common/mod.rs`, `tests/softmax.rs`, the `kernelbench` example with the `softmax` subcommand. | "Softmax" above, plus the example's unit tests. | `kernelbench -- softmax`. README: a `tilekernels` section with the softmax table, and Limitations for it (one tile per row; the first call's compile time grows with the row width, without the `wide_row` number, see decision 5). |
| 3 | RMSNorm. | "RMSNorm" above. | `kernelbench -- rmsnorm`. README table. |
| 4 | Embedding gather. | "Embedding gather" above. | `kernelbench -- gather`. README table; Limitations: I32 ids only, out-of-range ids give zeros, the whole table must be resident. |
| 5 | Linear. | "Linear" above. | `kernelbench -- linear`. README table including the tile sweep; change `for_shape`'s default only as "Tile-shape rules" allows, and say which shape was kept. Limitations: F32 output for BF16 input. |
| 6 | One manager for every element type. | "One manager for every element type" above; all existing manager tests still pass. | The three `overbudget` commands, before and after, alternated over 3 rounds (see step 6). |
| 7 | `register_host`, and `overbudget --register`. | "Registering from host memory" above. | The six `overbudget` commands. |
| 8 | Kernels on managed tensors. | `tiermem/tests/kernels.rs`. | None. Last step: hand to review. |

Commands to hand over for a kernel step, run by the user, who pastes back
the printed lines:

```sh
cargo run --release -p tilekernels --example kernelbench -- <kernel>
cargo run --release -p tilekernels --example kernelbench -- <kernel> --first-call
```

For steps 6 and 7 the lines to paste back are `overbudget`'s `time`,
`setup`, `run` and `page-locking` lines and its counters, for each command;
step 6 uses the alternating before/after loop in its own section, which prints
exactly those lines.

## Open questions

None open. An implementer who is blocked writes the question here, with the
exact error text and what was tried, and stops.

### Answered

Nobody was blocked in steps 1 and 2 and nothing was written here. These are
the points the hand-backs of those steps raised, with the decision for each,
so later steps do not have to ask.

1. **`Float` has a public, hidden `launch_softmax` method, where the spec
   said "a private method on the sealed trait".** Accepted as built. The
   sealed trait cannot name `Float::Out`, so the method has to sit on
   `Float`; the trait is sealed, so no other crate can implement it, and the
   method is `#[doc(hidden)]`. Later computing kernels do the same. The
   "Common API" section now says this. **Revised after review:** the method
   was still public, and called directly it skips every check (a `bn` smaller
   than the row silently normalizes each column tile on its own). The method
   and the output type now live on `sealed::Sealed`, which no other crate can
   name, and `Float` is an empty trait over it. A trait item cannot be
   `pub(crate)` in Rust; this is the way to get the same effect. **Revised
   again (issue #15):** with `Out` on the unnameable trait, `<E as Float>::Out`
   did not compile outside the crate, though the doc and this spec promised
   it. Now `Float` declares `type Out` and requires the sealed
   `Launch<<Self as Float>::Out>`, which holds the launch methods. The
   output type is nameable everywhere and the methods stay crate-private.
2. **`kernelbench` has its own copy of the xorshift generator, of the `Num`
   conversion trait and of the softmax tolerance,** because an example cannot
   use `tests/common`. Accepted. Do not move them into the library's public
   API to share them. Each later step adds its tolerance to the example the
   same way, with the same numbers as the "Tolerances" table.
3. **The example was never run end to end** (a `--runs 1 --reps 1` smoke run
   was refused, in line with the rule that the user runs benchmarks).
   Accepted, and now a rule at the top: do not try. If the user's run prints
   `MISMATCH`, exits non-zero without one, or prints a line that does not
   match the documented format, that is a bug in the step: fix it with a
   test before the README commit.
4. **Does the README section for step 2 go in before the numbers?** No. The
   code commit comes first and the README commit after the numbers, as the
   rules at the top now say.
5. **`wide_row` measured 21.5 s including the first compile** (max error
   `3.0e-11`), in a debug test build, once. **Revised after review:** that
   number stays out of the README. It may go in only after it has been
   measured as a release-build median over 5 processes (a `--first-call`
   case for the `3 × 248,320` row, which no step adds yet); until then the
   README says only that the first call's compile time grows with the row
   width.

6. **Review of step 6 against the code (2026-11-16).** The spec's internals
   had never been compiled, so a prototype of the erased pieces was compiled
   and run on the GPU for all five element types (not committed). It found
   that `DeviceOp` needs `IntoFuture`, so `impl_into_future!` and the
   `PendingLoad`/`PendingSave` aliases must lose their `<T>` and be kept, and
   that `DTypeId` is not in cutile's prelude. The review also fixed: the
   check order of the three typed methods (`UnknownTensor`, `WrongDType`,
   `NotResident`, with nothing changed before the check passes), the
   snapshot line format, a wrong claim that `overbudget.rs` has
   `Manager<f32>` annotations (only `tests/manager.rs` does), the exact test
   setups, and the benchmark. Because of issue #12 the benchmark now
   alternates the baseline and the new binary over 3 rounds, requires the
   counters to match exactly, and claims "no change" when the before and
   after ranges overlap, instead of the ±10% rule.
