---
name: kernel-verification
description: Test and debug Rustile's cuTile GPU kernels (softmax, rmsnorm, gather, linear, attention, gated_delta). Always load together with any debugging skill, which lacks this repo's facts. Use when a kernel returns wrong values, NaN or garbage, crashes or hangs, when writing or reviewing kernel tests or tolerances, or for compute-sanitizer, even if the user only says "the output looks off".
---

# Verifying kernels in Rustile

A kernel here usually fails silently: in the padded views the kernels use, reads
past the end are zero and writes past it are dropped. So correctness rests on
comparing with an independent CPU computation.

## The pattern

1. CPU reference in `tilekernels/src/reference.rs`, written from the math, not
   transcribed from the kernel. Compute in `f64`.
2. Test in `tilekernels/tests/<op>.rs` with the helpers in `tests/common`:
   `rnd` (seeded), `dev`, `host`, `max_abs_err`, `check_contained`. Use `worst`
   for maxima: `f64::max` skips NaN, so an all-NaN result would pass.
3. Run under the guard, from the repo root:

```sh
.claude/skills/cutile-kernels/scripts/guard.sh cargo test -p tilekernels --test softmax
```

## Shapes to cover

One element; exactly the tile; one under and one over it; not a multiple of the
tile on each axis; more than one block on each axis; the largest supported
size already listed in `tiles.rs`. For sequence kernels also 65 tokens (second
block) and a partial last block. A size that is a multiple of the tile hides
most indexing bugs.

Do not test a shape that compiles a larger tile than `tiles.rs` allows.

## Inputs and values

- Non-symmetric data, so swapped axes show. Values that differ per element.
- F16/BF16 input: convert exactly to `f64` for the reference.
- A bad value (`inf`, NaN) in one row must reach only the rows that read it.
- Fill a `_into` output with a sentinel first, to catch elements never written.
- Argument errors return `KernelError::Shape` before any launch.

## Tolerances

The table in `docs/design/kernels.md` ("Tolerances") is the contract. A test that
fails on output that looks right is an open question to report, never a limit to
loosen.

## Prove the test can fail

A passing test proves little until it has failed once. Plant the bug it is meant
to catch (off-by-one index, dropped mask), run, see it fail, restore, run again.

## Debugging wrong output

1. Find the smallest failing shape, and which rows or columns differ.
2. Read the pattern: errors only in the last partial tile point to padding; only
   past the first tile, to block or partition indexing; a whole row of NaN, to a
   mask or `0 * inf`.
3. For indexing, work out by hand which elements block `(p0, p1)` loads and
   stores. Two blocks, or two loop rounds, must never store the same element.
4. For memory faults use the sanitizer: `references/sanitizer.md`.

Report only what was run. If a test was not run, say so.
