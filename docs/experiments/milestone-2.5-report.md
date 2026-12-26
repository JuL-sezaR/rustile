# Milestone 2.5: report

2026-12-26, branch `m2.5`, not merged. Everything here was run by agents while
the user was away. Details, raw files and the reason for each decision are in the
[log](milestone-2.5-log.md); the plan is in the
[design](../design/milestone-2.5.md).

## Result

All four items are done. ARC runs 31 to 63% faster in all 36 configurations
measured, and `tiermem` can now say what a run will cost before running it.

Medians in ms, `41325ca` against `09502f4`, 3 processes each, taking turns:

| Configuration | Before | After | Change |
|---|---|---|---|
| Trunk, 64 tokens, fits in memory | 40.0 | 15.7 | -61% |
| Trunk, 64 tokens, 120 MiB budget, prefetch 14 | 49.3 | 24.7 | -50% |
| Trunk, 512 tokens, fits in memory | 154.6 | 92.0 | -40% |
| Trunk, 512 tokens, 120 MiB budget, prefetch 14 | 164.1 | 100.1 | -39% |
| Question path, 64 tokens, fits in memory | 84.5 | 31.1 | -63% |
| Question path, 512 tokens, fits in memory | 314.6 | 185.9 | -41% |

**Final check on the finished code (`20294bb`).** Formatting and clippy are clean.
481 regular tests pass, and the 28 that need ARC's real weights. Output bits are
those of the version measured above. At 64 tokens the later fixes changed no
median by more than 2%. At 512 tokens this last comparison was too noisy to
compare closely (the PC was in use again), but the finished code gave 92.8 ms for
the trunk, against 92.0 above.

## What was done

| Task | By | Outcome | Review score (RED) |
|---|---|---|---|
| 1. Trace the trunk | GRAY | A pass waited for the GPU 521 times; at 64 tokens the GPU was idle a third of the time | |
| 2. Fewer waits, no zero-fills | BLUE | One wait per layer. Output is the same bit for bit | design 72, code 70 |
| 3. BF16 hardware for F32 products | BLUE | Matrix products about 4.5 times faster in the trace, inside the same error limits | design 55, code 78 |
| 4. Cost estimate, `Manager::estimate` | GREEN | Whenever it says `exact`, it matched the real run on every counter: 48 of 48 ARC passes, and every random plan tried | design 55, code 74, then 78 |

RED found nothing critical in any code. The low design scores led to changes
before the code was written. A last Rust review of the whole branch said "ready
with fixes", and the fixes are in.

## Surprises

- **The zero-fills cost almost nothing.** The waits around them did.
- **The BF16 hardware sums less accurately than expected.** On long rows of one
  sign, the existing `linear::<bf16>` misses its error limit by up to 12 times.
  ARC does not use it. Issue #42, with a test that fails until it is fixed.
- **A silent data loss was found and closed.** A result given to a `tiermem`
  manager before its kernel had finished could be saved as garbage. ARC never did
  that. It is now an error. This settles one of the three points of issue #32.
- **The convolution is now the slowest part**: 37% of a pass at 64 tokens and 45%
  at 512.
- **Prefetching hides less** at 64 tokens, since there is less compute to hide
  copies behind.

## Decisions made without the user

- Agents ran the benchmarks, although the project's skills say the user does. The
  README's tables were left alone and are marked as out of date.
- Output bits changed with Task 3. ARC's largest errors went from 3.3e-6 to
  4.0e-6 (trunk) and from 4.5e-6 to 5.5e-6 (question logits); the limit is 1e-4.
- A weight that is `inf` now gives NaN instead of `inf`. Documented, not checked.
- `tilekernels` has a hidden test switch that fills outputs with NaN, to catch a
  kernel that leaves part of its output unwritten.

## Not done or not known

- The estimate's time figure is how long the copies keep the copy engine busy, not
  a latency, and was not compared with measured waits.
- The estimate was tried on ARC's trunk at 64 tokens only. A router would still
  have to copy the access order, since `arcmodel` does not expose it.
- One laptop, one GPU. That the BF16 product stays inside the limits rests on
  tests, since the hardware's rounding is not documented.

## To run yourself

From `~/rustile-wt/m2.5`, for the README's tables (nothing else on the GPU, 3
processes each):

```sh
export ARC_DIR=$HOME/models/arc-1.0-20261111
cargo run --release -p arcmodel --example trunkbench -- --series trunk --embedding host-rows
cargo run --release -p arcmodel --example trunkbench -- --series trunk --embedding host-rows --tokens 512
cargo run --release -p arcmodel --example questionbench
cargo run --release -p arcmodel --example questionbench -- --tokens 512
```

## Suggested next

1. Read the diff, run the benchmarks, and merge `m2.5` if they agree.
2. Let `arcmodel` expose its access order. It is small, and Milestone 3 needs it.
3. Then Milestone 3, or the convolution first if speed matters more.
