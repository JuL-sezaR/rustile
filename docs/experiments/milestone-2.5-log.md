# Milestone 2.5 experiment log

Kept by the orchestrator (ORANGE). One entry per result or decision, oldest
first. Numbers here were run by agents, not by the user.

Roles: ORANGE assigns and decides, GRAY traces, BLUE writes kernels, GREEN
writes the estimator, RED reviews and scores.

## 2026-12-26: start

- Branch `m2.5` from `41325ca`. Design: [milestone-2.5.md](../design/milestone-2.5.md).
- Machine: RTX 5080 Laptop (driver 621.47), WSL2, 47 GiB RAM.

## 2026-12-26: designs

- **Task 2 (BLUE).** One stream and one wait per decoder layer, kernels submitted
  as they are reached. Outputs a kernel fully overwrites are not filled first.
- **Task 4 (GREEN).** The estimate runs the manager's own `ensure_resident` on a
  copy of its bookkeeping, and says `exact: false` when a decision depended on
  how far a copy had got.

Rulings by ORANGE:

- BLUE may add a hidden test switch that fills outputs with ones. Reason:
  uninitialized memory often still holds the right answer from the run before,
  so comparing old with new can miss a missing store. If wrong: a test-only item
  in the public crate.
- Weights are borrowed for the whole wait, so asking the manager for memory
  while kernels run does not compile. If wrong: longer signatures.
- GREEN's estimate replaces any declared plan, and leaves page-lock time out of
  the copy time. Both are documented on the method.

## 2026-12-26: Task 1, trace of the baseline (GRAY)

`trunkbench --series trunk --embedding host-rows`, commit `41325ca`, the
configuration that fits, 5 traced requests per length. Raw:
[64](../benchmarks/2026-12-26-m2.5-41325ca-trace-trunk-host-rows-64.txt),
[512](../benchmarks/2026-12-26-m2.5-41325ca-trace-trunk-host-rows-512.txt).

| Per request | 64 tokens | 512 tokens |
|---|---|---|
| Wall, median | 38.9 ms | 162.8 ms |
| GPU idle | 12.7 ms (33%) | 21.1 ms (13%) |
| Launches, of them zero-fills | 518, 259 | 518, 259 |
| Host waits | 521 | 521 |
| `linear_mixed_f32_no_bias` | 14.7 ms (38%) | 63.0 ms (39%) |
| `causal_conv_silu` | 6.3 ms (16%) | 43.3 ms (26%) |
| `gated_delta` | 3.5 ms (9%) | 23.8 ms (15%) |
| `causal_attention` | 1.2 ms (3%) | 10.8 ms (7%) |
| Zero-fills, GPU time | 0.23 ms | 0.96 ms |

What this shows:

- **The waits cost, the fills do not.** Every gap between two kernels follows a
  host wait. The fills' own GPU time is 0.6% of a request; what they add is one
  more launch and wait each. Task 2 can win at most the idle time.
- **The matrix products are the largest kernel, but smaller than guessed.** They
  run at about 2.2 TFLOP/s at 64 tokens and 4.1 at 512, not the 1.8 the guess
  used. Task 3 can win at most 14.7 and 63.0 ms.
- **The convolution was not suspected** and takes a quarter of a request at 512
  tokens. It is outside the four tasks; noted for later.

The same binary without the profiler gave medians of 41.4 and 158.8 ms, so its
overhead is below the run-to-run spread. These are lower than the tables of
2026-12-24 (46 to 51 and 174 to 184 ms) for the same code, so before and after
are only compared when run in turns.

Reviews of the designs (RED): Task 2 72/100, Task 4 55/100. Rulings:

- Task 4: RED was right that a copied bookkeeping would share host blocks with
  the real manager and call a wrong answer exact. The design now gives the copy
  its own blocks; both failing sequences become tests.
- Task 2: a wait also replaces the context (now stated); outputs in the test are
  pre-filled with NaN rather than ones; the switch resets itself when a test
  panics; bits are also compared across binaries of both commits. Not taken:
  tying the `x` inputs to the borrow. It is safe for memory, and `arcmodel` only
  holds a shared `Manager` there. If wrong: a caller outside this repo could
  exceed the budget for the length of a wait.
- The harness flagged RED's Task 2 report. RED had changed only its own review
  file, and the lines it cites were checked against the source before use.

## 2026-12-26: Task 2, code and review

One stream and one wait per decoder layer, and no zero-filled outputs
(`bba9f02` to `a0d48b8`, BLUE).

**Results are the same bits.** The example `outputbits` was built from the same
file at `41325ca` and at `a0d48b8`: 28 hashes over the trunk and the signals (1
to 512 tokens) and the question path (64 and 512 tokens), with both ways of
reading the embedding, are identical. Run by BLUE and again by ORANGE. Raw:
[before](../benchmarks/2026-12-26-m2.5-41325ca-outputbits.txt),
[after](../benchmarks/2026-12-26-m2.5-a0d48b8-outputbits.txt).

**Review (RED): 70/100**, nothing critical. RED compared the launches before and
after argument by argument and found no difference. Rulings:

- "The bit tests in the repo do not run the old code": right. Their wording is
  corrected; the comparison with the old code is the one above. It stays outside
  the test suite because it needs a build of the old commit.
- "The default tests cannot catch a layer put together wrongly": right, and it
  was so before. Those tests need ARC's weights and were run for this change.
- "A caller could let the manager evict an input while a kernel reads it": stays
  as ruled at the design. The memory is safe, `arcmodel` does not do it, and the
  documentation of `Queue` says not to. If wrong: the budget is exceeded until
  the wait.

## 2026-12-26: Task 2, before and after (GRAY)

`41325ca` against `a0d48b8`, processes in turns with the order swapped each
round; 5 processes per version for the trunk, 3 for the question path. Run by an
agent, not by the user. Medians of the processes' medians, in ms; the table was
computed again by ORANGE from the
[raw outputs](../benchmarks/2026-12-26-m2.5-task2-before-after/).

| Everything fits | Before | After | Change |
|---|---|---|---|
| Trunk, 64 tokens | 40.4 (39.0 to 42.7) | 27.1 (27.0 to 27.2) | -33% |
| Trunk, 512 tokens | 160.9 (156.8 to 170.3) | 142.2 (141.1 to 144.6) | -12% |
| Question path, 64 tokens | 80.8 (78.5 to 81.9) | 55.4 (55.3 to 57.1) | -31% |
| Question path, 512 tokens | 313.9 (306.5 to 320.6) | 277.8 (277.6 to 281.3) | -12% |

Under a budget, at 64 tokens every configuration gained 18 to 33%. At 512 tokens
the medians fell by 5 to 11%, and most of those are inside the 10% variance or
overlap, so they are **not claimed**. Reloads, bytes moved and prefetches were
the same in all 36 configurations, and every process passed its own bit check.

| Trace, per trunk request | 64 tokens | 512 tokens |
|---|---|---|
| Launches | 518 to 259 | 518 to 259 |
| Zero-fills | 259 to 0 | 259 to 0 |
| Host waits | 521 to 16 | 521 to 16 |
| GPU idle | 12.7 to 1.7 ms | 21.1 to 3.2 ms |

Peak device memory (`nvidia-smi` every 100 ms, 3 runs each): the same at 64
tokens, 32 MiB higher at 512. A layer's results now stay allocated until its
wait, which would explain it, but the samples do not show the cause. Shorter
peaks could be missed.

**Verdict: Task 2 is kept.** Launch overhead is now 2 to 6% of a pass, so what is
left is kernel time.

## 2026-12-26: Task 3, checks before writing a kernel

Design by BLUE, reviewed by RED (55/100). Two checks with kernels that already
exist decide whether the new one is worth writing.

**Speed: go.** ARC's 93 matrix products of a pass, host time per call, 3
processes. One BF16 product takes 0.20 of today's time at 64 tokens and 0.11 at
512 (first process). Three of them must stay under 0.7, so one must stay under
0.23.

**Accuracy: only with care.** Rows of one sign, error divided by the limit:

| K | Today's kernel | BF16 inputs, F32 sum |
|---|---|---|
| 1024 | 0.31 | 2.3 |
| 2048 | 0.45 | 5.3 |
| 3584 | 0.55 | 12.1 |

The BF16 path sums less accurately than F32 on long rows. This is an existing
fault of `linear::<bf16>`, which ARC does not use; it has its own issue. The new
kernel has to restart the sum often enough to stay inside the limit.

Rulings:

- The limit does not move, and applies to rows of one sign too.
- RED's critical finding (an overflow near the largest F32 value) holds only if
  the largest piece is added first, and the design adds it last. RED's
  alternative, splitting toward zero, has to be tried all the same.
- Weights that are `inf` or NaN are out of scope, and the wrapper says so. If
  wrong: such a weight gives NaN where today's kernel gives `inf`.

## 2026-12-26: Task 3, code and review

`linear_bf16w_split` (BLUE, `fab6111`): each activation is cut into three exact
BF16 pieces, multiplied on the BF16 hardware, and summed in F32. `arcmodel` uses
it for its layers since `09502f4`, a commit that can be reverted alone.

Error divided by the limit, rows of one sign
([all variants](../benchmarks/2026-12-26-m2.5-split-variants.txt)):

| K | Before | Split, one sum along the row | Split, as built |
|---|---|---|---|
| 1024 | 0.31 | 13.0 | 0.13 |
| 2048 | 0.45 | 23.8 | 0.12 |
| 3584 | 0.55 | 42.1 | 0.10 |

What makes the difference is a fresh sum for every 32 columns, and carrying
along what each addition of those sums rounds away.

Raw: `docs/benchmarks/2026-12-26-m2.5-{a0d48b8,09502f4}-accuracy-*.txt`.

| Check on ARC | Limit | Before | After |
|---|---|---|---|
| Trunk, worst relative error | 1e-4 | 3.3e-6 | 4.0e-6 |
| Signal heads | 1e-4 | 3.5e-6 | 3.8e-6 |
| Question logits, relative | 1e-4 | 4.5e-6 | 5.5e-6 |
| Question probabilities, absolute | 1e-4 | 1.1e-6 | 7.8e-7 |

The 93 products of a pass, called one by one, take 0.30 to 0.32 of the time
before at 64 tokens and 0.25 to 0.26 at 512 (host time, 3 processes). What a
whole pass gains is measured next, and decides whether ARC keeps it.

**Review (RED): 78/100**, nothing critical. The overflow RED expected at the
design does not happen; RED withdrew it. Rulings:

- "The switch came before the trunk was timed": right. If the trunk gains less
  than 10%, `09502f4` is reverted.
- "The sum truncates" is a likely cause, not a measured one: reworded.
- The known miss of `linear::<bf16>` (issue #42) becomes an ignored test.
- More tests for `inf`, NaN and very large sums over several tiles.

## 2026-12-26: Task 3 and the whole milestone, before and after (GRAY)

Same method as for Task 2. Medians of the processes' medians, in ms, computed
again by ORANGE from the raw outputs
([Task 3](../benchmarks/2026-12-26-m2.5-task3-before-after/),
[milestone](../benchmarks/2026-12-26-m2.5-milestone-before-after/)). Run by an
agent, not by the user.

**Task 3 alone** (`a0d48b8` against `09502f4`):

| Everything fits | Before | After | Change |
|---|---|---|---|
| Trunk, 64 tokens | 26.8 (26.7 to 27.2) | 15.6 (15.4 to 15.7) | -42% |
| Trunk, 512 tokens | 139.2 (138.8 to 153.4) | 92.0 (91.5 to 94.1) | -34% |
| Question path, 64 tokens | 53.6 (53.6 to 53.9) | 31.1 (31.1 to 31.1) | -42% |
| Question path, 512 tokens | 283.8 (278.2 to 289.6) | 182.7 (182.7 to 184.5) | -36% |

**The milestone so far** (`41325ca` against `09502f4`, 3 processes each):

| Configuration | Before | After | Change |
|---|---|---|---|
| Trunk, 64 tokens, fits | 40.0 (38.6 to 44.4) | 15.7 (15.5 to 15.8) | -61% |
| Trunk, 64 tokens, 120 MiB, lookahead, prefetch 14 | 49.3 (49.1 to 50.3) | 24.7 (24.7 to 25.2) | -50% |
| Trunk, 512 tokens, fits | 154.6 (154.3 to 157.6) | 92.0 (91.3 to 95.4) | -40% |
| Trunk, 512 tokens, 120 MiB, lookahead, prefetch 14 | 164.1 (163.6 to 165.6) | 100.1 (99.5 to 105.2) | -39% |
| Question path, 64 tokens, fits | 84.5 (82.1 to 95.1) | 31.1 (30.8 to 33.6) | -63% |
| Question path, 512 tokens, fits | 314.6 (313.1 to 319.6) | 185.9 (185.9 to 190.0) | -41% |

All 36 configurations are faster, by 31 to 63%, and in none do the ranges
overlap. Reloads, bytes moved and prefetches are the same before and after.

What else this shows:

- **Prefetching hides less now.** At 64 tokens the wait for reloads with
  prefetch 28 went from 2.0 to 4.1-4.4 ms, since there is less compute to hide
  copies behind. At 512 tokens it stayed at about 2 ms.
- **At 64 tokens prefetch 14 is now at least as good as 28.**
- **What is left is kernels.** In the trace the convolution takes 37% of a pass
  at 64 tokens and 45% at 512, `gated_delta` 21 and 25%, the products 19 and
  14%.
- **Warm-up is unchanged**, 41 to 43 s, nearly all of it compiling.
- Peak device memory at 512 tokens did not change with Task 3.

**Verdict: Task 3 is kept.** It passes the existing limits and gains more than
10% everywhere.

## 2026-12-26: Task 4, the cost estimate (GREEN)

`Manager::estimate` (`5872df1`, `e606434`) says what an access plan would cost
without running it. It runs the manager's own policy code on a copy of its
bookkeeping, and says `exact: false` when a decision depended on how far a copy
had got.

| Compared, counter by counter | Plans | Called exact | Exact but wrong |
|---|---|---|---|
| ARC's trunk pass, 240 and 120 MiB, LRU, lookahead, prefetch 14 and 28 | 48 | 48 | 0 |
| Random plans on the GPU | 800 | 776 | 0 |
| Random plans without a GPU, copies finishing at once, never or at random | 6000 | 5838 | 0 |
| The same tests, run longer once: GPU, at each of three spin budgets | 36,000 | | 0 |
| The same, without a GPU | 600,000 | | 0 |

- One estimate of ARC's trunk pass takes 0.3 to 0.9 ms of CPU time.
- Five planted errors were each caught by at least 2 tests without a GPU and 3
  with one.
- Its time figure is how long the copies would keep the copy engine busy. It was
  not compared with a measured wait, and is not a latency.

**Reviews (RED).** Design 55/100, code before its first build 74/100. RED's best
point became a test: the flag `exact` is checked against copies that finish at
once, never, or at random.

## 2026-12-26: Task 3, after the review

BLUE tried summing at a smaller scale, so that rows close to the largest F32
value cannot overflow midway. Today's kernel overflows on the same rows, in all
that were tried, so the change was taken out again and the edge is documented.
The kernel is the one that was measured.

## 2026-12-26: final reviews

**Task 4, built (RED): 78/100**, nothing critical. Two figures were labelled more
loosely than the runs allow; corrected.

**Whole branch (a Rust reviewer that had not seen the work): ready with fixes**,
nothing critical, no fault found in the queue, the split product or the estimate.
It found one hole between Task 2 and `tiermem` that the reviews of single tasks
had missed: a result given to a manager before the wait could be copied to the
host while a kernel still writes it. ARC does not do that. GREEN reproduced it
(1,048,576 values came back as 0.0 instead of 3.25, with no error) and fixed it:
the copy now takes cutile's read access and fails until the kernel has been
waited for (`00560fb`).

## 2026-12-26: final check

On `20294bb`: fmt and clippy clean, 481 tests passed and 0 failed, the 28 tests on
ARC's files passed, the ignored test of issue #42 fails as intended, and
`outputbits` gives the hashes of `09502f4`.

`09502f4` against `20294bb`, trunk, 3 processes each
([raw](../benchmarks/2026-12-26-m2.5-final-check/)): at 64 tokens every median is
within 2%. At 512 tokens the ranges are wide (93 to 154 ms for the older version
with room for everything), most likely because the PC was in use, so no
difference can be read from them. The newer version was not slower in any
configuration there.

## 2026-12-27: the user's own runs

The user ran the four benchmarks on `m2.5` (`a6bb9b3`) and on `41325ca`, one
process each. The change is 35 to 69% less time in all 36 configurations, with
the same reloads and MiB moved. Their times are higher than the agents' for both
versions. The README's tables for the question path and the trunk with host rows
are now these runs (raw: `docs/benchmarks/2026-12-27-m2.5-*`).
