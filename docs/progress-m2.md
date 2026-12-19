# Milestone 2: where the work stopped (2026-12-20)

Stopped on request during C2. Everything committed is pushed. No benchmark was
run. No pull request was opened and nothing is merged.

## Branches

| Branch | Head | What | State |
|---|---|---|---|
| `arc-long-sequences` | 42c07d1 | Part A: sequences up to 512 tokens, two small speedups | Done, reviewed |
| `arc-question-head` | a483fb0 | Part B: the question head and `questionbench` (contains A) | Written; **B5+B6 not reviewed** |
| `arc-host-embedding` | e477626 | Part C: `Manager::host_rows` (contains B) | C1 reviewed; C2 barely started |
| `arc-host-embedding-wip` | 1acd067 | C2 stubs that ignore their argument | **Do not merge** |
| `tiermem-hardening` | 37e6779 | Part D: issue #8 | Done, reviewed |
| `kernelbench-order` | fb3ae7a | Part E: tools for issue #12 | Done, reviewed |
| `reference-question` | dbbd144 | Where B1 and B2 were written; cherry-picked into B | Leftover, can be deleted |

`arc-question-head` is checked out in the worktree `~/rustile-wt/reference`, so
git will not check it out in the main folder until you run
`git worktree remove ../rustile-wt/reference`. The main folder is on
`arc-host-embedding`.

## What was checked

- Trunk against the reference: 321 tokens 3.3e-6, 512 tokens 3.2e-6 (limit
  1e-4). All 26 signal requests pass.
- Upper layers 12 to 23: at most 1.4e-6.
- Question head, 12 rows: logits within 4.5e-6, probabilities within 1.1e-6
  (limit 1e-4), same top option. **No public goldens**: this shows that Rust
  computes the manifest's formula, not that the formula gives Rayline's answers.
- BF16 gate for the upper layers: largest probability difference 0.001019
  (limit 0.01), no top option changes. Registered weights went from
  2,290,897,572 to 1,792,787,844 bytes.
- `gated_delta` takes the linear form (cutile's owned axis), not the slow
  fallback. Its output bits equal the old kernel's at 64 tokens or fewer.
- Workspace tests on `arc-question-head` (debug): 386 passed, 0 failed, 20
  ignored. Not rerun after the merge into `arc-host-embedding`.

BLUE gave a thumbs up to A1-A7, B1 (after one fix round), B2, B3, B4, C1,
D1-D3 and E. The last small wording fixes on D and E were not re-checked.

## Left to do, in order

1. **Review B5+B6** (stopped partway; diff `1b2ed81..a483fb0`). The main risk:
   `questionbench` has never run with valid arguments outside its ignored test.
2. **Review e477626** (the `host_rows` fix) and the merge commit 8bccbed.
3. **C2**: brief in `.superpowers/sdd/TODO-m2-finish/task-C2-brief.md`. Start
   from `arc-host-embedding`; the stubs on the `-wip` branch are only
   signatures (`Embedding { Device, HostRows }`, `trunk_with`,
   `question_with`). No tests, no `--embedding` flag yet.
4. A last review of each whole branch. `rust-reviewer` was never run: your call.

## Pull requests, when you are ready

- Order: `arc-long-sequences` first (`Closes #26`), then `arc-question-head`.
- `tiermem-hardening` (`Closes #8`) and `kernelbench-order` are independent.
- **One conflict** in the trial merges: `tiermem-hardening` with
  `arc-question-head`, in `arcmodel/examples/trunkbench.rs` (B moved shared code
  out of it; D added a failure when trace events are dropped). Keep both: B's
  moved code and D's check. The other pairs tried merge cleanly.
- After merging A, `docs/site/index.html:323` and `docs/site/PRODUCT.md:41` are
  out of date (the site was not edited).

## Issues

- Closed: #30.
- Ticked or commented, still open: #26 (closes with A), #8 (closes with D;
  two items moved to #32), #4 (c and d unticked), #12 (needs your runs).
- Opened: #32 (copy failures in tiermem), #33 (CI never runs the forward pass),
  #34 (sequences over 512; the published limit is 32,768).

## Commands for you (none are needed to continue the work)

Nothing else running on the GPU, two processes each, output saved with `tee`.

```sh
export ARC_DIR=$HOME/models/arc-1.0-20261111

# trunk, on arc-long-sequences (the README figures predate the kernel changes)
cd ~/rustile && git switch arc-long-sequences
cargo run --release -p arcmodel --example trunkbench -- --series trunk  | tee ~/trunkbench-trunk.txt
cargo run --release -p arcmodel --example trunkbench -- --series layers | tee ~/trunkbench-layers.txt
cargo run --release -p arcmodel --example trunkbench -- --series trunk --tokens 512 | tee ~/trunkbench-512.txt   # never tried

# question path (step d of #4); read the review note above first
cd ~/rustile-wt/reference
cargo run --release -p arcmodel --example questionbench | tee ~/questionbench.txt

# kernelbench, issue #12
cd ~/rustile && git switch kernelbench-order
for k in rmsnorm softmax; do
  cargo run --release -p tilekernels --example kernelbench -- $k --rounds 3 --clocks | tee ~/$k-forward.txt
  cargo run --release -p tilekernels --example kernelbench -- $k --rounds 3 --clocks --order reverse | tee ~/$k-reverse.txt
done
# control without --clocks: starting nvidia-smi between cases may change the clocks
cargo run --release -p tilekernels --example kernelbench -- rmsnorm --rounds 3 | tee ~/rmsnorm-forward-noclocks.txt
cargo run --release -p tilekernels --example kernelbench -- rmsnorm --rounds 3 --order reverse | tee ~/rmsnorm-reverse-noclocks.txt
```

## Departures from the published behaviour, new tonight

- Length limit 512 (published 32,768).
- Upper layers rounded to BF16, as Rayline's engine does.
- The pointer's dot products are in F64 on the host (the manifest says F32).
- Three assumptions nobody can check yet: where the suffix is cut into pieces,
  noul's option ids, and reading the manifest's `\n` as a newline.
- The manifest's `trunk_lower_digest` could not be reproduced, so whether the
  released trunk is the one the head was trained on is unchecked.

## Choices made without you

1. BLUE ran on Opus, as your message asked (the todo said Sonnet was enough).
2. D, E and B1 ran beside A, each in its own worktree; later B5+B6 and C1 ran
   side by side.
3. Small task pairs went to one coder (A1+A2, A6+A7, B5+B6, D2+D3).
4. The question reference file's layout was fixed by the orchestrator.
5. The manifest's `\n` is read as a newline.
6. B2 was written on `reference-question` beside A, then cherry-picked.
7. `trunkbench` now fails if the trace dropped events (on D).
8. A rounded NaN only has to stay a NaN.
9. Debug-build compiles of the attention and delta kernels turn device debug
   off: the delta tests had needed about 20 GiB of host memory.
10. #34 was opened so that lengths over 512 stay tracked after #26 closes.
11. C2's stubs went to a separate `-wip` branch.

## Known gaps

- CI has not run on any of these branches (no pull request).
- Example tests (`trunkbench`, `questionbench`) do not run in CI.
- No test would catch a wrong access plan (it would change evictions, not
  results).
- `kernelbench`'s clock samples fall between cases, not during them.

## Where the rest is (on this machine, not in git)

`.superpowers/sdd/TODO-m2-finish/`: `progress.md` (ledger), a brief and a report
per task, the review diffs and `guard.sh`. The plan is
`.superpowers/sdd/TODO-m2-finish.md`.
