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
