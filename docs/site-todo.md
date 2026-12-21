# Site todo

What has to be added or changed on `docs/site/` once Milestone 2's code is merged.
Nothing here has been done: `docs/site/` was not edited. Add your own items at the
bottom. Every number to put on the site comes from the README, with its hardware
and date; none is repeated here so that this file cannot go out of date.

## Wrong now (the code is ahead of the site)

- [ ] `index.html:323` (Limitations): "Only ARC's trunk runs: one sequence of up to
  64 token ids ..." The limit is 512 tokens (`tilekernels::MAX_SEQUENCE`), and the
  signal heads and the question head run too. Say what runs and what does not
  (tokenizer, batching, KV cache, vision tower, routing heads).
- [ ] `index.html:322` (Limitations): "Tensors move whole. ARC's 485 MiB embedding
  table is copied in full ..." Now only true for `Embedding::Device`. With
  `Embedding::HostRows` the rows are read on the host and the table is never
  resident. Use the README's "Embedding rows read on the host" wording: checked
  bit for bit, **not timed**.
- [ ] `index.html:137` (the `arcmodel` crate line): says "shared trunk" only. Add the
  signal heads and the question head.
- [ ] `index.html:291-294` (timeline item "the rest of ARC, then its benchmark",
  marked "Not started"): the signal heads and the question head now run and match
  the reference. Split it in two: the heads (done, with the README's checked
  numbers) and the benchmark at the three budgets (see below).
- [ ] `PRODUCT.md:41` ("Under way (Milestone 2, issue #4) ... one 23-token input,
  not timed"): outdated in the same way. Check the rest of that line against the
  README too.
- [ ] `index.html:249` ("Milestone 1 is done. Milestone 2 is under way."): change only
  when you decide Milestone 2 is finished. It is not until the benchmarks have
  been run and their numbers are in the README.

## Add now that the benchmarks have been run (one process each, 2026-12-21 and 2026-12-22)

- [ ] The README's tables are the source ("ARC's question path under a budget" and
  the trunk's). The trunk's 2026-12-15 tables are from 4 processes; the question's
  are from one, so say "one process" beside them. The trunk results (`trunkbench`) and the question results (`questionbench`),
  each in its own table, **never in one table**: the trunk-only and the
  whole-question-path numbers are of different things. Say "trunk only" and
  "whole question path, not the whole model" on the page, as the programs' first
  line does.
- [ ] The `--embedding host-rows` question numbers (run) in a third table, with the
  line that they are not to be set beside the `device` ones. There is no trunk
  host-rows run yet (the command was mistyped): run `trunkbench --series trunk
  --embedding host-rows` first, or leave the trunk out.
- [ ] The README's rule applies to the site: only what is implemented and measured,
  with hardware and date; no speed claim where "nothing was timed".

## Skills download (planned)

The three kernel skills (`cutile-kernels`, `kernel-verification`,
`kernel-performance`) are in `.claude/skills/`, and the repo's `CLAUDE.md` makes
them load.

- [ ] A short download link and instructions on the site, after you have tried them.
- [ ] Decide what is released: the repo's skills name this repo's crates and your
  machine's facts (WSL2, RTX 5080 Laptop, the `guard.sh` thresholds). A public
  version needs a generic copy that keeps the cuTile 0.4.0 facts and drops the
  rest.
- [ ] The instructions must include the `CLAUDE.md` lines that make the skills load.
  Without them, with many skills installed, a symptom question loaded only the
  generic debugging skill in testing. The table is in the repo's `CLAUDE.md`.
- [ ] Say which cuTile version the skills describe (`=0.4.0`), and that 0.5.x was
  not tried beyond a trial build that failed to compile.
- [ ] Say how they were tested: 5 prompts, one run each, 18 of 18 checks with the
  skills and 16 of 18 without. That is a small test; do not present it as more.

## Check before publishing anything

- [ ] `docs/site/DESIGN.md` rules, and the site's own "Source" lines under each
  figure (the `index.html:97` style): every new figure gets its source and date.
- [ ] Links: `index.html:421` (Milestone 2 report) and any new link must point at a
  file that exists on `main`, not only on a branch.
- [ ] `NOVELTIES.md` is not edited by anyone but its author; the site must not
  claim a novelty the file does not.

## Your items

- [ ]
