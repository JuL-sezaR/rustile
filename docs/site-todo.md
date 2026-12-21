# Site todo

What has to be added or changed on `docs/site/` once Milestone 2's code is merged.
Status on 2026-12-22: the "Wrong now" items and the benchmark tables are on the page
(commits `0b606a8` and `ce3e4b6`, branch `arc-host-embedding`); the skills download
is not, on purpose (see below). Add your own items at the bottom. Every number on the
site comes from the README, with its hardware and date; none is repeated here so that
this file cannot go out of date.

## Wrong now (the code is ahead of the site)

- [x] `index.html` Limitations, "Only ARC's trunk runs ... 64 token ids": replaced. It
  now says what runs (trunk, three signal heads, question head), the 1 to 512 token
  limit, and what does not (tokenizer, question rendering, batching, KV cache, vision
  tower, routing heads).
- [x] `index.html` Limitations, "Tensors move whole ...": now says it is true for
  `Embedding::Device`, and that `Embedding::HostRows` is checked bit for bit and timed
  in one process on the question path only (the old "not timed" is no longer true).
- [x] `index.html` crate line for `arcmodel`: trunk, signal heads and question head.
- [x] `index.html` timeline item "the rest of ARC, then its benchmark": split in two,
  "ARC's signal heads and question head" (Done, with the README's checked numbers and
  the two things not established) and "ARC under a budget, timed" (state "Timed in
  part", with what is not done).
- [x] `PRODUCT.md` lines 36 and 41: updated against the README.
- [ ] `index.html` heading "Milestone 1 is done. Milestone 2 is under way.": change only
  when you decide Milestone 2 is finished. The benchmarks have been run and their
  numbers are in the README and on the page, so what is left is your decision.

Also changed, not on the list: the timeline item "ARC's shared trunk runs on managed
weights" said "one 23 token input; not timed" and "matches transformers". It now
follows the README: 23 tokens layer by layer, the final norm at 321 and 512,
Rayline's published rotary frequencies, checked 2026-12-20, timed in the tables
below. And the README's Limitations section had the same stale "not timed" and "table
moves whole" lines; those are fixed (commit `9c593b9`).

## Add now that the benchmarks have been run (one process each, 2026-12-21 and 2026-12-22)

- [x] Three tables on the page (`#arc-results`), each its own measurement and never in
  one table: the trunk alone (4 processes, 2026-12-15), the whole question path with the
  table in the budget (one process, 2026-12-21), and the whole question path with the
  rows read on the host (one process, 2026-12-21). Each says "trunk only" or "whole
  question path, not the whole model" in its caption, and the third says not to set it
  beside the second.
- [x] The README's rule holds on the page: hardware, date and source under each table;
  nothing claims host-rows is faster or slower than device.
- [ ] No trunk host-rows table: that run was never done (the command was mistyped).
  Run `trunkbench --series trunk --embedding host-rows`, then add a fourth table.
- [ ] The tables leave out the "Hidden" column on purpose: the README calls it not
  reliable and the page says why. The `layers` series (half and quarter budgets for
  layers 0 to 11 alone) is only linked, not shown.
- [ ] The links under the tables point at README headings that exist on `main` only
  after `arc-host-embedding` is merged. Check them once it is.

## Skills download (planned, not on the site)

The three kernel skills (`cutile-kernels`, `kernel-verification`,
`kernel-performance`) are in `.claude/skills/`, and the repo's `CLAUDE.md` makes
them load.

Checked 2026-12-22, whether they can be downloaded without cloning the repo: **not
yet**, so there is no section on the site. What is missing:

- There is no archive (zip or `.skill`) and no release; a skill is a folder of 3 to 5
  files, so "download" today means cloning or fetching each file.
- The text names this repo: `tilekernels/src/...`, `tiermem`, `arcmodel/src/mlp.rs`,
  `docs/design/kernels.md`, `NOVELTIES.md`, `guard.sh` and its `/tmp/rustile-guard.lock`,
  and your machine (WSL2, RTX 5080 Laptop, 31 GiB). Someone else's project has none of
  those paths.
- `kernel-performance` tells the agent never to run the repo's own benchmarks. That is
  your rule for this repo, not a rule for a stranger's.
- The skills' README says triggering depended on the repo's `CLAUDE.md`, and the
  instructions would have to carry those lines.

When you want it on the site:

- [ ] Decide what is released: a generic copy that keeps the cuTile 0.4.0 facts
  (`references/api-0.4.md`, the tile and compile-memory rules, the verification
  pattern) and drops the repo paths, the machine facts and the benchmark rule. Keep the
  repo's own skills as they are.
- [ ] Package it (one archive on a GitHub release is the simplest link to put on a
  static page), and test that it installs on a machine that has not cloned the repo.
- [ ] A short download link and instructions on the site, after you have tried them.
- [ ] The instructions must include the `CLAUDE.md` lines that make the skills load.
  Without them, with many skills installed, a symptom question loaded only the
  generic debugging skill in testing. The table is in the repo's `CLAUDE.md`.
- [ ] Say which cuTile version the skills describe (`=0.4.0`), and that 0.5.x was
  not tried beyond a trial build that failed to compile.
- [ ] Say how they were tested: 5 prompts, one run each, 18 of 18 checks with the
  skills and 16 of 18 without. That is a small test; do not present it as more.
- [ ] A section on the page then needs a short description of each skill; the one-line
  descriptions are in each `SKILL.md`.

## Check before publishing anything

- [ ] `docs/site/DESIGN.md` rules, and the site's own "Source" lines under each
  figure: the new tables follow them, but only a look at the render can confirm it (no
  browser was available when they were added; see below).
- [ ] Look at `#arc-results` at about 390 px wide and at 1440. Things to check: the
  four-column tables fit or scroll sideways inside their own region, the range under
  each median stays on one line, and the 2px rules open each budget group.
- [ ] Links: `index.html` footer "Milestone 2 report" and any new link must point at a
  file that exists on `main`, not only on a branch.
- [ ] `NOVELTIES.md` is not edited by anyone but its author; the site must not
  claim a novelty the file does not. It was not touched.
- [ ] The design detector reports 8 findings, the same 8 before and after the edit
  (rust plates' text contrast, which `PRODUCT.md` documents as large text only; plate
  padding; display headings at line height 1; the command blocks' colours). None is in
  the new block.

## Your items

- [ ]
