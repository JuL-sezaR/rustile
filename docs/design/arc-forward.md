# Design: ARC's shared trunk on managed tensors (steps 16 to 21)

Written 2026-12-07 (design phase). It is a spec, not a result. It is the
first part of Milestone 2 step c (issue #4) and continues
[arc-weights.md](arc-weights.md). `main` is at `c316259`
(PR #25): steps 1 to 15 are done and merged, Milestone 2 step b (ARC's
weights as managed tensors) is checked, and the site is up to date.

This round runs **the text path of ARC's lower twelve layers** (embedding,
layers 0 to 11, final norm) on tensors the manager holds, and checks it layer
by layer against a Python reference. The heads, the upper twelve layers, the
vision tower and the budget benchmark (step d) are not in this round.

Work on a new branch `arc-forward` from `main`.

## Progress

| Step | State |
|---|---|
| 16 | Done: this document, `config.json` in the download block, `tools/arc_reference.py` and the formulas below. |
| 17 | Done: `linear_bf16w`, `rmsnorm_zero_centered` (the norm is `1 + w`), `silu_mul`, `sigmoid_mul`, `add`, the `arcmodel` crate and its MLP half. Layers 0 to 11 match the reference (largest relative error 1.2e-6). |
| 18 | Done: `take_blocks`, `rotate_pairs`, `grouped_causal_attention`, the YaRN tables and full attention. The causal mask is built in the kernel (a `[T, T]` host mask would leave padded columns unmasked), and sequences were capped at 512 tokens (now 64, see "Review"). Layers 3, 7 and 11 match the reference; every intermediate of layer 3 is within 2.0e-6 relative. |
| 19 | Done: `causal_conv_silu`, `delta_decay`, `sigmoid`, `gated_delta` and linear attention. No separate probe: the first test of the real kernel was it, and `cutile` expressed everything (row loads, `mma` with a dimension of 1, the state carried through the token loop). The convolution shifts rows with `P @ x` rather than the gather view, so it adds no `unsafe`. All 12 mixer halves match the reference; every intermediate of layer 0 is within 4.7e-7 relative. |
| 20 | Done: `embed`, `layer` and `trunk`, and the real-file checks below. |
| 21 | Done: README, site copy (the detector reports the same 8 findings before and after; no browser here, so the page was not rendered) and a comment on issue #4. Reviewed and merged (PR #27, 2026-12-07); the follow-ups are at the end. |

## Rules (unchanged from the earlier rounds)

- Steps in order, one at a time. A test for every behavior change.
- Push each finished file with a brief commit message. No `Co-Authored-By`.
  Never push to `main` and never open a PR; the user does both.
- Never run `overbudget` or `kernelbench`. The user runs benchmarks. This
  round has none.
- README and site get only what is implemented and checked. Do not touch
  `NOVELTIES.md`.
- If `cutile` 0.4 cannot express something, stop, write down the exact error
  and what was tried under "Open questions" in the design doc, and hand back.
  No `unsafe` workarounds (the gather view's documented `unsafe` DSL calls
  are the one exception, already in the repo).
- `rust-reviewer` only when the user asks.

## What exists that this builds on

- `tilekernels`: `softmax`, `rmsnorm`, `gather` (I32 ids), `linear`
  (`x @ w^T + bias`, **x and w the same element type**; BF16 or F32 give F32
  out). The linear kernel already loops over K tiles inside one launch with a
  loop-carried accumulator (`tilekernels/src/kernels.rs:154`), so in-kernel
  loops with carried tiles work.
- `weights::arc::load` registers all 583 tensors (581 managed);
  `ArcWeights::layer(i)`, `find`, `embedding()`.
- cutile facts and limits: `docs/design/kernels.md`, "What cutile 0.4 can and
  cannot express". The ones that matter here: tile dims are powers of two;
  reads past the end are zero and stores past the end are dropped; no
  reduction across tiles in one launch, so a reduced row must fit one tile;
  BF16 to F32 conversion inside a kernel works; F32 to BF16 on store was
  never probed.
- Architecture summary: `docs/milestone-2-feasibility.md`, "The
  architecture". Everything below that says **verify** is not in that report
  and must be read from the reference implementation's source before coding.

## The reference, and what it fixed (step 16)

```sh
uv run tools/arc_reference.py ~/models/arc-1.0-20261111 ~/models/arc-ref/trunk.safetensors
```

`transformers` 5.26.0 and `torch` 2.15.0 (CPU), pinned in the script. The
file holds 105 F32 tensors of shape `[23, D]` and the 23 ids: `embed`; for
each layer `i`, `layers.i.{input, normed, mixer, mid, mid_normed, mlp,
output}`; `norm`; and the insides of layers 0 and 3 as `dbg.*`. `mid` is
`input + mixer`. It is 11 MB and is not in the repository.

Read from the source on 2026-12-07. Line numbers are
`transformers/models/qwen3_5/modeling_qwen3_5.py` of 5.26.0 unless said.
`eps = 1e-6` everywhere (`rms_norm_eps`). The config is ARC's
`text_config`: hidden 1024, MLP 3584, SiLU, no biases, 8 heads and 2
key/value heads of 256, 16 linear-attention heads of 128, convolution
width 4.

- **Decoder layer** (951 to 991): `mid = x + mixer(norm1(x))`, then
  `y = mid + mlp(norm2(mid))`.
- **Layer norm, final norm, q and k norm** (917 to 933):
  `y = x * rsqrt(mean(x^2) + eps) * (1 + w)`. **Zero-centred: `1 + w`.** The
  file agrees: the final norm's `w` runs from -0.78 to 5.31.
- **MLP** (912): `down(silu(gate(x)) * up(x))`.
- **Full attention** (852 to 897). `q_proj` gives `[T, 8, 512]`; each head's
  first 256 columns are q and its last 256 the output gate (863: per head,
  not all q then all gates). q and k are normed per head; v is not. The
  logits are `q k^T / sqrt(256)` (833), causal, softmax in F32. Query head
  `h` reads key and value head `h / 4`. The output is multiplied by
  `sigmoid(gate)` (894), then `o_proj`.
- **RoPE** (749 to 781, 168 to 190). Only the first `256 * 0.25 = 64`
  dimensions of each q and k head turn; the rest pass through. With `c`, `s`
  of length 64: `y[i] = x[i] c[i] - x[i + 32] s[i]` for `i < 32` and
  `y[i] = x[i] c[i] + x[i - 32] s[i]` for `i >= 32` (`rotate_half`). `c` and
  `s` are the 32 frequencies' cosines and sines, repeated twice, times the
  YaRN attention factor. `mrope_interleaved` mixes three position axes; for
  text all three are the token index, so it changes nothing here (it would
  with images).
- **YaRN** (`modeling_rope_utils.py` 346 to 501), with `theta = 1e7`,
  `dim = 64`, `factor = 4`, `original = 262144`, `beta_fast = 32`,
  `beta_slow = 1`, `truncate = true`:
  - `attention_factor = 0.1 ln(factor) + 1`, multiplied into both cos and
    sin, so it reaches the logits squared on the turned part;
  - `p[j] = theta^(2j / dim)`, `j < 32`;
  - `corr(n) = dim ln(positions / (2 pi n)) / (2 ln theta)`, **with
    `positions = original * 4 = 1,048,576` for ARC** (corrected 2026-12-15, see
    "Rotary range"; `transformers` uses `original`, which gives the pairs 14
    to 22 instead of ARC's 16 to 24),
    `low = max(floor(corr(beta_fast)), 0)`,
    `high = min(ceil(corr(beta_slow)), dim - 1)`;
  - `r[j] = 1 - clamp((j - low) / (high - low), 0, 1)` (`high += 0.001` if
    equal);
  - `inv_freq[j] = (1 / (factor p[j])) (1 - r[j]) + (1 / p[j]) r[j]`;
  - angle at position `t`: `t * inv_freq[j]`, in F32.
- **Linear attention** (599 to 737), for `T` tokens:
  1. `qkv = in_proj_qkv(x)`, `[T, 6144]`; `z = in_proj_z(x)`, `[T, 2048]`;
     `a = in_proj_a(x)`, `b = in_proj_b(x)`, `[T, 16]`.
  2. A causal depthwise convolution of `qkv` along the tokens, no bias,
     then SiLU: `y[t][c] = silu(sum_{j=0..3} w[c][0][j] * qkv[t - 3 + j][c])`,
     zeros before the first token. `w[c][0][3]` weighs the current token.
  3. Columns `0..2048` of that are q, `2048..4096` k, `4096..6144` v; head
     `h` is columns `128h..128h + 128` of each.
  4. `beta = sigmoid(b)` (649); `g = -exp(A_log) * softplus(a + dt_bias)`
     (651), both per token and head.
  5. In the delta rule (475 to 548, F32): q and k are each divided by
     `sqrt(sum x^2 + eps)`; q is then divided by `sqrt(128)` (510). Per
     head, from a state `S` of zeros, `[128 (key), 128 (value)]`, for each
     token `t`: `S *= exp(g_t)`; `delta = (v_t - S^T k_t) * beta_t`;
     `S += k_t delta^T`; `o_t = S^T q_t`. The reference computes this in
     chunks, which is the same mathematics; the Rust kernel steps token by
     token.
  6. Gated norm per head, over 128 (201 to 209):
     `o * rsqrt(mean(o^2) + eps) * w * silu(z)`. **`w`, not `1 + w`.**
  7. `out_proj`.

`linear_attn.norm.weight` and `A_log` are F32 in the file; every other
weight of the trunk is BF16.

## Decisions for this round (my calls; the user may override)

1. **Activations are F32, weights stay BF16.** A new mixed linear,
   `linear_bf16w(x: &Tensor<f32>, w: &Tensor<bf16>, bias)`, converts each
   weight tile to F32 inside the kernel (fact 6) and runs an F32 `mma`.
   Rejected: converting activations to BF16 between kernels (F32 to BF16 on
   store is unprobed, and it would add BF16 rounding the reference would also
   have to copy), and converting the weights to F32 at load (doubles their
   bytes under the budget).
   Since 2026-12-26 `arcmodel` calls `linear_bf16w_split` instead: the same
   operation and limit from three BF16 `mma`s (`kernels.md`).
2. **The reference runs in F32 on the CPU** with the BF16 weights upcast to
   F32. Then the Rust path and the reference compute the same arithmetic up
   to summation order, and the tolerance can be tight. CPU only, so no CUDA
   build of torch is needed in WSL.
3. **Fixed token ids, no tokenizer.** The reference and the test use one
   pinned list of 23 ids (not a power of two on purpose, so padding is
   exercised), written once in the script and in the test. The ids only have
   to be inside the vocabulary (248,320).
4. **Each layer is checked on the reference's own input**, not on the Rust
   output of the layer before. Errors do not accumulate, and a layer type can
   be checked before the others exist. One end-to-end check (embedding to
   final norm, chained) comes last.
5. **Short-sequence kernels, one tile per sequence.** Attention and the
   recurrence keep the whole sequence in one tile per head. A sequence
   longer than the tile limit returns `KernelError`. This is a stated
   Limitation, not a hidden one. No flash attention in this round.
   (Superseded: see "Long sequences (2026-12-20)".)
6. **A new crate `arcmodel`** for the forward pass (depends on `tiermem`,
   `tilekernels`, `weights`). `weights` stays a loader and `tilekernels`
   stays independent of the manager.
7. **No timing.** Correctness only. Step d measures.

## Steps

### 16. Design doc, download and reference

a. Commit this file as `docs/design/arc-forward.md` (with a Progress table
   like `arc-weights.md`), link it from `arc-weights.md` and comment on
   issue #4.
b. Download `config.json` from the pinned commit
   `0062084a85e6c454ee331e290d108f4c8b87f91d` into
   `$HOME/models/arc-1.0-20261111/` (it is not there now). Add it to the
   download block in `arc-weights.md`, with its sha256 once computed.
c. `tools/arc_reference.py`, a `uv` script with inline dependencies and
   **pinned versions** (torch CPU, transformers, safetensors). **Verify**
   with Context7 or the source that the pinned `transformers` has `qwen3_5`
   and how ARC's text config and its RoPE (`yarn-f4`: mrope sections 11, 11,
   10, theta 1e7, YaRN factor 4) are passed to it. Build only the text
   model's lower 12 layers (layers 0 to 11 are the unchanged base), load the
   weights from `model.safetensors` with a name mapping, cast to F32, run the
   23 ids, and save to `$HOME/models/arc-ref/trunk.safetensors` (not in the
   repo):
   - the embedding output,
   - each layer's input, its hidden state between the mixer and the MLP, and
     its output, `[23, 1024]` F32,
   - inside one linear-attention layer (0) and one full-attention layer (3):
     the intermediate tensors that steps 18 and 19 will compare (q, k, v
     after their norms, the RoPE cos and sin, the attention output before
     `o_proj`, the gates, the recurrence output before its norm),
   - the final norm's output.
   Running it is allowed (it is a reference, not a benchmark). Put the exact
   command in the design doc.
d. **Verify and write in the design doc** before step 17, from the
   `qwen3_5` source: whether its RMSNorm multiplies by `w` or by `1 + w`;
   the epsilon; how `q_proj`'s 4096 outputs split into q and the output gate
   (concatenated or per head interleaved); which quarter of each head RoPE
   rotates and in which pairing (halves or interleaved); how the YaRN factor
   changes the frequencies and whether it scales the attention logits;
   the linear-attention order of operations (conv then SiLU?, q and k L2
   norm?, the exact formulas for the decay from `A_log`, `dt_bias`,
   `in_proj_a` and for beta from `in_proj_b`, the delta-rule update, the
   gated norm with `in_proj_z`). Every formula with its source line.

### 17. The MLP block

- `linear_bf16w` and its CPU reference, tested like `linear` (shapes,
  non-multiple sizes, a hand-worked case, the existing tolerance table).
- Elementwise kernels in `tilekernels`: `silu_mul(gate, up)`, `add(a, b)`
  (residual), `sigmoid_mul(x, gate)`. Each with a CPU reference and a test
  at a size that is not a multiple of the tile.
- If step 16d says the norm is `1 + w`: an `rmsnorm` option or variant for
  it, tested. Do not change the existing `rmsnorm`'s meaning.
- `arcmodel`: `mlp(mgr, layer, x)` = norm, gate and up, `silu_mul`, down,
  residual. Ignored real-file test: layer 0's MLP half against the
  reference (input: the saved mixer-to-MLP hidden state).

### 18. Full attention (layers 3, 7, 11)

- RoPE: the cos and sin table is computed on the host in `f64` from the
  config (port the reference's YaRN code exactly, with its source line), then
  a kernel applies it to the rotated part of each head. Test the table
  against the reference's saved cos and sin, then the kernel against a CPU
  reference.
- q and k norm per head: `rmsnorm` over rows of 256 (view `[23 × heads, 256]`;
  if cutile cannot reshape a tensor without a copy, write that down).
- Attention: one kernel, one block per query head, the whole sequence in one
  tile: `S = q k^T * scale`, plus a causal mask passed in as an additive
  `[T, T]` F32 tensor built on the host (no in-kernel iota needed), softmax
  across the row in the tile, `S @ v`. Grouped heads: query head `h` reads
  key and value head `h / 4` (8 and 2 heads, dimension 256). Test against a
  CPU reference, including T = 1 and T = 23.
- Output gate (`sigmoid_mul`) and `o_proj`, then the residual.
- Ignored real-file test: layer 3's mixer half against the reference,
  intermediate tensors first, then the layer output.

### 19. Gated delta (layers 0 to 2, 4 to 6, 8 to 10). The hard one

- Start with a **probe** (a test, not shipped code): one block per head,
  a `[128, 128]` state tile carried through an in-kernel loop over the
  tokens, reading one token's row `[1, 128]` of k, v, q per iteration
  and storing one output row. If row loads, the outer product or the state
  update cannot be expressed, stop and write it down (rule above). Do not
  fall back to a CPU loop or one launch per token without asking.
- Then the pieces, each against a CPU reference: the causal depthwise
  convolution of width 4, the gate formulas from 16d, the recurrence, the
  gated per-head norm, `out_proj`.
- Ignored real-file test: layer 0's mixer half, intermediates first.

### 20. The trunk, under a budget

- `arcmodel::trunk(mgr, arc, ids) -> Tensor<f32>`: gather (ids as
  `Tensor<i32>`), then for each layer `ensure_resident(&arc.layer(i))` and
  the layer, then the final norm. Hand the manager the access order with
  `expect_accesses` (embedding, layers 0 to 11, norm).
- Ignored real-file tests:
  1. every layer's output against the reference (each on the reference's
     input), and the chained output after the final norm;
  2. **the same output bit for bit** with the manager at a budget that holds
     everything and at 768 MiB (the step b test budget), where layers are
     evicted and reloaded. Eviction is clean, so any difference is a bug.
     Print the counters, as the step b test does; assert no bytes back to host.
- Tolerance: record each layer's max absolute error and max relative error
  (against the largest absolute reference value) in the design doc. Start
  with 1e-4 relative per layer; if a layer is over it, find out why before
  loosening, and write down why it was loosened.

### 21. README, site, issue

- README: the `arcmodel` crate row, a section on the trunk check (what was
  compared, against which reference and versions, the errors per layer type,
  the date, the GPU), the new kernels in the `tilekernels` list, and
  Limitations (one tile per sequence; weights BF16, activations F32; the
  heads and upper layers do not run yet; no timing). (As of 2026-12-07. The
  signal heads and, with the upper layers, the question head run now: see
  below.)
- Site (`docs/site/index.html`, copy only, same markup): the Milestone 2
  rows, the kernel list, the crate list, Limitations. Same checks as last
  time (the detector before and after, the same findings).
- Comment on issue #4 with what was checked.
- Hand back for review.

## Not in this round (do not implement)

- The signal heads (the activation between their two layers is not named in
  the release; it needs a source first) and the question head (upper
  layers, pointer).
- The vision tower and the routing heads.
- Step d: the benchmark at full, half and quarter budgets. Needs this round
  first; the user runs it.
- Long sequences, flash attention, a KV cache, batching.
- Row-level residency for the embedding table; reading tensors straight into
  page-locked memory.

## Other open work (not this round, for the user to schedule)

- #7: prefetch on a written workload raises reloads per epoch.
- #8: review follow-ups for the host pool and write back.
- #12: kernelbench cases differ by more than their own spread (about 35%).
- #10: ideas to sort into `NOVELTIES.md` or drop (the user's call).

## Results (step 20)

**Superseded by "Rotary range (2026-12-15)" below.** These figures were
measured against a reference with `transformers`' own rotary range (pairs 14
to 22), which is not ARC's. They are kept as written.

`arcmodel/tests/trunk.rs`, release build, RTX 5080 Laptop, WSL2, 2026-12-07,
against `transformers` 5.26.0 in F32. All seven tests passed. Errors are the
largest absolute difference, and that difference over the largest magnitude
in the reference tensor; the limit is 1e-4 and nothing came near it, so it
was not changed. Each row runs on the reference's own input.

| Layer | Mixer | Mixer half: abs, rel | MLP half: abs, rel | Whole layer: abs, rel |
|---|---|---|---|---|
| 0 | linear | 3.0e-07, 3.2e-07 | 2.4e-07, 4.0e-07 | 3.9e-07, 6.6e-07 |
| 1 | linear | 4.8e-07, 3.1e-07 | 4.2e-07, 4.3e-07 | 4.5e-07, 4.7e-07 |
| 2 | linear | 3.6e-07, 2.1e-07 | 4.8e-07, 3.4e-07 | 7.7e-07, 5.6e-07 |
| 3 | full | 4.8e-07, 3.1e-07 | 1.2e-06, 1.2e-06 | 1.3e-06, 1.3e-06 |
| 4 | linear | 7.2e-07, 4.6e-07 | 4.2e-07, 3.7e-07 | 6.0e-07, 5.3e-07 |
| 5 | linear | 3.0e-07, 1.9e-07 | 3.0e-07, 2.5e-07 | 4.8e-07, 4.0e-07 |
| 6 | linear | 1.2e-06, 3.0e-07 | 2.4e-07, 5.9e-08 | 1.2e-06, 3.0e-07 |
| 7 | full | 1.4e-06, 5.9e-07 | 2.4e-07, 1.2e-07 | 1.4e-06, 7.0e-07 |
| 8 | linear | 2.4e-07, 1.2e-07 | 2.4e-07, 1.2e-07 | 2.4e-07, 1.2e-07 |
| 9 | linear | 2.4e-07, 1.2e-07 | 1.3e-07, 6.8e-08 | 1.8e-07, 9.1e-08 |
| 10 | linear | 3.6e-07, 1.7e-07 | 2.4e-07, 1.1e-07 | 5.4e-07, 2.5e-07 |
| 11 | full | 2.4e-07, 1.8e-07 | 2.4e-07, 2.1e-07 | 2.4e-07, 2.1e-07 |

- The intermediates inside layers 0 and 3 are all within 2.0e-6 relative.
- The embedding rows are bit for bit the reference's.
- Chained from the token ids through the final norm: 3.5e-5 absolute,
  8.4e-7 relative.
- **At 768 MiB the output is bit for bit the one with room for everything**,
  on two requests in a row. After the first: 1 eviction (the embedding
  table), 161 reloads. After the second: 66 evictions, all clean, 226
  reloads, 1,717,979,264 bytes to the device, 0 bytes to the host, peak
  resident 803,932,736 bytes.

## Review (2026-12-07)

A reading-only review of the branch led to five changes (commit `420be6c`):

1. **Sequences stop at 64 tokens**, down from 512. Only tiles up to 64 had
   been compiled by a test. A probe run at 1, 17, 100 and 512 tokens used all
   31 GiB of host memory in `ptxas`. The suspects, unconfirmed, are the
   `[tokens, tokens]` tiles of attention and the convolution.
2. Heads stop at 256 (attention, `take_blocks`, `rotate_pairs`) and 128
   (`gated_delta`).
3. `trunk` clears the access plan before and after, so a failed pass leaves
   nothing behind (`Manager::expected_accesses` lets a test see it).
4. `take_blocks` no longer overflows on a huge `first`.
5. Doc comments moved back to their items.

All seven earlier real-file tests reran with the same figures, and two new
ones pass: no plan left behind, and 64 tokens whose first 23 rows match the
reference (7.3e-7 relative).

Longer sequences need kernels that work in blocks of a fixed size. That and
the smaller findings are in a follow-up issue (#26).

## Follow-ups (2026-12-13)

Branch `arc-followups`, from `main` after PR #27. Items from issue #26 and one
that was not in it.

1. **`layer` and `mixer` refuse a sequence over 64 tokens before launching
   anything.** Before, they made the weights resident and ran the norm and
   projections first, and a kernel refused afterwards (`ModelError::Kernel`
   instead of `ModelError::Input`). The check is now a function of the shape
   (`check_hidden`), tested without a GPU. `mlp` still has no limit: it holds
   no sequence in one tile.
2. **`embed` and `trunk` return `ModelError::Missing` instead of panicking**
   when the weights have no embedding table. `ArcWeights::embedding` is
   unchanged. `trunk` now looks the table up before the final norm, so a set
   with neither names the table.
3. **A bad value stays where it belongs.** Three kernels combined rows with an
   `mma` against a matrix of zeros, and `0 * inf` is NaN. Each test puts an
   `inf` or a NaN in one input element of an 8-token sequence, requires every
   element that does not read it to match the CPU reference, and requires that
   some element that does is not finite.
   - `causal_conv_silu`: an `inf` in the last token's input spoiled its channel
     in every earlier row. Failed before, passes after.
   - `gated_delta`: an `inf` in `q` of the last token spoiled that head in every
     earlier row. Failed before (the case seen was `q`); passes after for `q`,
     `k` and `v`.
   - `grouped_causal_attention` (not in #26): an `inf` in `v` of the last token
     spoiled that column in every earlier row of the heads reading it, because
     a later token's weight is exactly 0. `q` and `k` were already contained.
     Failed before for `v`, passes after.
   Each test stops at its first failing case, so the red run showed only that
   case; after the fix all cases pass, `inf` and NaN, in `q`, `k` and `v`.

   How: `gated_delta` puts a token's output row into the tile with a `select`
   on the row index. The convolution and attention take the product on the
   input with its non-finite values set to 0, and take a second product on a
   0/1 flag of where they were; a row that receives a flag is NaN. So **an
   `inf` in the convolution input or in attention's `v` comes out as NaN, not
   `inf`**. cutile 0.4 has no `f32::NAN` and no `f32::MAX` constant ("Constant
   not supported"), so NaN is `inf - inf` and finiteness is `x - x == 0`.
4. **CI runs the unit tests that need no GPU** of `tilekernels` and `tiermem`.
   The one `tiermem` unit test that opens a device is skipped by name there and
   still runs in the `gpu` job.

Rerun on 2026-12-13, release build, RTX 5080 Laptop, WSL2, all nine real-file
tests (`arcmodel --test trunk`, 52 s): they pass with the figures above
unchanged. The worst layer is 1.3e-6 relative (layer 3), the chain from the
ids 8.4e-7, and the first 23 rows of 64 tokens 7.3e-7. At 768 MiB the output is
again bit for bit the roomy one: after the second request 66 evictions, all
clean, 226 reloads, 1,717,979,264 bytes to the device, 0 to the host, peak
resident 803,932,736. All `tilekernels` tests pass (debug build).

Not done, and still open in #26: sequences over 64 tokens, and the two
performance items (a bias-free linear entry, the rotary tables built once per
pass), which wait for a timed trunk. (Done since, see "Long sequences".)

## Rotary range (2026-12-15)

Branch `arc-signals-bench`, issue #30.

**What was wrong.** YaRN blends the kept and the divided frequencies over a
range of pairs. `arcmodel/src/rope.rs` computed it from 262144 positions, as
`transformers` does, which gives pairs 14 to 22. ARC was trained and served
with a positions factor of 4 (`262144 * 4`), which gives pairs **16 to 24**.
Inverse frequencies 15 to 23 were off by up to 43%. The reference
(`tools/arc_reference.py`) is `transformers`, which has the same 14 to 22, so
the two sides agreed on the wrong model: until this fix the trunk matched
`transformers` but not ARC.

**Evidence.**

- `rayline-ai/vllm-arc` at `a7128a15904a123a61af337d2f88a9e608735f03`,
  `docs/vllm-internals.md` section 1: "The ARC encoder was trained and
  qualified with a positions factor of 4 (correction range (16, 24)). vLLM
  0.33.0 uses 1 unless video pruning is on (range (14, 22)), which moves 9 of
  32 inverse frequencies." Their start-up probe (`rope_effective_check` in
  `vllm_arc/engine/startup.py`) compares the built frequencies with
  `FORK_YARN_INV_FREQ` by the sha256 of their F32 bytes, and reports the
  differing pairs on a mismatch.
- Those 32 values have the sha256 the file states (`07e55d7e...`). The formula
  with 16 to 24 matches them to 8.9e-8 relative (one F32 step is 6e-8 to
  1.2e-7); with 14 to 22, pairs 15 to 23 differ.
- Effect on the trunk's output on the golden requests (a throwaway probe, not
  in the repository): 2.3e-5 of the largest value at 23 tokens, 5.7e-5 at 61,
  4.6e-4 at 321.

**Not checked.** The public signal goldens (`goldens.signals.jsonl`) come from
a BF16 engine and cannot tell the two ranges apart: the difference is far
below their noise. The evidence is Rayline's written statement and their
table, not a result of theirs that we reproduce.

**What changed.**

- `arcmodel/src/rope.rs`: `CORRECTION_POSITIONS = 262144 * 4`, used by the
  correction. A unit test holds `inverse_frequencies()` to Rayline's table as F32 bits
  (within 1.2e-7 relative); before the change it failed for pairs 15 to 23 and
  no others. The test for the ramp now names 16 and 24.
  `attention_factor()` stays at `0.1 ln 4 + 1 = 1.1386`; the signal goldens
  support it (without it the best error is about five times larger).
- `tools/arc_reference.py` replaces the rotary module's `inv_freq` by the same
  table (copied, not recomputed, so the script and the Rust formula stay
  independent). Before it does, it checks that the built-in frequencies differ
  from the table in pairs 15 to 23 and nowhere else, so a `transformers`
  release that changes them is noticed. The saved file's metadata names the
  source.

**Results.** `arcmodel/tests/trunk.rs`, release build, RTX 5080 Laptop, WSL2,
commit `835fd6f`, all nine tests passed (49 s), against the regenerated
reference. Raw output:
[benchmarks/reference/2026-12-15-trunk-tests-rotary-16-24.txt](../benchmarks/reference/2026-12-15-trunk-tests-rotary-16-24.txt).
Same columns and limit (1e-4) as the 2026-12-07 table under "Results (step
20)", which this replaces.

| Layer | Mixer | Mixer half: abs, rel | MLP half: abs, rel | Whole layer: abs, rel |
|---|---|---|---|---|
| 0 | linear | 3.0e-07, 3.2e-07 | 2.4e-07, 4.0e-07 | 3.9e-07, 6.6e-07 |
| 1 | linear | 4.8e-07, 3.1e-07 | 4.2e-07, 4.3e-07 | 4.5e-07, 4.7e-07 |
| 2 | linear | 3.6e-07, 2.1e-07 | 4.8e-07, 3.4e-07 | 7.7e-07, 5.6e-07 |
| 3 | full | 4.8e-07, 3.1e-07 | 1.2e-06, 1.2e-06 | 1.3e-06, 1.3e-06 |
| 4 | linear | 4.8e-07, 3.1e-07 | 3.0e-07, 2.7e-07 | 3.6e-07, 3.2e-07 |
| 5 | linear | 3.6e-07, 2.3e-07 | 4.2e-07, 3.5e-07 | 7.2e-07, 6.0e-07 |
| 6 | linear | 1.2e-06, 3.0e-07 | 4.8e-07, 1.2e-07 | 1.2e-06, 3.0e-07 |
| 7 | full | 1.4e-06, 5.9e-07 | 1.5e-07, 7.3e-08 | 1.4e-06, 7.0e-07 |
| 8 | linear | 3.6e-07, 1.7e-07 | 2.4e-07, 1.2e-07 | 5.4e-07, 2.7e-07 |
| 9 | linear | 2.4e-07, 1.2e-07 | 1.2e-07, 6.1e-08 | 2.4e-07, 1.2e-07 |
| 10 | linear | 3.6e-07, 1.7e-07 | 2.4e-07, 1.1e-07 | 4.2e-07, 1.9e-07 |
| 11 | full | 3.0e-07, 2.3e-07 | 1.8e-07, 1.6e-07 | 2.7e-07, 2.4e-07 |

- The intermediates inside layers 0 and 3 are all within 2.0e-6 relative (the
  largest, 1.9e-6, is layer 3's attention output).
- The embedding rows are bit for bit the reference's.
- The rotary tables: `dbg.cos` 8.9e-7 absolute, `dbg.sin` 5.7e-7 (limit 2e-6).
- Chained from the token ids through the final norm: 2.9e-5 absolute, 7.0e-7
  relative. The first 23 rows of the 64-token run: 2.7e-5 absolute, 6.6e-7
  relative.
- At 768 MiB the output is again bit for bit the roomy one, with the same
  counters as before: after the second request 66 evictions, all clean, 226
  reloads, 1,717,979,264 bytes to the device, 0 to the host, peak resident
  803,932,736.

**Would the tests have seen the bug?** With the new code against the old
14-to-22 reference (kept as `trunk-14-22.safetensors`), two of the nine fail:
`the_rotary_tables_match_the_reference` (`dbg.cos` 1.3e-5 against 2e-6) and
`a_full_attention_layer_matches_the_reference_step_by_step` (layer 3's
`q_rope` 5.2e-4 relative against 1e-4). The whole-layer checks and the chained
check pass (the chain moves by 1.8e-5 relative). So at 23 tokens only those two
tests see the range, and only because the reference now has ARC's. A check at
a few hundred tokens would see it in the chain too (4.6e-4 at 321 tokens);
that needs sequences over 64 tokens.

## The signal heads' activation (inferred, 2026-12-15)

Each head is a standardization, two linear layers and a Platt map, read from
`norm(h_12)` at the last token of the request (the last readout offset in
Rayline's fixture is the last token in all 26 rows):

```text
x = (h - mean) / scale
z = net.2.weight @ act(net.0.weight @ x + net.0.bias) + net.2.bias
p = sigmoid(platt[:, 0] * z + platt[:, 1])        # platt is F64
```

The tensors are `signals.<head>.{mean, scale, net.0.weight, net.0.bias,
net.2.weight, net.2.bias, platt}`. **Nothing in the release, in `vllm-arc` or
in `rayline-cli`, and nothing in the technical report, names `act`.** It is
*inferred* here from results, not published.

**Method.** `tools/signal_activation.py` puts each of 11 candidates in place of
`act`, runs the F32 reference trunk (ARC's rotary table) on the token ids of
the 26 golden requests that carry probabilities (28 of the 54 rows have empty
`scopes`), 30 probabilities each, 780 in all, and takes the absolute
difference from the published probabilities. Same setup for every candidate.
The output is in
[benchmarks/reference/2026-12-15-signal-activation.txt](../benchmarks/reference/2026-12-15-signal-activation.txt)
(commit `ea858bb`, 25 s on the CPU).

| Candidate | Largest error | Mean error |
|---|---|---|
| **ReLU** | **0.0254** | **0.0012** |
| Leaky ReLU (0.01) | 0.0319 | 0.0015 |
| GELU (exact) | 0.0909 | 0.0060 |
| GELU (tanh) | 0.0910 | 0.0060 |
| Mish | 0.1304 | 0.0110 |
| SiLU | 0.1577 | 0.0148 |
| Softplus | 0.2460 | 0.0180 |
| ELU | 0.4108 | 0.0351 |
| Sigmoid | 0.6320 | 0.1245 |
| Tanh | 0.9453 | 0.2380 |
| None (identity) | 0.9929 | 0.1987 |

On the 20 rows of at most 64 tokens (the ones `arcmodel` could run on 2026-12-15): ReLU
0.0254 and 0.0012, GELU 0.0909 and 0.0064, SiLU 0.1577 and 0.0154.

**What this supports.** Of 11 candidates, ReLU is closest by a wide margin
(3.6 times lower largest error than GELU, and its mean error is 5 times
lower). A leaky ReLU with a slope between -0.02 and 0.02 is no better: the
mean error is smallest at slope 0 (0.00120, against 0.00122 at +0.002 and
0.00121 at -0.002), and rises on both sides.

**What it does not support.**

- It is not an exact match. The remaining error, 0.0254 at most and 0.0012 on
  average, is of the size that two precisions give by themselves: our own F32
  and BF16 runs of the same trunk differ by 0.0256 at most and 0.0012 on
  average. That is consistent with the goldens coming from a BF16 engine; it
  does not prove it. Our BF16 run is no closer to the goldens than the F32 one
  (0.0419 and 0.0017), which fits: two BF16 implementations do not agree with
  each other either.
- The slope is not pinned to exactly 0. The mean error is flat within ±0.002
  of it, and the *largest* error is slightly lower at +0.002 (0.0247). The
  data say "ReLU, or a leaky one with a very small slope".
- An activation outside the 11 that behaves almost like ReLU cannot be ruled
  out.

`vllm-arc`'s `stage_one` head also uses ReLU, which is a hint and not evidence
for these heads.

### Golden files

`~/models/arc-goldens` holds what `tools/arc_goldens.py` reads (about 450 KB):

```sh
mkdir -p ~/models/arc-goldens && cd ~/models/arc-goldens
HF=https://huggingface.co/rayline-ai/ARC-1.0/resolve/3b581eac6613d0bc680d28059bd643dbbd3d8304
curl -fsSL -o goldens.signals.jsonl $HF/goldens.signals.jsonl
curl -fsSL -o provenance.json $HF/provenance.json
curl -fsSL -o manifest.json $HF/question_head/qh4in-full-e3/manifest.json
curl -fsSL -o tokens.jsonl https://raw.githubusercontent.com/rayline-ai/rayline-cli/7096ee7537069b784411550864af9f705452343f/crates/rayline-arc-input/tests/fixtures/arc-1.0-20261111-goldens.jsonl
sha256sum -c <<'EOF'
881858c6cef513b1b39d3adba5708175abbff63d3387abc2a46f57d948c0e462  goldens.signals.jsonl
a60e609f3d420e9ec8166a8fe5b3a8c79adaf8b1a1bbb01a405af01158c3530b  provenance.json
8cce3fd341f2ff591d48cadd699385a8f37ad3c464a467167587d6648091dd0a  manifest.json
e2d2368e6a23e7eaed0d28af4d04fd63b13296d19cdd346351a42ac40b458307  tokens.jsonl
EOF
```

`manifest.json` is the question head's ("The question head" below reads it; it
also needs the release's tokenizer). The goldens and the token
fixture name a request differently (`...@4a773c` suffix, and 3 of the
fixture's 54 rows repeat another's request), so rows are matched by request
body; `python3 -I tools/arc_goldens.py ~/models/arc-goldens` prints what it
finds (26 rows, 780 probabilities, 23 to 274 tokens, 20 rows at most 64).

## Long sequences (2026-12-20)

Branch `arc-long-sequences`, issue #26.

**What changed.** `causal_conv_silu`, `gated_delta` and
`grouped_causal_attention` held a whole sequence in one tile. They now work in
blocks of at most 64 tokens; how each does it is in
[kernels.md](kernels.md), "Sequence lengths". `arcmodel::MAX_TOKENS` is
`tiles::MAX_SEQUENCE`, 512 (was 64). `rope::cos_sin` returns a `Result`,
since it is public and takes any length.

Also from #26, neither meant to change a result: `trunk` builds the rotary
tables once per pass instead of once per full attention layer, and
`linear_bf16w` without a bias launches an entry that has none, instead of
allocating and adding zeros. The trunk's output bytes at 23, 65 and 512 tokens
were compared before and after the two: identical. `ArcWeights::embedding`
returns an `Option` instead of panicking.

**Checked.** Release build, RTX 5080 Laptop, WSL2, commit `7775e38`. Raw
output:
[benchmarks/reference/2026-12-20-trunk-tests-long-sequences.txt](../benchmarks/reference/2026-12-20-trunk-tests-long-sequences.txt)
(13 tests, trunk only) and
[benchmarks/reference/2026-12-20-signals-test-26-requests.txt](../benchmarks/reference/2026-12-20-signals-test-26-requests.txt)
(trunk and signal heads). The real-file loading test of `weights`, run again
for the `embedding()` change, passed:
[benchmarks/reference/2026-12-20-weights-arc-test.txt](../benchmarks/reference/2026-12-20-weights-arc-test.txt).

| Check | Result | Limit |
|---|---|---|
| Final norm at 321 tokens (`long.safetensors`, `turns`) | 3.3e-6 relative (1.5e-4 absolute) | 1e-4 |
| Final norm at 512 tokens (`repeated`) | 3.2e-6 relative (1.4e-4 absolute) | 1e-4 |
| Chained through the final norm, 23 tokens | 8.8e-7 relative | 1e-4 |
| First 23 rows of 512 tokens against the 23-token reference | 9.3e-7 relative | 1e-4 |
| `trunk` against its layers run one by one, 65 tokens | bit for bit | - |
| 768 MiB against room for everything, 23 and 512 tokens | bit for bit, 66 evictions, all clean | - |
| Signal heads, all 26 requests, against the reference's own heads | largest difference 3.5e-6 | 1e-4 |
| Signal heads against the published results | largest 0.0254, mean 0.0012 | 0.04, 0.003 |

The kernels themselves are tested against their CPU references at 1, 16, 17,
63, 64, 65, 66, 67, 100, 128, 129, 321 and 512 tokens
(`tilekernels/tests/{attention,delta}.rs`).

**Not checked.** At 321 and 512 tokens only the final norm is compared: each
layer and each intermediate only at 23 tokens. Nothing over 512 tokens was run.
Nothing was timed.

## The question head: reference and the BF16 gate (2026-12-19)

`tools/arc_reference.py --question` computes what the head's `manifest.json`
states, in `transformers` 5.26.0 on the CPU:

```text
24 layers: the trunk's 12, then 12 to 23 from upper.safetensors (15, 19, 23 full)
hidden  = final norm of layer 23's output (the trunk's norm weight)
query   = hidden at the last token
options = hidden at each option line's last token
logits  = (k(options) @ q(query)) / sqrt(256) * exp(log_scale)        # F32
p       = softmax(logits / T)     T: noul 1.20193, choice 1.03859, score 1.8292
```

The input is a golden conversation's token ids followed by the question:

```text
<|im_start|>user\nQuestion about the text above: {question}\n{header}\n
{id}: {text}\n            one per option; just {id}\n if text is empty or equals id
<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```

**What this can and cannot show.** We found no public goldens for this head.
The file shows what the formula gives in `transformers`; a match in `arcmodel`
would show that Rust computes the same formula, not that the formula gives
Rayline's answers. Three assumptions, none published:

1. The suffix is tokenized as one piece for the opening, one per option line
   and one for the tail (the manifest names `suffix_pieces`, which is not in
   the release). For the 12 rows here, tokenizing the suffix in one piece gives
   the same ids, so this one changes nothing on them.
2. A yes-or-no (`noul`) question's option ids are `true` and `false`.
3. The manifest writes line breaks as a backslash and an `n` in `user_open`, in
   `option_line` and in the role blocks of `rendering.prefix`; only `tail` has
   real newlines. The golden fixture's role blocks, which `prefix` describes the
   same way, have real newlines, so all are read as newlines. Reading the
   opening literally gives different probabilities (by up to 0.048 in a run made
   before this was noticed).

Download the tokenizer (the release's, same commit as the signal goldens):

```sh
mkdir -p ~/models/arc-tokenizer && cd ~/models/arc-tokenizer
curl -fsSL -o tokenizer.json https://huggingface.co/rayline-ai/ARC-1.0/resolve/3b581eac6613d0bc680d28059bd643dbbd3d8304/tokenizer.json
echo '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42  tokenizer.json' | sha256sum -c
```

```sh
uv run tools/arc_reference.py --question ~/models/arc-goldens \
    ~/models/arc-tokenizer/tokenizer.json ~/models/arc-1.0-20261111 \
    ~/models/arc-ref/question.safetensors
```

**Rows.** Four golden conversations (`synthetic-turns-0:0`, `0:1`, `0:3`,
`3:6`: 23, 70, 164 and 321 tokens), each with three questions, so row
`i = 3 * conversation + question`: `noul` "Is this about mathematics?"
(`true`, `false`); `choice` "What is the user asking for?" (`a` "a
calculation", `b` "a translation", `c` "legal advice"); `score` "How complex is
the request?" (`1` "trivial", `2` "moderate", `3` "hard").

**Checks the script makes** (it stops if one fails): the manifest's and the
tokenizer's sha256; each of the 159 upper and 3 pointer tensors against the
manifest's shape, type and sha256; layers 0 to 11 of the 24-layer model and
their norm give the 12-layer trunk reference's values bit for bit (the fixed
23 ids and the four conversations), and inside the question runs the
conversation's last token is within 1e-4 relative of the trunk's (1.2e-6
measured); `torch`'s BF16 rounding of every rounded upper weight is round half
to even, and a NaN stays NaN. `torch` writes every NaN as `0xFFFF` (see the
saved table); the Rust test only asks that a NaN stays NaN.

**The BF16 gate.** Every row runs twice: the upper weights in F32, as the file
holds them, and rounded to BF16 (all but `linear_attn.A_log` and
`linear_attn.norm.weight`: 18 tensors, 5,184 bytes, stay F32). The pointer
stays F32. Limit: probabilities move by at most 0.01 and no top option changes.

| Row | Tokens | Question | Probabilities (upper in BF16) | Largest change from F32 |
|---|---|---|---|---|
| 0 | 57 | noul | 0.8497 0.1503 | 0.000234 |
| 1 | 69 | choice | 0.9112 0.0442 0.0445 | 0.000131 |
| 2 | 70 | score | 0.1574 0.6853 0.1573 | 0.000608 |
| 3 | 104 | noul | 0.7465 0.2535 | 0.000931 |
| 4 | 116 | choice | 0.9153 0.0413 0.0434 | 0.000142 |
| 5 | 117 | score | 0.7323 0.1702 0.0975 | 0.000973 |
| 6 | 198 | noul | 0.6958 0.3042 | 0.000186 |
| 7 | 210 | choice | 0.9106 0.0415 0.0478 | 0.000097 |
| 8 | 211 | score | 0.5700 0.3257 0.1043 | 0.001019 |
| 9 | 355 | noul | 0.1634 0.8366 | 0.000154 |
| 10 | 367 | choice | 0.9365 0.0321 0.0315 | 0.000017 |
| 11 | 368 | score | 0.7754 0.1594 0.0652 | 0.000867 |

**The gate passes:** the largest difference is **0.001019** (row 8) and no top
option changes. The upper layers are rounded to BF16 (path B2), and the saved
file comes from the BF16 run.

**The file** (86 tensors): for each row `i`, `row{i}.ids` and `row{i}.options`
(I64; the offset of each option line's last token), `row{i}.kind` (I64 `[1]`:
0 noul, 1 choice, 2 score), `row{i}.logits` and `row{i}.probabilities` (F64);
for row 1 also `row1.layers.{n}.input` and `.output` (F32 `[69, 1024]`) for
layers 12 to 23; `round.input` (F32) and `round.bf16`, 41 roundings from
`torch`: ties both ways, subnormals, the largest finite values, infinities and
NaN.

### In Rust (2026-12-20)

`arcmodel::question(mgr, arc, &Question { ids, options, kind })`
(`arcmodel/src/question.rs`) declares its own access order (the embedding
table, layers 0 to 23, the final norm, the pointer's three tensors), runs the
trunk's part up to layer 11's output before the norm, layers 12 to 23 on it,
the norm, and `gather`s the query row and the option rows for the pointer. The
dot products, the scale and the softmax are on the host in F64. It takes token
ids and offsets; it does not render. Each question runs all 24 layers again.

`arcmodel/tests/question.rs` (ignored, real files; `ARC_DIR` and
`ARC_QUESTION`) checks each upper layer on the reference's input and all 24
chained from the ids (row 1, 69 tokens), the 12 rows end to end, and a 600 MiB
budget against room for everything. The largest errors: upper layers 1.4e-6 and
the chain 1.3e-6 relative; logits 4.5e-6 relative per logit, probabilities
1.1e-6 absolute, the same top option in 12 of 12 (limits 1e-4); the same bits at
600 MiB. The raw output is in
[../benchmarks/reference/2026-12-20-question-tests.txt](../benchmarks/reference/2026-12-20-question-tests.txt).

**Not checked.** Upper layers one by one at any length but 69 tokens, and no
intermediate inside them. Real weights with more than 3 options (10 and 64 are
only checked to be accepted). The manifest's `base_model.trunk_lower_digest`,
which covers the embedding table, layers 0 to 11 and the final norm, could not
be reproduced (the manifest names a `lower_digest` but does not say how it
computes), so whether the release's trunk is the one the head was trained on is
unchecked. Timing: `arcmodel/examples/questionbench.rs`, run on 2026-12-24 in 3
processes at 64 tokens and 2 at 512 (see the README).

## Recheck on the merged code (2026-12-23)

Every real-file check and the workspace tests, run once each at commit
`14d768d`, RTX 5080 Laptop (driver 621.47), WSL2. All passed. Long sequences,
the question head and host rows are in `main` (pull requests #35 to #40). The
commit tested is on `m2-finish`, which is ahead of `main` by tests, two
benchmark columns with their table script, and the write-up of one trunk run;
it changes no file under a crate's `src/`. The model and reference files have
the sha256 recorded before.

| Command | Tests run | Failed |
|---|---|---|
| `cargo test --release -p arcmodel --test trunk --test signals --test question`, ignored tests | 24: trunk 17, signals 1, question 6 | 0 |
| `cargo test --release -p arcmodel --example trunkbench --example questionbench`, ignored tests | 3: 2 and 1 | 0 |
| `cargo test --release -p weights --test arc`, ignored test | 1 | 0 |
| `cargo test --workspace` | 427 (26 more are ignored) | 0 |

The largest errors, relative unless marked. "Before" is this document's figure:
2026-12-15 for the layers, intermediates and rotary tables, 2026-12-20 for the
rest.

| Check | Now | Before | Limit |
|---|---|---|---|
| Lower layers one by one, 23 tokens (worst: layer 3) | 1.3e-6 | 1.3e-6 | 1e-4 |
| Intermediates in layers 0 and 3 (worst: layer 3's attention) | 1.9e-6 | 1.9e-6 | 1e-4 |
| Rotary tables, absolute: `dbg.cos`, `dbg.sin` | 8.9e-7, 5.7e-7 | 8.9e-7, 5.7e-7 | 2e-6 |
| Chained through the final norm, 23 tokens | 8.8e-7 | 8.8e-7 | 1e-4 |
| Final norm at 321 tokens | 3.3e-6 (1.5e-4 absolute) | 3.3e-6 (1.5e-4) | 1e-4 |
| Final norm at 512 tokens | 3.2e-6 (1.4e-4 absolute) | 3.2e-6 (1.4e-4) | 1e-4 |
| First 23 rows of 512 tokens against the 23-token reference | 9.3e-7 | 9.3e-7 | 1e-4 |
| Upper layers one by one, 69 tokens (worst: layer 23) | 1.4e-6 | 1.4e-6 | 1e-4 |
| All 24 layers chained, 69 tokens | 1.3e-6 | 1.3e-6 | 1e-4 |
| Question logits, 12 rows, per logit | 4.5e-6 | 4.5e-6 | 1e-4 |
| Question probabilities, 12 rows, absolute | 1.1e-6 | 1.1e-6 | 1e-4 |
| Signal heads against the reference's heads, 26 requests, absolute | 3.5e-6 | 3.5e-6 | 1e-4 |
| Signal heads against the published results, absolute: largest, mean | 0.0254, 0.0012 | 0.0254, 0.0012 | 0.04, 0.003 |

The checks that compare bits print no error and passed: the embedding rows
against the reference; `trunk` against its layers run one by one at 65 tokens;
768 MiB against room for everything at 23 and 512 tokens (66 evictions after
the second request, all clean, as before); 600 MiB against room for everything
for two questions; and host rows against the device table, for the trunk at 23
and 321 tokens and for two questions. All 12 questions have the reference's top
option.

**The three access plan tests** are new. Each runs one pass with room for
everything and a prefetch depth of 28, and reads the trace.

- `the_trunk_prefetches_its_weights_in_the_order_it_uses_them` adds that every
  weight after the embedding table is prefetched once, in the order the pass
  uses them, and that none is reloaded without a prefetch before it.
- `the_trunk_with_host_rows_prefetches_its_layers_and_never_the_table` adds the
  same for host rows, from layer 1 to the norm, with no prefetch of the table;
  a table declared ahead of layer 0 would not show.
- `the_question_prefetches_its_weights_in_the_order_it_uses_them` adds the same
  for a question of 69 tokens, through all 24 layers, the norm and the
  pointer's three tensors.

None of the three sees whether the first stage was declared, a second
declaration of a tensor already on the device, or two neighbouring later stages
asked for the other way round.

**Not checked.** The tests in `trunkbench` and `questionbench` that are not
ignored: none of the four commands runs them. The ignored kernel test
`wide_row` (softmax over 248,320 columns, run by hand). Nothing over 512 tokens
was run. Nothing was timed. The raw output of this run is not in the repository.

## Reference files

Kept in `~/models/arc-ref/`, not in the repository. A reference is never
overwritten: a changed one gets a new name.

Two hashes. The **file's sha256** identifies these exact files, but a rerun does
not reproduce it: `safetensors` writes the metadata in an arbitrary order, so
two runs with identical tensors give files with different hashes (seen on
2026-12-15: all 106 tensors of two trunk runs were identical bit for bit, the
files were not). The **data sha256**, which `tools/arc_reference.py` prints
since `08f035b`, covers each tensor's name, type, shape and bytes, in name
order; it was the same in repeated runs on this machine. A rerun on another CPU
or another `torch` build may still differ in the last bits.

| File | File sha256 | Data sha256 | Size (bytes) | Made by |
|---|---|---|---|---|
| `trunk.safetensors` | `d50c4a1506ad27c24b4a71136aefbabe4b05d41f81a8271be427b3b6717114cf` | `8db66e8d5b3a928a32b259c7d7cf072aee9c7db8491e25966989eb116f9699f8` | 11,093,408 | `uv run tools/arc_reference.py ARC_DIR OUT` at `835fd6f` (2026-12-15); rotary: Rayline's table |
| `signals.safetensors` | `1b5fba59c61b0c449ccbda066d7d8b0c7ba5a7cd860007604ac367c3a550b159` | `93c66246ba780182111ad8e5550f25b37bb23af1c8a7d5cbb1d3d48c14c62377` | 153,096 | `uv run tools/arc_reference.py --signals ~/models/arc-goldens ARC_DIR OUT` at `08f035b` (2026-12-15); 208 tensors: for each of the 26 rows `row{i}.ids`, `row{i}.norm`, and `row{i}.ours.<head>` and `row{i}.golden.<head>` for the three heads |
| `long.safetensors` | `91db5c3fa82840154fa0b406b70c04fcd1c7de62ffbff6f89ddc1f457972f7e5` | `bfdca9422e3370d997218c8a26e297f09cda756f88ab17cb312a36aac92ea944` | 3,419,112 | `uv run tools/arc_reference.py --long ~/models/arc-goldens ARC_DIR OUT` at `7587427` (2026-12-19); 4 tensors: `ids` and the whole final `norm` for `turns` (the golden `synthetic-turns-3:6`, 321 tokens) and `repeated` (the 23 ids repeated to 512) |
| `question.safetensors` | `afb09bda2da1e8c0367f1f7232ad14b131ee6b9dec2d083fd71148ecb77e72c7` | `58630fa44236f2bf6ce19da06d6aa0ca4a134bb5494e29b932cc56b5fdd31f09` | 6,809,062 | `uv run tools/arc_reference.py --question GOLDENS_DIR TOKENIZER ARC_DIR OUT` at `603561b` (2026-12-19); see "The question head" |
| `trunk-14-22.safetensors` | `501fd4e224040b34d294acd316d21d3f4a431880a3a3ca9fa875ba4ea7d0b22e` | not computed (made before the data hash existed) | 11,093,328 | the same script at `f3d970a` (2026-12-07); rotary: `transformers`' own (pairs 14 to 22). Wrong for ARC; kept to show what the tests see |

Inputs (sha256): `model.safetensors`
`87938497338ec46f0d8ff68b8d3203d4d3846fd0bd4b4037bfce020a737d7bda` and
`config.json` `7c7b7e9ebf9ae653091d85d3df3b6fe0c3c20b633a3d789b0431d01c372c17cd`
for all five; the signals file also reads the four golden files listed under
"Golden files", and the long one `tokens.jsonl`. The question file reads
`manifest.json` and `tokens.jsonl` of those, the tokenizer, and the question
head's `upper.safetensors` and `pointer.safetensors`.
`signals.safetensors` holds the ReLU fit to the goldens that
the activation section reports (0.0254 largest, 0.0012 mean); the script stops
if it does not get it.

## Deviations from the published reference behavior

"Published" means Rayline's release files and the two repositories
`vllm-arc` and `rayline-cli`. Every deviation is listed here when it is made,
and each part's report repeats the new ones. State as of 2026-12-20.

| What | Published | rustile | State |
|---|---|---|---|
| Rotary range | pairs 16 to 24 (positions factor 4) | pairs 14 to 22 until `fd0814b` | Fixed, issue #30 |
| The Python reference | Rayline's vLLM fork, BF16 | `transformers` 5.26.0 in F32 on the CPU, its rotary table replaced by Rayline's | Intended |
| Precision | BF16 engine | F32 activations, BF16 weights | Intended; BF16 is not reproduced bit for bit |
| Input | a request, rendered and tokenized | token ids, and for a question each option's offset; no rendering, no tokenizer | Intended |
| Length | `decisions_context_tokens` 32,768 (question head manifest) | 512 tokens | Open: nothing over 512 has been run ([#34](https://github.com/JuL-sezaR/rustile/issues/34)). #26 raised the limit from 64, see "Long sequences" |
| Images | supported (vision tower) | not supported | Out of scope |
| Signal activation | not stated (the release has the heads' tensors, not the function between their layers) | ReLU, **inferred** from the closest of 11 candidates to the 26 published results (`tools/signal_activation.py`) | Open: not confirmed by Rayline; the fit to the goldens is not independent of the choice |
| Signal output | probabilities, thresholds, `present`, `unknown` | probabilities only (`arcmodel::signals`) | Intended for now |
| Question suffix pieces | the manifest names `suffix_pieces`, which is not in the release | **assumed**: one piece for the opening, one per option line, one for the tail | Open: not confirmed. On the 12 reference rows, tokenizing in one piece gives the same ids |
| `noul` option ids | not stated | **assumed**: `true` and `false` | Open: not confirmed |
| Line breaks in the manifest | a backslash and an `n` in `user_open`, `option_line` and the prefix's role blocks; real newlines in `tail` | **assumed**: all are newlines | Open: not confirmed. Reading the opening literally moved probabilities by up to 0.048 |
| Pointer arithmetic | logits in F32 (`manifest.json`; the Python reference does that) | dot products and scale on the host in F64 | Intended; with the hidden states' own differences, at most 4.5e-6 relative on the 12 rows |
| Trunk under the question head | the manifest gives `trunk_lower_digest` of the trunk the head belongs to | the release's `model.safetensors` | Unchecked: the digest could not be reproduced |
| Routing heads | in the release | loaded, not run | Out of scope so far |

## Open questions

None. A blocked implementer writes the question here, with the exact
error text and what was tried, and stops.
