# Design: loading ARC 1.0's weights as managed tensors (steps 12 to 15)

Written 2026-12-03 (design phase). This is a spec to implement from, one step
at a time. It is not a result: nothing here is measured. It is Milestone 2
step b (issue #4) and continues
[manager-followups.md](manager-followups.md); the rules at the top of
[kernels.md](kernels.md) apply here too: one step at a time, in order; a test
for every behavior change; the user runs every benchmark; the README gets
only what is implemented and checked; and a question goes under "Open
questions" below instead of a guess.

The user asked for this on 2026-12-03: "write a todo file around loading
ARC's weights as managed tensors". That is the decision to use ARC for step
b; the rule "do not pick a model for Milestone 2" in kernels.md is lifted for
step b only. Steps c (forward pass) and d (budget benchmark) are not part of
it. The first part of step c is [arc-forward.md](arc-forward.md).

Work is on the branch `arc-weights`.

## Progress

| Step | State |
|---|---|
| 12 | Done: the `weights` crate, `read_header`, the conversion, the header tests and the CI line. |
| 13 | Done: `load_file` with rollback and its six tests. |
| 14 | Done: `weights::arc` and the ignored real-file test, which passed on 2026-12-03 (commit `2a53353`). Two additions to the spec: tests of `arc::load` on small files (the layer prefix and rollback across files), and the walk also checks the vision tower and the routing heads, so all 581 registered tensors (and F64, I64, U8, which only the routing heads hold) are compared with the file. |
| 15 | Done: README section "Loading safetensors files", crate row, Limitations, and a comment on issue #4. |

Changed on 2026-12-19: `load_file_as` was added and `weights::arc::load` now
rounds the question head's upper layers to BF16. Section 14 below describes
that; the byte counts there are the new ones.

Since 2026-12-20 `arcmodel::question` runs what this step loads for the question
head: the upper layers by `layer(12)` to `layer(23)`, and the pointer's three
tensors, which it finds by name in `POINTER` and requires to be F32,
`q.weight` and `k.weight` `[256, 1024]` and `log_scale` `[]`. See
[arc-forward.md](arc-forward.md), "The question head".

## Decisions (made 2026-12-03 with a four-voice council; do not reopen)

1. **No benchmark in this round.** All three outside voices said the full,
   half and quarter budget walk belongs to step d, where real compute
   exists; walking an access plan with no compute measures only copy order.
   Step b ends with a correctness test, and the README gets counts, not
   times.
2. **Hot = the shared lower layers, the final norm and the signal heads**:
   181 tensors, 501,321,656 bytes (478.10 MiB). The embedding table
   (508,559,360 bytes) is Evictable: a request reads a few rows of it, and
   with it the Hot set (944 MiB) would not fit a quarter budget. Everything
   else (vision tower, routing heads, upper layers, pointer) is Evictable.
   This is what issue #4 asks for: the lower 12 layers ranked above the
   upper 12.
3. **Load every tensor of the three files**, not only the text path. 583
   entries, of which 581 go into the manager. The two empty tensors
   (`stage_one.ens_draws` and `stage_one.ens_owner`, I64, shape `[0]`) are
   kept as metadata outside the manager (`id: None`): cutile cannot allocate
   an empty device tensor, and nothing reads them in this milestone. Strongest
   dissent: load only the text path, which removes F64, I64, U8 and the
   empty tensors. Rejected because the loader is generic (the caller picks
   hints, not files), and the five element types and the empty tensors are
   exactly what issue #4 lists.
4. **The header is parsed by the `safetensors` crate's `Metadata`**, not by
   hand. `serde_json::from_slice::<safetensors::tensor::Metadata>(&header)`
   skips `__metadata__`, sorts tensors by offset, checks that offsets are
   contiguous from 0, and checks shape × element size with checked
   arithmetic. `SafeTensors::read_metadata` is not used: it requires the
   whole file in one buffer.
5. **One tensor at a time.** Seek to the tensor, `read_exact` its bytes,
   convert to `Vec<T>`, `register_host`, drop both buffers. Never read a
   whole file into memory; no mmap (it needs `unsafe`).
6. **Safe conversion**: `from_le_bytes` per element (`bf16::from_bits` for
   BF16). Costs a CPU pass and a second buffer; avoiding that (reading
   straight into the page-locked block) is not in this round.
7. **Lazy page-locking, no host limit** for ARC. The eager arena's
   fragmentation cost with 581 mixed sizes is unmeasured; keep it out.
8. **No sha256 in code.** The download step checks the files with
   `sha256sum -c`; the test checks counts and bytes.
9. **New crate `weights`**, so `tiermem` keeps depending only on `cutile`.
   ARC-specific code is a module of it (`weights::arc`), so step c can use it.

## Spec

### Download (step 0)

The release is pinned to the tag `20261111`, commit
`0062084a85e6c454ee331e290d108f4c8b87f91d` (`main` on Hugging Face has moved
past it). The files go outside the repo:

```sh
D=$HOME/models/arc-1.0-20261111
B=https://huggingface.co/rayline-ai/ARC-1.0/resolve/0062084a85e6c454ee331e290d108f4c8b87f91d
mkdir -p "$D/question_head/qh4in-full-e3"
for f in config.json model.safetensors \
         question_head/qh4in-full-e3/upper.safetensors \
         question_head/qh4in-full-e3/pointer.safetensors; do
  curl -fL --retry 3 -o "$D/$f" "$B/$f"
done
cd "$D" && sha256sum -c <<'EOF'
7c7b7e9ebf9ae653091d85d3df3b6fe0c3c20b633a3d789b0431d01c372c17cd  config.json
87938497338ec46f0d8ff68b8d3203d4d3846fd0bd4b4037bfce020a737d7bda  model.safetensors
28cb057bb55559e99704ddc58d499c3f2aed0f5af5eb7b39381c354d81f91b8a  question_head/qh4in-full-e3/upper.safetensors
54782f5e1b5d8fc2050a2fc301b025e4cfb96748e6a038835cddadd5c8403eda  question_head/qh4in-full-e3/pointer.safetensors
EOF
```

Sizes: 314,380 (config.json, needed from step 16 of
[arc-forward.md](arc-forward.md)), 1,292,623,632, 996,241,632 and 2,097,396
bytes. If a sum does not
match, delete that file, download it again once, and stop if it still does
not match.

### 12. The `weights` crate and the header reader

**Crate.** `weights/` with `Cargo.toml`:

```toml
[package]
name = "weights"
version = "0.1.0"
edition.workspace = true
license.workspace = true
description = "Loads safetensors files into a tiermem Manager, one tensor at a time, without putting them on the device."

[dependencies]
cutile.workspace = true
tiermem = { path = "../tiermem" }
safetensors = "0.8"
serde_json = "1"
```

Add `"weights"` to the workspace `members`. Files: `src/lib.rs`,
`src/error.rs`, later `src/arc.rs`, and `tests/common/mod.rs`,
`tests/header.rs`.

**Public API of step 12** (in `src/lib.rs`, with doc comments):

```rust
/// The element types the loader supports: the five in ARC's files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element { BF16, F32, F64, I64, U8 }

impl Element {
    /// Bytes per element.
    pub fn size(self) -> usize;
}

/// One tensor as the header describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderTensor {
    pub name: String,
    pub element: Element,
    pub shape: Vec<usize>,
    /// Offset of the first byte in the file (not in the data section).
    pub start: u64,
    /// Length in bytes; 0 for a tensor with no elements.
    pub bytes: usize,
}

/// Longest header accepted, the same limit the safetensors crate uses.
pub const MAX_HEADER_BYTES: u64 = 100_000_000;

/// Reads the header from the start of `reader` and checks it against
/// `file_len`, the file's length in bytes. Tensors come back in file order.
pub fn read_header(reader: &mut impl std::io::Read, file_len: u64)
    -> Result<Vec<HeaderTensor>, LoadError>;
```

`read_header` does, in order:
1. Read 8 bytes (little-endian `u64` `n`). Fewer than 8 bytes:
   `LoadError::Header("file is shorter than 8 bytes")`.
2. `n > MAX_HEADER_BYTES`: `LoadError::HeaderTooLarge { bytes: n }`, before
   allocating anything.
3. Read `n` bytes. Cut short: `LoadError::Header("header is cut short")`.
4. `serde_json::from_slice::<safetensors::tensor::Metadata>(&header)`.
   Error: `LoadError::Header(e.to_string())`.
5. `8 + n + metadata.data_len() as u64 != file_len`:
   `LoadError::FileSize { expected: 8 + n + data_len, actual: file_len }`.
6. For each name in `metadata.offset_keys()` (file order), take
   `metadata.info(&name)`, map its `Dtype` to `Element` (BF16, F32, F64, I64,
   U8; anything else is `LoadError::Unsupported { name, dtype:
   format!("{:?}", dtype) }`), and build a `HeaderTensor` with
   `start = 8 + n + data_offsets.0` and `bytes = data_offsets.1 -
   data_offsets.0`.

**`LoadError`** (in `src/error.rs`, re-exported from the crate root; manual
`Display` and `std::error::Error` impls like `tiermem`'s `TierError`, with
`source()` for `Io` and `Tier`, and `From<std::io::Error>`):

```rust
#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    Header(String),
    HeaderTooLarge { bytes: u64 },
    FileSize { expected: u64, actual: u64 },
    Unsupported { name: String, dtype: String },
    Tier { name: String, source: tiermem::TierError },
}
```

Messages: `"i/o error: {e}"`, `"bad header: {why}"`,
`"header of {bytes} bytes is longer than the {MAX_HEADER_BYTES} accepted"`,
`"file is {actual} bytes; its header describes {expected}"`,
`"tensor {name} has element type {dtype}, which is not supported"`,
`"registering tensor {name}: {source}"`.

**Conversion** (private, `pub(crate)`, used by step 13):

```rust
pub(crate) trait FromLeBytes: cutile::DType {
    const SIZE: usize;
    fn from_le(chunk: &[u8]) -> Self;
}
// impls for bf16 (bf16::from_bits(u16::from_le_bytes)), f32, f64, i64, u8

/// Panics if `bytes.len()` is not a multiple of `T::SIZE`.
pub(crate) fn convert<T: FromLeBytes>(bytes: &[u8]) -> Vec<T>;
```

(`DType` is re-exported as `cutile::DType` and in `cutile::prelude`.)

**Unit tests in `src/lib.rs`** (CPU): `convert` on known bytes for each of
the five types: bf16 1.0 is `[0x80, 0x3F]` and -2.0 is `[0x00, 0xC0]`; f32,
f64 and i64 from `to_le_bytes` of values including a negative and the
extremes; u8 `[0, 255]`. `Element::size` for all five.

**`tests/common/mod.rs`**: a helper that builds safetensors bytes by hand,
so the tests do not depend on the crate's writer:

```rust
/// One tensor: name, dtype as written in the header ("BF16", "F16", ...),
/// shape, and its bytes.
pub struct Spec<'a> { pub name: &'a str, pub dtype: &'a str, pub shape: &'a [usize], pub bytes: Vec<u8> }

/// The file's bytes. Data is laid out in the order given; the header lists
/// the tensors in reverse order (to test that the reader sorts by offset),
/// with `__metadata__` first if given. The header is padded with spaces to
/// a multiple of 8 bytes.
pub fn safetensors_bytes(tensors: &[Spec], metadata: Option<&str>) -> Vec<u8>;

/// Writes those bytes to a new file under the system temp directory, with a
/// name unique to the test (test name plus process id), and returns its path.
pub fn write_file(test: &str, bytes: &[u8]) -> std::path::PathBuf;
```

**`tests/header.rs`** (CPU only, through `std::io::Cursor`), one test each:
1. Three tensors (F32 `[2, 3]`, BF16 `[4]`, U8 `[5]`) with `__metadata__`:
   names, elements, shapes, absolute `start` and `bytes`, in data order.
2. A rank-0 F32 tensor (`[]`, 4 bytes) and an empty I64 tensor (`[0]`,
   0 bytes) are accepted.
3. An F16 tensor: `Unsupported { name, dtype: "F16" }`.
4. Fewer than 8 bytes: `Header`.
5. `n = MAX_HEADER_BYTES + 1` with nothing after it: `HeaderTooLarge`.
6. `n = 100` with 10 bytes after it: `Header`.
7. A header that is not JSON: `Header`.
8. A gap between two tensors' offsets: `Header`.
9. A shape that does not match its byte span: `Header`.
10. One byte too many at the end of the file: `FileSize { expected, actual }`
    with both values checked.
11. `Display` of `FileSize` and `Unsupported`, full text.

**CI**: in `.github/workflows/rust.yml`, job `lint`, step "Tests without a
GPU", run both commands:
`cargo test -p tilekernels --test float_out` and
`cargo test -p weights --lib --test header`.

### 13. `load_file`

```rust
/// A tensor of the file and where it went.
#[derive(Debug, Clone)]
pub struct LoadedTensor {
    pub name: String,
    pub element: Element,
    pub shape: Vec<usize>,
    /// `None` for a tensor with no elements, which the manager cannot hold.
    pub id: Option<tiermem::TensorId>,
}

/// Registers every tensor of the safetensors file at `path` with
/// [`tiermem::Manager::register_host`], in file order, with the hint that
/// `hint(name)` returns. Nothing is put on the device. The tensors come back
/// in file order.
///
/// Each tensor's bytes are read on their own and dropped once it is
/// registered, so the extra host memory used is about twice the largest
/// tensor. An unsupported element type is found before anything is
/// registered. On any later error, the tensors this call registered are
/// unregistered again; tensors registered before the call are untouched.
pub fn load_file(
    mgr: &mut tiermem::Manager,
    path: &std::path::Path,
    hint: &dyn Fn(&str) -> tiermem::Hint,
) -> Result<Vec<LoadedTensor>, LoadError>;
```

Implementation: open the file, take its length from `metadata()`, call
`read_header` on it (which checks every element type first), then for each
tensor: `bytes == 0` gives `id: None`; otherwise `seek(SeekFrom::Start(start))`,
`read_exact` into `vec![0u8; bytes]`, `convert` to the matching type, and
`register_host(&data, &shape, hint(&name))`, mapping its error to
`LoadError::Tier { name, source }`. Rollback uses a `pub(crate) fn
unregister_any(mgr, element, id)` that calls `unregister::<T>` for the right
`T` and ignores the result.

**`tests/load.rs`** (GPU), one test each:
1. **Every element type round-trips through eviction.** A file with BF16
   `[3, 5]`, F32 `[7]`, F64 `[2, 2]`, I64 `[4]`, U8 `[9]`, a rank-0 F32 and an
   empty I64 `[0]`, with distinct values (negatives too). Budget: the largest
   tensor's bytes, `Policy::EvictLru`, all `Hint::Evictable`. Check: 7
   `LoadedTensor`s in file order; only the empty one has `id: None`;
   `mgr.shape(id)` matches each shape; 6 snapshot entries;
   `resident_bytes == 0` after loading; then `ensure_resident` each tensor in
   turn and compare its values exactly with what was written;
   `evictions > 0`; `peak_resident_bytes <=` budget.
2. **Ids follow file order** even though the header lists the tensors in
   reverse (the helper does that): the ids increase in file order.
3. **The hint callback sets each hint**: names starting with `keep.` get
   `Hint::Hot`, others `Hint::Evictable`; check each `EntrySnapshot.hint`.
4. **An unsupported element type registers nothing**: an F16 tensor after an
   F32 one gives `Unsupported`, and the snapshot is empty.
5. **A failure part way through unregisters what this call registered**:
   register one tensor from the device before the call (it is resident and
   holds no host bytes: check `host_bytes == 0` first). Then load three F32
   tensors with `host_limit_bytes` equal to the first two tensors' bytes.
   The third fails with `LoadError::Tier { name: <third>, source:
   TierError::HostBudgetExceeded { .. } }`. Afterwards there is exactly 1
   snapshot entry (the pre-existing tensor) and `host_bytes == 0`.
6. **A missing file** is `LoadError::Io`.

### 14. ARC

**`src/arc.rs`** (`pub mod arc;`):

```rust
pub const MODEL: &str = "model.safetensors";
pub const UPPER: &str = "question_head/qh4in-full-e3/upper.safetensors";
pub const POINTER: &str = "question_head/qh4in-full-e3/pointer.safetensors";

/// Hot for the shared lower layers, the final norm and the signal heads of
/// `MODEL`; Evictable for everything else (see the design doc, decision 2).
pub fn hint(file: &str, name: &str) -> tiermem::Hint;
// Hot iff file == MODEL and (name starts with "model.language_model.layers."
// or name == "model.language_model.norm.weight" or name starts with "signals.").

pub struct ArcWeights {
    pub model: Vec<LoadedTensor>,
    pub upper: Vec<LoadedTensor>,
    pub pointer: Vec<LoadedTensor>,
}

/// Loads MODEL, UPPER and POINTER from `dir`, in that order, with `hint`.
/// The F32 tensors of UPPER are rounded to BF16, except the names ending in
/// "linear_attn.A_log" and "linear_attn.norm.weight" (18 tensors, 5,184
/// bytes), through `load_file_as`, which allows no other change of type.
/// If a later file fails, the tensors of the earlier files are unregistered
/// too, so the manager is as it was.
pub fn load(mgr: &mut tiermem::Manager, dir: &std::path::Path) -> Result<ArcWeights, LoadError>;

impl ArcWeights {
    /// The ids of decoder layer `i` (0 to 23), in file order: layers 0 to 11
    /// from MODEL (prefix "model.language_model.layers.{i}."), 12 to 23 from
    /// UPPER (prefix "layers.{i}."). Panics if `i > 23`.
    pub fn layer(&self, i: usize) -> Vec<tiermem::TensorId>;
    /// The embedding table, "model.language_model.embed_tokens.weight".
    pub fn embedding(&self) -> tiermem::TensorId;
    /// A tensor by file (one of the three constants) and name.
    pub fn find(&self, file: &str, name: &str) -> Option<&LoadedTensor>;
}
```

The trailing dot in the prefixes matters: "layers.1." must not match
"layers.12.".

**Unit tests in `src/arc.rs`** (CPU): `hint` on real names (checked in the
header on 2026-12-03). Hot:
`model.language_model.layers.0.linear_attn.in_proj_qkv.weight`,
`model.language_model.layers.11.mlp.down_proj.weight`,
`model.language_model.norm.weight`, `signals.pii.payload.mean`. Evictable:
`model.language_model.embed_tokens.weight`,
`model.visual.blocks.0.attn.qkv.bias`, `stage_one.ens_draws`,
`stage_two.acceptability.weight`, `layers.12.mlp.down_proj.weight` in
UPPER, `log_scale` in POINTER. Also: the name
`layers.12.mlp.down_proj.weight` with file MODEL is still Evictable (the Hot
prefix is the model's own).

**`tests/arc.rs`**, one `#[test] #[ignore]` test, reading the directory from
the environment variable `ARC_DIR` (panic with a clear message if unset).
Run it with:

```sh
ARC_DIR=$HOME/models/arc-1.0-20261111 \
  cargo test --release -p weights --test arc -- --ignored --nocapture
```

(`--release`: converting 1.1 billion elements in a debug build is slow.)

Setup: `Config::new(768 << 20, Policy::EvictLru)` (805,306,368 bytes; lazy
page-locking, no host limit). `arc::load`. Then assert these exact numbers.
They were taken from the headers on 2026-12-03, except those that follow from
the rounding (1_792_787_844 bytes loaded, UPPER's 498_114_912 and its 141 BF16
and 18 F32 tensors), which are from 2026-12-19:

- `model.len() == 421`, `upper.len() == 159`, `pointer.len() == 3`.
- 581 entries have an id; the two without are `stage_one.ens_draws` and
  `stage_one.ens_owner`, both `Element::I64`, shape `[0]`.
- `pointer`'s `log_scale` has shape `[]`.
- `layer(i).len()` is 11 for i in {3, 7, 11, 15, 19, 23} and 14 for the
  other 18.
- After loading: `resident_bytes == 0`,
  `spilled_bytes == host_bytes == 1_792_787_844` (2_290_897_572 in the files;
  UPPER goes from 996_224_640 to 498_114_912).
- UPPER holds 141 BF16 and 18 F32 tensors; POINTER stays F32.
- Snapshot: 181 entries are `Hint::Hot`, and their `bytes` sum to
  501,321,656.

Walk, in this order, `ensure_resident` on each group and, right after, check
every tensor of the group byte for byte against the file (a rounded one
against the file's values rounded by integer arithmetic in the test):
`[embedding]`, `layer(0)` to `layer(11)`, `[model.language_model.norm.weight]`,
all `signals.*` ids (21), `layer(12)` to `layer(23)`, the 3 pointer ids. To
check a tensor, read it back from the device (`tensor::<T>(id)`, then
`dup().to_host_vec().sync()` as in `tiermem/tests/kernels.rs`), turn the
values back into little-endian bytes, and compare with the bytes at
`start..start + bytes` of the file (offsets from `read_header`, read again
by the test).

At the end assert: all 181 Hot entries are resident; the embedding is not;
`evictions > 0`; `bytes_to_host == 0` (every eviction reused the host copy);
`peak_resident_bytes <= 805_306_368`. Print one line each for
`pinned_bytes`, `pin_time`, `evictions`, `clean_evictions`, `reloads`,
`bytes_to_device` and `peak_resident_bytes`. Why the Hot set survives: it is
478 MiB, so 290 MiB is left, room for 7 upper layers at a time (at most
41.11 MiB each in BF16); Evictable tensors are always evicted before Hot ones.

This test reads 2.2 GB, page-locks about 1.67 GiB and needs about 1 GB of
extra host memory at its peak (the embedding's bytes and its converted copy).

### 15. README and issue

- **README**: a section "Loading safetensors files", after "Cost-aware
  eviction for accesses": what `weights::load_file` does (one tensor at a
  time, `register_host`, hints by name, empty tensors kept outside the
  manager, rollback on error), what `weights::arc` adds, the run command,
  and a table of the counts the ignored test checked (entries and
  registered per file, bytes held, Hot entries and bytes, budget, peak,
  evictions, bytes to host 0), with the date, the commit, and "what this
  shows". No times. Add the `weights` row to the crate table.
- **Limitations**: each tensor is copied twice on the host before it is
  page-locked (read buffer, converted `Vec<T>`); loading is not timed; the
  embedding table (485 MiB) moves as a whole although a request reads a few
  rows; tensors with no elements are not managed; the loader handles five
  element types.
- **Issue #4**: comment that step b is done on the branch, with the counts,
  and that steps c and d remain. Do not edit the issue body.

### Not in this round (do not implement)

- Timing the load, and the full, half and quarter budget walk (step d).
- Reading tensor bytes straight into the page-locked block (no second
  copy). It needs a new `tiermem` API and a measurement.
- Row-level residency for the embedding table.
- The forward pass and any new kernel (step c).
- The eager arena for ARC, and a host limit for ARC.

## Open questions

None yet.
