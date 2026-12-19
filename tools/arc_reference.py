# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.26.0",
#   "safetensors==0.8.0",
#   "numpy==2.5.5",
#   "tokenizers==0.23.3",
# ]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""The reference for ARC's shared trunk and question head: `transformers`'
Qwen3.5 text model in F32 on the CPU, on ARC 1.0's weights (the BF16 ones
upcast). It saves what `arcmodel`'s ignored tests compare against.

    uv run tools/arc_reference.py ARC_DIR OUT.safetensors
    uv run tools/arc_reference.py --signals GOLDENS_DIR ARC_DIR OUT.safetensors
    uv run tools/arc_reference.py --long GOLDENS_DIR ARC_DIR OUT.safetensors
    uv run tools/arc_reference.py --question GOLDENS_DIR TOKENIZER ARC_DIR OUT.safetensors

ARC_DIR holds config.json and model.safetensors of release 20261111 (see
docs/design/arc-weights.md, "Download"). Nothing here is a benchmark.

The first form saves the trunk's layers on 23 fixed ids. The second, `--signals`,
runs the trunk on the token ids of the 26 golden requests that carry
probabilities (GOLDENS_DIR, see docs/design/arc-forward.md, "Golden files")
and saves, per row `i`: `row{i}.ids` (I64), `row{i}.norm` (the final norm at
the last token, F32 [1024]) and, per head, `row{i}.ours.<head>` and
`row{i}.golden.<head>` (F64, in class order): the head's probabilities from
this reference and Rayline's published ones. The heads are not in
`transformers`, so this mode does compute them here, in F64, with ReLU between
their layers: that activation is inferred from the goldens, not published
(tools/signal_activation.py).

The third form, `--long`, is for sequences longer than the first two reach. It
runs the trunk on two of them and saves `NAME.ids` (I64) and `NAME.norm` (the
whole final norm, F32 [tokens, 1024]): `turns`, the longest golden request
(321 tokens), and `repeated`, the 23 ids repeated to 512 tokens.

The fourth form, `--question`, runs all 24 layers (the upper twelve from the
question head's files) on four golden conversations followed by three
questions each, twice: with the upper weights in F32 as the file holds them,
and rounded to BF16. It prints how far the probabilities move and saves the
rounded run if they move by at most 0.01 and no top option changes (the F32
run otherwise). There are no public goldens for this head: the file shows what
the formula in the head's manifest.json gives, not what Rayline's engine
gives. Three assumptions, none published: the question's suffix is tokenized
as one piece for its opening, one per option line and one for its tail (the
manifest names a `suffix_pieces` function); a yes-or-no question's option ids
are `true` and `false`; and the backslash-`n` the manifest writes in the
opening means a newline. TOKENIZER is the release's tokenizer.json
(docs/design/arc-forward.md, "The question head").

Every saved tensor is captured from the reference's own modules and
functions; nothing is recomputed here, with one exception: the rotary
frequencies. `transformers` computes YaRN's correction range from 262144
positions, which gives pairs 14 to 22. ARC was trained and served with a
positions factor of 4, which gives pairs 16 to 24 (rayline-ai/vllm-arc a7128a1,
docs/vllm-internals.md section 1). So the module's `inv_freq` is replaced by
Rayline's own table, `FORK_YARN_INV_FREQ` in vllm_arc/engine/startup.py,
copied below as F32 bits. It is copied, not recomputed, so that this script and
arcmodel/src/rope.rs (which has a formula and the same table in a test) stay
independent of each other. Before the replacement the built-in frequencies are
checked to be the 14-to-22 ones: a `transformers` release that changes them is
noticed instead of silently overwritten.
"""

import hashlib
import importlib.metadata
import json
import math
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import (  # noqa: E402
    Qwen3_5TextConfig,
)

import arc_goldens  # noqa: E402

# The same list is in arcmodel/tests/common/mod.rs, which checks it against
# the one saved here. 23 is not a power of two, so tiles have padding.
IDS = [
    760, 6511, 314, 9338, 369, 11, 248044, 1024, 77, 130000, 42, 9,
    200001, 5, 3333, 18, 99999, 2, 248319, 0, 4096, 65535, 12345,
]  # fmt: skip

# Rayline's inverse frequencies for ARC's rotary table (rayline-ai/vllm-arc
# a7128a1, vllm_arc/engine/startup.py, FORK_YARN_INV_FREQ), as F32 bits. The
# same 32 values are in arcmodel/src/rope.rs, in its unit tests.
PUBLISHED_INV_FREQ_BITS = [
    0x3F800000, 0x3F1AB32B, 0x3EBAF81B, 0x3E61F835, 0x3E088D77, 0x3DA50956,
    0x3D47763F, 0x3CF11177, 0x3C91AD39, 0x3C301052, 0x3BD4CA15, 0x3B80967D,
    0x3B1B690D, 0x3ABBD3ED, 0x3A6301E2, 0x3A092E02, 0x39A5CB60, 0x393597AF,
    0x38C4C478, 0x38525F36, 0x37DD1726, 0x37632086, 0x36E20FEB, 0x3656ABAE,
    0x35BCB0C1, 0x35640CC6, 0x3509CF4A, 0x34A68E4C, 0x34494C57, 0x33F3499D,
    0x3393048E, 0x3331AF44,
]  # fmt: skip
# `transformers` (14 to 22) and Rayline (16 to 24) agree on every pair but
# these: 15 to 23.
PAIRS_THAT_DIFFER = set(range(15, 24))

# What sits between the signal heads' two linear layers. Rayline does not
# publish it: it is inferred from their goldens (tools/signal_activation.py).
SIGNAL_ACTIVATION = torch.relu
SIGNAL_TENSORS = ("mean", "scale", "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "platt")
# What tools/signal_activation.py finds for ReLU on the 26 rows (largest and
# mean absolute difference from the goldens). `--signals` stops if it does not.
EXPECTED_FIT = (0.0254, 0.0012)
SHORT = 64  # `--signals` also reports the fit on the rows this short
# The golden request `--long` runs (a case_id without its `@` suffix), its
# token count, and the length the 23 ids are repeated to.
LONG_CASE = ("synthetic-turns-3:6", 321)
LONG_REPEATED = 512

PREFIX = "model.language_model."
LOWER = 12  # layers in model.safetensors (the trunk)
DEPTH = 24  # with the question head's upper layers

# The question head's files, under ARC_DIR (weights/src/arc.rs has the same).
QUESTION_DIR = os.path.join("question_head", "qh4in-full-e3")
MANIFEST_SHA256 = "8cce3fd341f2ff591d48cadd699385a8f37ad3c464a467167587d6648091dd0a"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
# Golden conversations (case_id without its `@` suffix) and their token counts.
CONVERSATIONS = (
    ("synthetic-turns-0:0", 23),
    ("synthetic-turns-0:1", 70),
    ("synthetic-turns-0:3", 164),
    ("synthetic-turns-3:6", 321),
)
# (type, question, ((option id, option text), ...)). A type's position here is
# the `kind` that is saved: 0 noul, 1 choice, 2 score.
QUESTIONS = (
    ("noul", "Is this about mathematics?", (("true", ""), ("false", ""))),
    (
        "choice",
        "What is the user asking for?",
        (("a", "a calculation"), ("b", "a translation"), ("c", "legal advice")),
    ),
    (
        "score",
        "How complex is the request?",
        (("1", "trivial"), ("2", "moderate"), ("3", "hard")),
    ),
)
# The upper layers' tensors that stay F32 when the others are rounded to BF16:
# the two kinds that model.safetensors itself holds in F32. `weights::arc::load`
# does no rounding yet; when it does (step B2), it must keep the same ones.
KEPT_F32 = ("linear_attn.A_log", "linear_attn.norm.weight")
# The gate for running the upper layers in BF16: the largest change of a
# probability, with no change of a top option.
GATE = 0.01
# F32 bit patterns whose BF16 roundings are saved for the Rust loader to match.
ROUNDING_BITS = [
    0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x3F8CCCCD, 0xC0490FDB,  # exact and plain
    0x3F807FFF, 0x3F808000, 0x3F808001, 0x3F817FFF, 0x3F818000, 0x3F818001,  # ties: to even, both ways
    0xBF808000, 0xBF818000, 0x3FFF8000, 0x3FFFFFFF,  # negative ties, carry into the exponent
    0x00000001, 0x00007FFF, 0x00008000, 0x00008001, 0x00018000, 0x00400000,  # subnormals
    0x007FFFFF, 0x00800000, 0x80000001, 0x80008001, 0x80018000,  # up to the smallest normal, negative
    0x7F7F0000, 0x7F7F7FFF, 0x7F7F8000, 0x7F7FFFFF,  # largest finite of BF16 and of F32
    0xFF7F0000, 0xFF7F8000, 0xFF7FFFFF,
    0x7F800000, 0xFF800000,  # infinities
    0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001, 0x7FFFFFFF,  # NaN, payload only in low bits too
]  # fmt: skip
# The first layer of each kind: their insides are saved too.
LINEAR_LAYER = 0
FULL_LAYER = 3


class Kept:
    """Tensors to save, each as F32 [tokens, columns]."""

    def __init__(self):
        self.tensors = {}

    def keep(self, name, tensor):
        if name in self.tensors:
            raise RuntimeError(f"{name} was captured twice")
        flat = tensor.detach().to(torch.float32).reshape(len(IDS), -1)
        self.tensors[name] = flat.contiguous().clone()

    def output_of(self, module, name):
        def hook(_module, _args, output):
            self.keep(name, output[0] if isinstance(output, tuple) else output)

        module.register_forward_hook(hook)

    def input_of(self, module, name):
        def hook(_module, args, kwargs):
            self.keep(name, args[0] if args else kwargs["hidden_states"])

        module.register_forward_pre_hook(hook, with_kwargs=True)


def build_model(arc_dir, depth):
    """`transformers`' text model with `depth` layers, a multiple of the 12 in
    config.json: their pattern (three linear attention layers, then a full
    one) repeats. Its weights are random until a state dict is loaded."""
    with open(os.path.join(arc_dir, "config.json")) as f:
        text = json.load(f)["text_config"]
    if text["num_hidden_layers"] != LOWER or len(text["layer_types"]) != LOWER:
        raise RuntimeError(f"expected {LOWER} layers in config.json, not {text['num_hidden_layers']}")
    text.update(num_hidden_layers=depth, layer_types=text["layer_types"] * (depth // LOWER))
    config = Qwen3_5TextConfig(**text)
    config._attn_implementation = "eager"
    model = qwen.Qwen3_5TextModel(config).eval()
    if len(model.layers) != depth:
        raise RuntimeError(f"the model has {len(model.layers)} layers, not {depth}")
    return model


def read_lower(arc_dir):
    """The embedding table, layers 0 to 11 and the final norm, in F32."""
    state = {}
    path = os.path.join(arc_dir, "model.safetensors")
    with safe_open(path, framework="pt") as f:
        for name in f.keys():
            if name.startswith(PREFIX):
                state[name.removeprefix(PREFIX)] = f.get_tensor(name).to(torch.float32)
    return state


def load_model(arc_dir):
    model = build_model(arc_dir, LOWER)
    # strict: every weight of the model comes from the file, none is left random.
    model.load_state_dict(read_lower(arc_dir), strict=True, assign=True)
    return model


def use_arcs_rotary_frequencies(model):
    """Replaces `transformers`' YaRN frequencies by Rayline's table."""
    published = torch.from_numpy(
        np.array(PUBLISHED_INV_FREQ_BITS, dtype=np.uint32).view(np.float32)
    )
    rotary = model.rotary_emb
    if rotary.inv_freq.shape != published.shape:
        raise RuntimeError(
            f"the rotary table has {tuple(rotary.inv_freq.shape)} frequencies, "
            f"Rayline's has {tuple(published.shape)}"
        )
    # The built-in ones must be the 14-to-22 version: they differ from the
    # published table in pairs 15 to 23 and nowhere else (one F32 step is
    # 1.2e-7 relative; the range changes the pairs by up to 43%).
    relative = ((rotary.inv_freq - published).abs() / published).tolist()
    differ = {j for j, r in enumerate(relative) if r > 1e-5}
    if differ != PAIRS_THAT_DIFFER:
        raise RuntimeError(
            "transformers' own YaRN frequencies are no longer the 14-to-22 ones "
            f"(they differ from Rayline's in pairs {sorted(differ)}, expected "
            f"{sorted(PAIRS_THAT_DIFFER)}); look at this before going on"
        )
    # Both buffers: `inv_freq` is what `forward` reads, `original_inv_freq` is
    # what a dynamic rope would restore. `attention_scaling` (1.1386) is kept:
    # the goldens support it.
    rotary.inv_freq.copy_(published)
    rotary.original_inv_freq.copy_(published)


def data_sha256(tensors):
    """A hash of what a file holds: every tensor's name, type, shape and bytes,
    in name order. The file's own hash is not stable: `safetensors` writes the
    metadata in an arbitrary order, so two runs with identical tensors give
    two files with different sha256."""
    digest = hashlib.sha256()
    for name in sorted(tensors):
        t = tensors[name]
        for part in (name, str(t.dtype), str(tuple(t.shape))):
            digest.update(part.encode() + b"\0")
        # numpy has no BF16: the same bytes, read as I16.
        raw = t.view(torch.int16) if t.dtype == torch.bfloat16 else t
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def golden_ids(goldens_dir, name, length):
    """The token ids of one golden request, by its `case_id` before the `@`."""
    with open(os.path.join(goldens_dir, "tokens.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    found = [row["tokens"] for row in rows if row["case_id"].split("@")[0] == name]
    if [len(ids) for ids in found] != [length]:
        raise RuntimeError(f"{name}: expected one row of {length} tokens, found {[len(x) for x in found]}")
    return found[0]


def long_main(arc_dir, goldens_dir, out_path):
    # A reference is never overwritten (docs/design/arc-forward.md).
    if os.path.exists(out_path):
        sys.exit(f"{out_path} exists: give a new name")
    sequences = {
        "turns": golden_ids(goldens_dir, *LONG_CASE),
        "repeated": (IDS * (LONG_REPEATED // len(IDS) + 1))[:LONG_REPEATED],
    }
    model = load_model(arc_dir)
    use_arcs_rotary_frequencies(model)
    tensors = {}
    for name, ids in sequences.items():
        with torch.no_grad():
            normed = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
        tensors[f"{name}.ids"] = torch.tensor(ids, dtype=torch.int64)
        tensors[f"{name}.norm"] = normed.to(torch.float32).contiguous().clone()
        print(f"{name}: {len(ids)} tokens, final norm max |x| {normed.abs().max().item():.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    metadata = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "rotary": "rayline-ai/vllm-arc a7128a1 FORK_YARN_INV_FREQ (pairs 16 to 24)",
        "case_id": LONG_CASE[0],
    }
    save_file(tensors, out_path, metadata=metadata)
    print(f"{len(tensors)} tensors to {out_path}")
    print(f"data sha256 {data_sha256(tensors)}")


def load_signal_heads(arc_dir):
    """`{head: {name: F64 tensor}}` from `signals.<head>.<name>` in model.safetensors."""
    heads = {}
    with safe_open(os.path.join(arc_dir, "model.safetensors"), framework="pt") as f:
        for head in arc_goldens.HEADS:
            heads[head] = {n: f.get_tensor(f"signals.{head}.{n}").double() for n in SIGNAL_TENSORS}
    return heads


def signal_probabilities(h, tensors, activation):
    """One head's probabilities, in F64, from the final norm's output `h` at the
    last token (F64, [1024]):

        z = net.2(activation(net.0((h - mean) / scale)))
        p = sigmoid(platt[:, 0] * z + platt[:, 1])
    """
    x = (h - tensors["mean"]) / tensors["scale"]
    z = tensors["net.2.weight"] @ activation(tensors["net.0.weight"] @ x + tensors["net.0.bias"]) + tensors["net.2.bias"]
    platt = tensors["platt"]
    return torch.sigmoid(platt[:, 0] * z + platt[:, 1])


def hook_layers(model, kept):
    kept.output_of(model.embed_tokens, "embed")
    for i, layer in enumerate(model.layers):
        mixer = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
        kept.input_of(layer, f"layers.{i}.input")
        kept.output_of(layer.input_layernorm, f"layers.{i}.normed")
        kept.output_of(mixer, f"layers.{i}.mixer")
        # What goes into the post-attention norm is input + mixer.
        kept.input_of(layer.post_attention_layernorm, f"layers.{i}.mid")
        kept.output_of(layer.post_attention_layernorm, f"layers.{i}.mid_normed")
        kept.output_of(layer.mlp, f"layers.{i}.mlp")
        kept.output_of(layer, f"layers.{i}.output")
    kept.output_of(model.norm, "norm")


def hook_linear_insides(model, kept):
    mixer = model.layers[LINEAR_LAYER].linear_attn
    kept.output_of(mixer.in_proj_qkv, "dbg.linear.qkv_proj")

    def norm_in(_module, args):
        kept.keep("dbg.linear.recurrence", args[0])
        kept.keep("dbg.linear.z", args[1])

    mixer.norm.register_forward_pre_hook(norm_in)
    kept.output_of(mixer.norm, "dbg.linear.gated_norm")

    original = qwen.torch_chunk_gated_delta_rule

    def recording(query, key, value, g, beta, **kwargs):
        # Layer 0 is the first to call it.
        if "dbg.linear.query" not in kept.tensors:
            kept.keep("dbg.linear.query", query)
            kept.keep("dbg.linear.key", key)
            kept.keep("dbg.linear.value", value)
            kept.keep("dbg.linear.g", g)
            kept.keep("dbg.linear.beta", beta)
        return original(query, key, value, g=g, beta=beta, **kwargs)

    qwen.torch_chunk_gated_delta_rule = recording


def hook_full_insides(model, kept):
    mixer = model.layers[FULL_LAYER].self_attn
    kept.output_of(mixer.q_proj, "dbg.full.q_proj")
    kept.output_of(mixer.q_norm, "dbg.full.q_normed")
    kept.output_of(mixer.k_norm, "dbg.full.k_normed")
    kept.output_of(mixer.v_proj, "dbg.full.v")
    kept.input_of(mixer.o_proj, "dbg.full.gated")

    rotate = qwen.apply_rotary_pos_emb
    attend = qwen.eager_attention_forward

    def rotate_recording(q, k, cos, sin, **kwargs):
        q_rope, k_rope = rotate(q, k, cos, sin, **kwargs)
        if "dbg.cos" not in kept.tensors:
            kept.keep("dbg.cos", cos)
            kept.keep("dbg.sin", sin)
            # [1, heads, tokens, dim] to [tokens, heads * dim].
            kept.keep("dbg.full.q_rope", q_rope.transpose(1, 2))
            kept.keep("dbg.full.k_rope", k_rope.transpose(1, 2))
        return q_rope, k_rope

    def attend_recording(module, *args, **kwargs):
        output, weights = attend(module, *args, **kwargs)
        if "dbg.full.attn" not in kept.tensors:
            kept.keep("dbg.full.attn", output)
        return output, weights

    qwen.apply_rotary_pos_emb = rotate_recording
    qwen.eager_attention_forward = attend_recording


def main(arc_dir, out_path):
    model = load_model(arc_dir)
    use_arcs_rotary_frequencies(model)
    kept = Kept()
    hook_layers(model, kept)
    hook_linear_insides(model, kept)
    hook_full_insides(model, kept)

    with torch.no_grad():
        result = model(input_ids=torch.tensor([IDS]), use_cache=False)
    if not torch.equal(result.last_hidden_state[0], kept.tensors["norm"]):
        raise RuntimeError("the saved final norm is not the model's output")
    for name in ("dbg.linear.query", "dbg.cos", "dbg.full.attn"):
        if name not in kept.tensors:
            raise RuntimeError(f"{name} was not captured: the patch did not take")

    tensors = dict(kept.tensors)
    tensors["ids"] = torch.tensor(IDS, dtype=torch.int64)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    versions = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "rotary": "rayline-ai/vllm-arc a7128a1 FORK_YARN_INV_FREQ (pairs 16 to 24)",
    }
    save_file(tensors, out_path, metadata=versions)
    print(f"{len(tensors)} tensors to {out_path} ({versions})")
    print(f"data sha256 {data_sha256(tensors)}")
    print(f"final norm: max |x| {kept.tensors['norm'].abs().max().item():.4f}")


def signals_main(arc_dir, goldens_dir, out_path):
    rows = arc_goldens.load_rows(goldens_dir)
    model = load_model(arc_dir)
    use_arcs_rotary_frequencies(model)
    heads = load_signal_heads(arc_dir)
    tensors = {}
    errors, short_errors = [], []
    for i, row in enumerate(rows):
        with torch.no_grad():
            normed = model(input_ids=torch.tensor([row["ids"]]), use_cache=False).last_hidden_state[0]
        h = normed[-1]
        tensors[f"row{i}.ids"] = torch.tensor(row["ids"], dtype=torch.int64)
        tensors[f"row{i}.norm"] = h.to(torch.float32).contiguous().clone()
        for head in arc_goldens.HEADS:
            ours = signal_probabilities(h.double(), heads[head], SIGNAL_ACTIVATION)
            golden = torch.tensor(row["golden"][head], dtype=torch.float64)
            tensors[f"row{i}.ours.{head}"] = ours.contiguous().clone()
            tensors[f"row{i}.golden.{head}"] = golden
            errors.append((ours - golden).abs())
            if len(row["ids"]) <= SHORT:
                short_errors.append(errors[-1])

    def fit(errs):
        e = torch.cat(errs)
        return e.max().item(), e.mean().item()

    largest, mean = fit(errors)
    short_largest, short_mean = fit(short_errors)
    n_short = sum(len(r["ids"]) <= SHORT for r in rows)
    print(f"ReLU against the goldens, all {len(rows)} rows: largest {largest:.4f}, mean {mean:.4f}")
    print(f"ReLU against the goldens, the {n_short} rows of at most {SHORT} tokens: largest {short_largest:.4f}, mean {short_mean:.4f}")
    # The activation is inferred from exactly this fit (docs/design/arc-forward.md).
    # A different one means the trunk, the rotary table or the goldens changed.
    if abs(largest - EXPECTED_FIT[0]) > 5e-4 or abs(mean - EXPECTED_FIT[1]) > 5e-5:
        raise RuntimeError(
            f"the fit to the goldens is {largest:.4f} / {mean:.4f}, not {EXPECTED_FIT[0]} / {EXPECTED_FIT[1]}: "
            "look at this before using the file"
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    metadata = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "rotary": "rayline-ai/vllm-arc a7128a1 FORK_YARN_INV_FREQ (pairs 16 to 24)",
        "activation": "relu (inferred from the goldens, not published)",
        "rows": str(len(rows)),
        "case_ids": json.dumps([r["case_id"] for r in rows]),
    }
    save_file(tensors, out_path, metadata=metadata)
    print(f"{len(tensors)} tensors to {out_path}")
    print(f"data sha256 {data_sha256(tensors)}")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def check_sha256(path, expected):
    found = file_sha256(path)
    if found != expected:
        raise RuntimeError(f"{path} has sha256 {found}, not {expected}")


def read_as_in_manifest(path, expected):
    """Every tensor of a question head file, after checking its name, shape,
    type and bytes against the manifest's entries."""
    tensors = {}
    with safe_open(path, framework="pt") as f:
        if set(f.keys()) != set(expected):
            raise RuntimeError(f"{path} and the manifest name different tensors")
        for name in f.keys():
            t = f.get_tensor(name)
            want = expected[name]
            found = (list(t.shape), str(t.dtype), hashlib.sha256(t.numpy().tobytes()).hexdigest())
            if found != (want["shape"], want["dtype"], want["sha256"]):
                raise RuntimeError(f"{path}: {name} is not the manifest's")
            tensors[name] = t
    return tensors


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def load_conversations(goldens_dir, tokenizer):
    """`[(name, ids)]` for CONVERSATIONS, from the golden token fixture."""
    by_name = {}
    with open(os.path.join(goldens_dir, "tokens.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            by_name.setdefault(row["case_id"].split("@")[0], []).append(row["tokens"])
    conversations = []
    for name, length in CONVERSATIONS:
        found = by_name.get(name, [])
        if len(found) != 1 or len(found[0]) != length:
            raise RuntimeError(f"{name}: expected one row of {length} tokens, found {[len(x) for x in found]}")
        ids = found[0]
        # The tokenizer is the fixture's: it gives these ids back, and a role block ends as ours do.
        if encode(tokenizer, tokenizer.decode(ids, skip_special_tokens=False)) != ids:
            raise RuntimeError(f"{name}: the tokenizer does not give the fixture's ids back")
        end = encode(tokenizer, "<|im_end|>\n")
        if ids[-len(end):] != end:
            raise RuntimeError(f"{name}: the conversation does not end a role block")
        conversations.append((name, ids))
    return conversations


def suffix_pieces(rendering, kind, question, options):
    """The text after a conversation, in the pieces that are tokenized one by
    one: the opening, one line per option, the tail."""
    suffix = rendering["suffix"]
    # The manifest writes line breaks as a backslash and an `n` in `user_open`,
    # `option_line` and the role blocks of `prefix`; only `tail` has real ones.
    # The golden fixture's role blocks, which `prefix` describes the same way,
    # have real newlines, so all are read as newlines.
    opening = suffix["user_open"].replace("\\n", "\n")
    pieces = [opening.format(question=question, header=suffix["headers"][kind])]
    for option_id, text in options:
        pieces.append(f"{option_id}\n" if text in ("", option_id) else f"{option_id}: {text}\n")
    pieces.append(suffix["tail"])
    if any("\\" in piece for piece in pieces):
        raise RuntimeError(f"a backslash is left in the suffix: {pieces}")
    return pieces


def question_ids(tokenizer, conversation, pieces):
    """The whole input and the offset of each option line's last token."""
    ids = list(conversation)
    ends = []
    for piece in pieces:
        ids += encode(tokenizer, piece)
        ends.append(len(ids) - 1)
    return ids, ends[1:-1]


def pointer_answer(hidden, offsets, pointer, temperature):
    """The pointer head as the manifest states it: logits in F32 from the
    final norm's rows, then softmax at the type's temperature (in F64)."""
    query = pointer["q.weight"] @ hidden[-1]
    keys = hidden[offsets] @ pointer["k.weight"].T
    width = query.shape[0]
    logits = (keys @ query) / math.sqrt(width) * torch.exp(pointer["log_scale"])
    if logits.dtype != torch.float32:
        raise RuntimeError("the logits are not F32")
    logits = logits.double()
    return logits, torch.softmax(logits / temperature, dim=0)


class LayerIO:
    """What goes into and comes out of the layers `indices`, `[tokens, 1024]`
    F32, overwritten by every pass."""

    def __init__(self, model, indices):
        self.input, self.output = {}, {}
        for i in indices:
            model.layers[i].register_forward_pre_hook(self._input(i), with_kwargs=True)
            model.layers[i].register_forward_hook(self._output(i))

    def _input(self, i):
        def hook(_module, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            self.input[i] = x[0].detach().contiguous().clone()

        return hook

    def _output(self, i):
        def hook(_module, _args, output):
            y = output[0] if isinstance(output, tuple) else output
            self.output[i] = y[0].detach().contiguous().clone()

        return hook


def check_lower_layers(model, io, lower, inputs):
    """Layers 0 to 11 of the 24-layer model give what the 12-layer trunk
    reference gives, bit for bit. Returns the trunk's final norm at the last
    token of each of `inputs`."""
    trunk_io = LayerIO(lower, range(LOWER))
    norms = []
    for ids in inputs:
        with torch.no_grad():
            normed = lower(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
            model(input_ids=torch.tensor([ids]), use_cache=False)
            ours = model.norm(io.output[LOWER - 1][None])[0]
        for i in range(LOWER):
            if not torch.equal(trunk_io.output[i], io.output[i]):
                raise RuntimeError(f"layer {i} of the 24-layer model differs from the trunk reference")
        if not torch.equal(normed, ours):
            raise RuntimeError("the norm of layer 11 differs from the trunk reference")
        norms.append(normed[-1].clone())
    print(f"layers 0 to 11 and their norm: bit for bit the 12-layer trunk's on {len(inputs)} inputs")
    return norms


def round_half_even(values):
    """The BF16 bits of F32 `values`, by integer arithmetic: round to nearest,
    ties to even. Says nothing about NaN."""
    bits = values.contiguous().view(torch.int32).numpy().view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def to_bf16(values):
    """`torch`'s F32 to BF16, checked: ties to even, and NaN stays NaN."""
    rounded = values.to(torch.bfloat16)
    nan = torch.isnan(values).numpy()
    found = rounded.contiguous().view(torch.int16).numpy().view(np.uint16)
    if not np.array_equal(found[~nan], round_half_even(values)[~nan]):
        raise RuntimeError("torch's BF16 rounding is not round half to even")
    if not torch.isnan(rounded)[torch.isnan(values)].all():
        raise RuntimeError("torch's BF16 rounding loses a NaN")
    return rounded


def rounding_table():
    values = torch.from_numpy(np.array(ROUNDING_BITS, dtype=np.uint32).view(np.float32).copy())
    rounded = to_bf16(values)
    # A tensor as long as a weight may take another code path in torch.
    repeated = to_bf16(values.repeat(1000))
    if not torch.equal(repeated.view(torch.int16), rounded.view(torch.int16).repeat(1000)):
        raise RuntimeError("torch rounds a long tensor differently")
    return values, rounded


def question_main(goldens_dir, tokenizer_path, arc_dir, out_path):
    # A reference is never overwritten (docs/design/arc-forward.md).
    if os.path.exists(out_path):
        sys.exit(f"{out_path} exists: give a new name")
    from tokenizers import Tokenizer  # only this mode needs it

    manifest_path = os.path.join(goldens_dir, "manifest.json")
    check_sha256(manifest_path, MANIFEST_SHA256)
    with open(manifest_path) as f:
        manifest = json.load(f)
    if (manifest["cut"], manifest["depth"]) != (LOWER, DEPTH):
        raise RuntimeError(f"the manifest's cut and depth are {manifest['cut']} and {manifest['depth']}")
    check_sha256(tokenizer_path, TOKENIZER_SHA256)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    conversations = load_conversations(goldens_dir, tokenizer)

    lower_state = read_lower(arc_dir)
    upper = read_as_in_manifest(os.path.join(arc_dir, QUESTION_DIR, "upper.safetensors"), manifest["upper_tensors"])
    pointer = read_as_in_manifest(
        os.path.join(arc_dir, QUESTION_DIR, "pointer.safetensors"), manifest["pointer_head"]["tensors"]
    )
    kept = [name for name in upper if name.endswith(KEPT_F32)]
    kept_bytes = sum(upper[name].numel() * 4 for name in kept)
    if (len(kept), kept_bytes) != (18, 5184):
        raise RuntimeError(f"{len(kept)} upper tensors ({kept_bytes} bytes) would stay F32, not 18 (5184)")
    states = {
        "f32": upper,
        "bf16": {n: t if n in kept else to_bf16(t).to(torch.float32) for n, t in upper.items()},
    }

    model = build_model(arc_dir, DEPTH)
    model.load_state_dict(lower_state | upper, strict=True, assign=True)
    use_arcs_rotary_frequencies(model)
    full = [i for i, layer in enumerate(model.layers) if hasattr(layer, "self_attn")]
    if full != [3, 7, 11, 15, 19, 23]:
        raise RuntimeError(f"full attention is in layers {full}")
    io = LayerIO(model, range(DEPTH))
    lower = load_model(arc_dir)
    use_arcs_rotary_frequencies(lower)
    trunk_norms = check_lower_layers(model, io, lower, [IDS] + [ids for _, ids in conversations])[1:]
    del lower

    cases, same_in_one_piece = [], 0
    for c, (name, conversation) in enumerate(conversations):
        for kind, (type_name, question, options) in enumerate(QUESTIONS):
            pieces = suffix_pieces(manifest["rendering"], type_name, question, options)
            ids, offsets = question_ids(tokenizer, conversation, pieces)
            same_in_one_piece += ids[len(conversation) :] == encode(tokenizer, "".join(pieces))
            temperature = manifest["calibration"]["temperatures"][type_name]
            cases.append((c, name, kind, type_name, ids, offsets, temperature))

    # How much the assumption about the pieces matters for these rows.
    print(f"the suffix tokenized as one piece gives the same ids in {same_in_one_piece} of {len(cases)} rows")

    answers, layers = {}, {}
    prefix_error = 0.0
    for run, state in states.items():
        model.load_state_dict(lower_state | state, strict=True, assign=True)
        answers[run] = []
        for row, (c, name, _kind, type_name, ids, offsets, temperature) in enumerate(cases):
            with torch.no_grad():
                hidden = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
                # The attention is causal: the conversation's last token has the
                # trunk's own value here too, up to how the products are blocked.
                at_end = model.norm(io.output[LOWER - 1][None])[0][len(conversations[c][1]) - 1]
                answers[run].append(pointer_answer(hidden, offsets, pointer, temperature))
            error = ((at_end - trunk_norms[c]).abs().max() / trunk_norms[c].abs().max()).item()
            prefix_error = max(prefix_error, error)
            if row == 1:
                layers[run] = {
                    f"row1.layers.{n}.{side}": kept_side[n]
                    for n in range(LOWER, DEPTH)
                    for side, kept_side in (("input", io.input), ("output", io.output))
                }
            print(f"{run} row {row:2} {name} {type_name:6} {len(ids)} tokens done", flush=True)
    print(f"the trunk's final norm inside the question runs: off by at most {prefix_error:.1e} relative")
    if prefix_error > 1e-4:
        raise RuntimeError("the lower layers of the question runs are not the trunk's")

    largest, changed = 0.0, []
    print("row  conversation          type    tokens  |dp| max  top F32  top BF16  probabilities (F32)")
    for row, (_c, name, _kind, type_name, ids, _offsets, _t) in enumerate(cases):
        p32, p16 = answers["f32"][row][1], answers["bf16"][row][1]
        difference = (p32 - p16).abs().max().item()
        largest = max(largest, difference)
        top32, top16 = int(p32.argmax()), int(p16.argmax())
        if top32 != top16:
            changed.append(row)
        print(
            f"{row:3}  {name:20}  {type_name:6}  {len(ids):6}  {difference:.6f}  {top32:7}  {top16:8}  "
            + " ".join(f"{p:.4f}" for p in p32.tolist())
        )
    passes = largest <= GATE and not changed
    chosen = "bf16" if passes else "f32"
    print(f"largest probability difference {largest:.6f} (limit {GATE}); rows whose top option changes: {changed or 'none'}")
    print(f"gate {'passes' if passes else 'fails'}: take {'B2 (upper layers in BF16)' if passes else 'B2-F32'}")

    tensors = dict(layers[chosen])
    for row, (_c, _name, kind, _type, ids, offsets, _t) in enumerate(cases):
        tensors[f"row{row}.ids"] = torch.tensor(ids, dtype=torch.int64)
        tensors[f"row{row}.options"] = torch.tensor(offsets, dtype=torch.int64)
        tensors[f"row{row}.kind"] = torch.tensor([kind], dtype=torch.int64)
        logits, probabilities = answers[chosen][row]
        tensors[f"row{row}.logits"] = logits.contiguous().clone()
        tensors[f"row{row}.probabilities"] = probabilities.contiguous().clone()
    tensors["round.input"], tensors["round.bf16"] = rounding_table()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    metadata = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": importlib.metadata.version("tokenizers"),
        "rotary": "rayline-ai/vllm-arc a7128a1 FORK_YARN_INV_FREQ (pairs 16 to 24)",
        "upper weights": "rounded to BF16, as F32" if chosen == "bf16" else "F32",
        "case_ids": json.dumps([name for name, _ in CONVERSATIONS]),
        "assumed": "suffix pieces: opening, one per option line, tail; noul ids true and false; the manifest's backslash-n are newlines",
    }
    save_file(tensors, out_path, metadata=metadata)
    print(f"{len(tensors)} tensors to {out_path} (upper weights: {chosen})")
    print(f"data sha256 {data_sha256(tensors)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 4 and args[0] == "--signals":
        signals_main(args[2], os.path.expanduser(args[1]), args[3])
    elif len(args) == 4 and args[0] == "--long":
        long_main(args[2], os.path.expanduser(args[1]), args[3])
    elif len(args) == 5 and args[0] == "--question":
        question_main(os.path.expanduser(args[1]), os.path.expanduser(args[2]), args[3], args[4])
    elif len(args) == 2 and not args[0].startswith("--"):
        main(args[0], args[1])
    else:
        sys.exit(
            "usage: arc_reference.py ARC_DIR OUT.safetensors\n"
            "       arc_reference.py --signals GOLDENS_DIR ARC_DIR OUT.safetensors\n"
            "       arc_reference.py --long GOLDENS_DIR ARC_DIR OUT.safetensors\n"
            "       arc_reference.py --question GOLDENS_DIR TOKENIZER ARC_DIR OUT.safetensors"
        )
