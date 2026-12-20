# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.26.0",
#   "safetensors==0.8.0",
#   "numpy==2.5.5",
# ]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""The reference for ARC's shared trunk: `transformers`' Qwen3.5 text model,
layers 0 to 11, in F32 on the CPU, on ARC 1.0's weights (the BF16 ones
upcast). It saves what `arcmodel`'s ignored tests compare against.

    uv run tools/arc_reference.py ARC_DIR OUT.safetensors
    uv run tools/arc_reference.py --signals GOLDENS_DIR ARC_DIR OUT.safetensors
    uv run tools/arc_reference.py --long GOLDENS_DIR ARC_DIR OUT.safetensors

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
import json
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


def load_model(arc_dir):
    with open(os.path.join(arc_dir, "config.json")) as f:
        config = Qwen3_5TextConfig(**json.load(f)["text_config"])
    config._attn_implementation = "eager"
    if config.num_hidden_layers != 12:
        raise RuntimeError(f"expected 12 layers, not {config.num_hidden_layers}")
    model = qwen.Qwen3_5TextModel(config).eval()
    state = {}
    path = os.path.join(arc_dir, "model.safetensors")
    with safe_open(path, framework="pt") as f:
        for name in f.keys():
            if name.startswith(PREFIX):
                state[name.removeprefix(PREFIX)] = f.get_tensor(name).to(torch.float32)
    # strict: every weight of the model comes from the file, none is left random.
    model.load_state_dict(state, strict=True, assign=True)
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
        digest.update(t.numpy().tobytes())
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


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 4 and args[0] == "--signals":
        signals_main(args[2], os.path.expanduser(args[1]), args[3])
    elif len(args) == 4 and args[0] == "--long":
        long_main(args[2], os.path.expanduser(args[1]), args[3])
    elif len(args) == 2 and not args[0].startswith("--"):
        main(args[0], args[1])
    else:
        sys.exit(
            "usage: arc_reference.py ARC_DIR OUT.safetensors\n"
            "       arc_reference.py --signals GOLDENS_DIR ARC_DIR OUT.safetensors\n"
            "       arc_reference.py --long GOLDENS_DIR ARC_DIR OUT.safetensors"
        )
