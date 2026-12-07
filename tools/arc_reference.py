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

ARC_DIR holds config.json and model.safetensors of release 20261111 (see
docs/design/arc-weights.md, "Download"). Nothing here is a benchmark.

Every saved tensor is captured from the reference's own modules and
functions; nothing is recomputed here.
"""

import json
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"

import torch  # noqa: E402
import transformers  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import (  # noqa: E402
    Qwen3_5TextConfig,
)

# The same list is in arcmodel/tests/common/mod.rs, which checks it against
# the one saved here. 23 is not a power of two, so tiles have padding.
IDS = [
    760, 6511, 314, 9338, 369, 11, 248044, 1024, 77, 130000, 42, 9,
    200001, 5, 3333, 18, 99999, 2, 248319, 0, 4096, 65535, 12345,
]  # fmt: skip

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
    versions = {"torch": torch.__version__, "transformers": transformers.__version__}
    save_file(tensors, out_path, metadata=versions)
    print(f"{len(tensors)} tensors to {out_path} ({versions})")
    print(f"final norm: max |x| {kept.tensors['norm'].abs().max().item():.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: arc_reference.py ARC_DIR OUT.safetensors")
    main(sys.argv[1], sys.argv[2])
