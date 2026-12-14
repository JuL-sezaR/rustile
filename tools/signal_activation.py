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
"""Which activation sits between the signal heads' two linear layers?

    uv run tools/signal_activation.py ARC_DIR [GOLDENS_DIR]

ARC_DIR holds config.json and model.safetensors of release 20261111;
GOLDENS_DIR (default ~/models/arc-goldens) the files tools/arc_goldens.py reads.

**No file of Rayline's that we read names this activation.** The release has
the heads' weights (`signals.<head>.net.0` and `net.2`, with a standardization
before them and a Platt map after) and nothing between the two linear layers.
This script identifies it from results: it puts each of 11 candidates there,
runs ARC's trunk in F32 on the token ids of the 26 golden requests that carry
probabilities (780 probabilities), and compares the heads' output with the
published numbers. The one with the smallest error is *inferred*, not published.

    z = net.2(act(net.0((h - mean) / scale)))
    p = sigmoid(platt[:, 0] * z + platt[:, 1])

`h` is the final norm's output at the last token. One setup for every
candidate: the reference trunk of tools/arc_reference.py with ARC's rotary
table, the published token ids, heads in F64.

It prints: the 11-candidate table; a scan of leaky slopes (is it exactly ReLU,
or nearly?); the same for the 20 requests of at most 64 tokens (the ones
arcmodel can run today); and a BF16 run of our own against the F32 one, which
shows how big the difference between two precisions is by itself. The goldens
come from a BF16 engine, so even the right activation cannot match them
exactly. Nothing here is a benchmark.
"""

import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors import safe_open  # noqa: E402

import arc_goldens  # noqa: E402
import arc_reference  # noqa: E402

CANDIDATES = [
    ("ReLU", F.relu),
    ("Leaky ReLU (0.01)", F.leaky_relu),
    ("GELU (exact)", F.gelu),
    ("GELU (tanh)", lambda x: F.gelu(x, approximate="tanh")),
    ("Mish", F.mish),
    ("SiLU", F.silu),
    ("Softplus", F.softplus),
    ("ELU", F.elu),
    ("Sigmoid", torch.sigmoid),
    ("Tanh", torch.tanh),
    ("None (identity)", lambda x: x),
]
SLOPES = [-0.02, -0.01, -0.005, -0.002, 0.0, 0.002, 0.005, 0.01, 0.02]
SHORT = 64  # the longest sequence arcmodel runs today


def load_heads(arc_dir):
    """`{head: {name: F64 tensor}}` from `signals.<head>.<name>`."""
    names = ("mean", "scale", "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "platt")
    heads = {}
    with safe_open(os.path.join(arc_dir, "model.safetensors"), framework="pt") as f:
        for head in arc_goldens.HEADS:
            heads[head] = {n: f.get_tensor(f"signals.{head}.{n}").double() for n in names}
    return heads


def last_hidden(model, rows):
    """The final norm's output at the last token of each row, in F64."""
    with torch.no_grad():
        return [
            model(input_ids=torch.tensor([r["ids"]]), use_cache=False).last_hidden_state[0][-1].double()
            for r in rows
        ]


def head_probabilities(h, tensors, activation):
    x = (h - tensors["mean"]) / tensors["scale"]
    z = tensors["net.2.weight"] @ activation(tensors["net.0.weight"] @ x + tensors["net.0.bias"]) + tensors["net.2.bias"]
    platt = tensors["platt"]
    return torch.sigmoid(platt[:, 0] * z + platt[:, 1])


def errors(hidden, rows, heads, activation):
    """Absolute differences from the goldens, every probability of every row."""
    out = []
    for h, row in zip(hidden, rows):
        for head in arc_goldens.HEADS:
            golden = torch.tensor(row["golden"][head], dtype=torch.float64)
            out.append((head_probabilities(h, heads[head], activation) - golden).abs())
    return torch.cat(out)


def table(title, hidden, rows, heads, candidates):
    print(f"\n{title}")
    print("| Candidate | Largest error | Mean error |")
    print("|---|---|---|")
    results = []
    for name, act in candidates:
        e = errors(hidden, rows, heads, act)
        results.append((e.max().item(), e.mean().item(), name))
    for largest, mean, name in sorted(results):
        print(f"| {name} | {largest:.4f} | {mean:.4f} |")
    return results


def bf16_copy(arc_dir):
    """The same model with its parameters rounded to BF16, so that it computes in BF16.

    Only parameters: `model.to(bfloat16)` would round the rotary frequencies too.
    """
    model = arc_reference.load_model(arc_dir)
    arc_reference.use_arcs_rotary_frequencies(model)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    return model


def main(arc_dir, goldens_dir):
    rows = arc_goldens.load_rows(goldens_dir)
    heads = load_heads(arc_dir)
    short = [i for i, r in enumerate(rows) if len(r["ids"]) <= SHORT]
    probabilities = sum(len(r["golden"][h]) for r in rows for h in arc_goldens.HEADS)
    print("SCOPE: which activation sits between the signal heads' two linear layers (inferred, not published)")
    print(f"rows: {len(rows)} with probabilities, {probabilities} probabilities; {len(short)} rows have at most {SHORT} tokens")
    print(f"tokens: {min(len(r['ids']) for r in rows)} to {max(len(r['ids']) for r in rows)}")

    model = arc_reference.load_model(arc_dir)
    arc_reference.use_arcs_rotary_frequencies(model)
    hidden = last_hidden(model, rows)
    print("reference trunk: transformers", arc_reference.transformers.__version__, "torch", torch.__version__,
          "F32, ARC's rotary table (pairs 16 to 24)")

    table(f"All {len(rows)} rows, F32 trunk:", hidden, rows, heads, CANDIDATES)

    print("\nLeaky slope scan, F32 trunk (mean error over all rows):")
    print("| Slope | Largest error | Mean error |")
    print("|---|---|---|")
    scan = []
    for s in SLOPES:
        e = errors(hidden, rows, heads, lambda x, s=s: F.leaky_relu(x, s))
        scan.append((e.mean().item(), s))
        print(f"| {s:+.3f} | {e.max().item():.4f} | {e.mean().item():.5f} |")
    print(f"best slope: {min(scan)[1]:+.3f}")

    short_rows = [rows[i] for i in short]
    short_hidden = [hidden[i] for i in short]
    keep = {"ReLU", "GELU (exact)", "SiLU"}
    table(f"The {len(short)} rows of at most {SHORT} tokens, F32 trunk:", short_hidden, short_rows, heads,
          [c for c in CANDIDATES if c[0] in keep])

    bf = bf16_copy(arc_dir)
    bf_hidden = last_hidden(bf, rows)
    print("\nOur own BF16 run (parameters and activations in BF16, CPU, torch's kernels; not Rayline's engine):")
    table("Against the goldens:", bf_hidden, rows, heads, [c for c in CANDIDATES if c[0] in {"ReLU", "Leaky ReLU (0.01)", "GELU (exact)", "SiLU"}])
    relu = dict(CANDIDATES)["ReLU"]
    diff = torch.cat([
        (head_probabilities(a, heads[h], relu) - head_probabilities(b, heads[h], relu)).abs()
        for a, b in zip(hidden, bf_hidden) for h in arc_goldens.HEADS
    ])
    print(f"\nReLU, our F32 run against our BF16 run: largest {diff.max().item():.4f}, mean {diff.mean().item():.4f}")
    print("(the size of the difference two precisions make by themselves)")


if __name__ == "__main__":
    if not 2 <= len(sys.argv) <= 3:
        sys.exit("usage: signal_activation.py ARC_DIR [GOLDENS_DIR]")
    main(sys.argv[1], os.path.expanduser(sys.argv[2] if len(sys.argv) == 3 else "~/models/arc-goldens"))
