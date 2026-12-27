#!/usr/bin/env python3
"""Flamegraph (SVG) of the GPU time of one trunk pass, from nsys sqlite exports.

usage: gpu_flamegraph.py OUT.svg LABEL=TRACE.sqlite [LABEL=TRACE.sqlite ...]

TRACE is `nsys export --type sqlite` of `trunkbench --series trunk`. The pass
drawn is the median-length one of requests 1 to 5 of the first configuration
(everything fits). It runs from its first kernel to its last: host work before
and after is not in it. Kernels are grouped by the wait that follows them, which
is one per decoder layer. Width is time on the GPU; "idle" is the rest. Times
are under the profiler. Host (CPU) stacks are not in the trace.
"""
import sqlite3
import sys
from xml.sax.saxutils import escape

W, ROW, PAD = 1600, 22, 10
COLORS = {"causal_conv_silu": "#e4572e", "gated_delta": "#f3a712",
          "linear": "#4c9be8", "causal_attention": "#a86bd1",
          "idle": "#d9d9d9", "layer": "#8fc0a9"}


def load(path):
    c = sqlite3.connect(path)
    k = c.execute(
        "select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
        "join StringIds s on k.demangledName = s.id order by k.start").fetchall()
    sync = c.execute(
        "select r.start, r.end from CUPTI_ACTIVITY_KIND_RUNTIME r "
        "join StringIds s on r.nameId = s.id "
        "where s.value like 'cuStreamSynchronize%' order by r.start").fetchall()
    return [(a, b, n.split("(")[0].split("<")[0].split("::")[-1].removesuffix("_entry"))
            for a, b, n in k], sync


def period(names):
    for p in range(1, len(names) // 2 + 1):
        if len(names) % p == 0 and all(names[i] == names[i - p] for i in range(p, len(names))):
            return p
    raise SystemExit("the kernel sequence does not repeat")


def one_pass(path):
    kernels, sync = load(path)
    p = period([k[2] for k in kernels])
    passes = [kernels[i * p:(i + 1) * p] for i in range(1, 6)]
    req = sorted(passes, key=lambda r: r[-1][1] - r[0][0])[2]
    lo, hi = req[0][0], req[-1][1]
    ends = [e for _, e in sync if lo < e < hi] + [hi]
    segments, start, i = [], lo, 0
    for end in ends:
        part = []
        while i < len(req) and req[i][0] < end:
            part.append(req[i])
            i += 1
        if not part:
            continue
        stop = part[-1][1] if i == len(req) else req[i][0]
        times = {}
        for a, b, n in part:
            times[n] = times.get(n, 0) + b - a
        segments.append((times, stop - start))
        start = stop
    layer, out = 0, []
    for times, span in segments:
        if "gated_delta" in times or "causal_attention" in times:
            kind = "full attention" if "causal_attention" in times else "linear attention"
            name = f"layer {layer}: {kind}"
            layer += 1
        else:
            name = "outside the layers"
        out.append((name, times, span))
    return out, hi - lo


def color(name):
    return next((v for k, v in COLORS.items() if name.startswith(k)), "#b9c6d3")


def box(svg, x, y, w, label, ns, total, fill):
    tip = f"{label}: {ns / 1e6:.3f} ms, {100 * ns / total:.1f}% of the pass"
    svg.append(f'<g><title>{escape(tip)}</title><rect x="{x:.2f}" y="{y}" width="{max(w - 0.6, 0.4):.2f}" '
               f'height="{ROW - 2}" rx="2" fill="{fill}"/>')
    room = int((w - 8) / 6.6)
    if room >= 3:
        full = f"{label} {ns / 1e6:.2f} ms"
        text = full if len(full) <= room else label if len(label) <= room else label[:room - 1] + "…"
        svg.append(f'<text x="{x + 4:.2f}" y="{y + 14}">{escape(text)}</text>')
    svg.append("</g>")


def draw(out, traces):
    svg, y = [], PAD
    for label, path in traces:
        segments, total = one_pass(path)
        layers, merged = [], {}
        for name, times, span in segments:
            kids = sorted(times.items(), key=lambda t: -t[1])
            kids.append(("idle", max(span - sum(times.values()), 0)))
            layers.append((name, kids, span))
            for n, t in times.items():
                merged[n] = merged.get(n, 0) + t
        by_kernel = [(n, [], t) for n, t in sorted(merged.items(), key=lambda t: -t[1])]
        by_kernel.append(("idle", [], total - sum(merged.values())))
        # Root at the top, layers or kernels under it (icicle layout).
        svg.append(f'<text class="h" x="{PAD}" y="{y + 14}">{escape(label)}: by layer, in the order they run</text>')
        y += ROW
        scale = (W - 2 * PAD) / total
        box(svg, PAD, y, W - 2 * PAD, "one trunk pass", total, total, "#c9d6df")
        x = PAD
        for name, kids, span in layers:
            box(svg, x, y + ROW, span * scale, name, span, total, COLORS["layer"])
            cx = x
            for child, t in kids:
                box(svg, cx, y + 2 * ROW, t * scale, child, t, total, color(child))
                cx += t * scale
            x += span * scale
        y += 3 * ROW + PAD
        svg.append(f'<text class="h" x="{PAD}" y="{y + 14}">{escape(label)}: by kernel, all layers together</text>')
        y += ROW
        x = PAD
        for name, _, t in by_kernel:
            box(svg, x, y, t * scale, name, t, total, color(name))
            x += t * scale
        y += ROW + 3 * PAD
        print(label, f"pass {total / 1e6:.2f} ms", sum(n.startswith("layer") for n, _, _ in layers), "layers,",
              ", ".join(f"{n} {100 * t / total:.0f}%" for n, _, t in by_kernel[:4]),
              f"idle {100 * by_kernel[-1][2] / total:.0f}%")
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{y}" viewBox="0 0 {W} {y}">'
            "<style>text{font:11px monospace;fill:#111}.h{font:bold 13px sans-serif}"
            "g:hover rect{stroke:#000;stroke-width:1}</style>"
            f'<rect width="{W}" height="{y}" fill="#fff"/>')
    with open(out, "w") as f:
        f.write(head + "".join(svg) + "</svg>\n")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    draw(sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]])
