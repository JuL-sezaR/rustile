#!/usr/bin/env python3
"""Summarizes saved trunkbench outputs into the README's tables.

    python3 -I tools/trunkbench_tables.py SERIES FILE [FILE ...]

Each FILE is the raw output of one `trunkbench --series SERIES` process (the
header lines before the table are ignored). Times, stall and "hidden" are
given as the lowest to the highest value over the processes; the counters
(reloads, MiB moved, prefetches, peak resident) were the same in every
process and the script says so if they were not. A row has 12 cells, or 10
in outputs saved before the eviction and prefetch times were added; those two
are given over the processes that have them, "—" if none does, and the script
says how many those are if not all of them do. Standard library only.
"""
import sys

HEADER = ["Budget (MiB)", "Configuration", "Per request, ms: median (min to max)", "Reloads",
          "To device (MiB)", "To host (MiB)", "Prefetches (cancelled)", "Stall (ms)", "Hidden",
          "Peak resident (MiB)", "Evicting (ms)", "Starting prefetches (ms)"]
# Outputs saved before the last two columns have only the ones before them.
OLD_COLUMNS = 10


def parse(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("| ") and not line.startswith("| Budget"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) not in (OLD_COLUMNS, len(HEADER)):
                raise SystemExit(f"{path}: a row has {len(cells)} cells, not {OLD_COLUMNS} or {len(HEADER)}")
            rows.append(cells)
    if not rows:
        raise SystemExit(f"{path}: no table")
    return rows


def median_ms(cell):
    return float(cell.split()[0])


def span(values, fmt):
    lo, hi = min(values), max(values)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)} to {fmt(hi)}"


def main(series, paths):
    runs = [parse(p) for p in paths]
    assert all(len(r) == len(runs[0]) for r in runs), "the files have different tables"
    print(f"series {series}, {len(runs)} processes: {', '.join(paths)}")
    have = sum(any(len(c) > OLD_COLUMNS for c in r) for r in runs)
    if 0 < have < len(runs):
        print(f"Evicting and Starting prefetches are from {have} of the {len(runs)} processes.")
    print()
    print("| Budget (MiB) | Configuration | Median per request (ms), over the processes | Reloads | To device (MiB) | Prefetches (cancelled) | Stall (ms) | Hidden (share of the overhead), over the processes | Peak resident (MiB) | Evicting (ms) | Starting prefetches (ms) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for i, first in enumerate(runs[0]):
        cells = [r[i] for r in runs]
        same = lambda k: all(c[k] == cells[0][k] for c in cells)
        for k in (0, 1, 3, 4, 5, 6, 9):
            if not same(k):
                print(f"NOTE: column {HEADER[k]!r} differs between processes for {first[0]} {first[1]}: {[c[k] for c in cells]}", file=sys.stderr)
        times = span([median_ms(c[2]) for c in cells], lambda v: f"{v:.0f}")
        stall = span([float(c[7]) for c in cells], lambda v: f"{v:.1f}")
        added = []
        for k in range(OLD_COLUMNS, len(HEADER)):
            values = [float(c[k]) for c in cells if len(c) > k]
            added.append(span(values, lambda v: f"{v:.1f}") if values else "—")
        hidden = "—" if first[8] == "—" else ", ".join(c[8] for c in cells)
        print(f"| {first[0]} | {first[1]} | {times} | {first[3]} | {first[4]} | {first[6]} | {stall} | {hidden} | {first[9]} | {added[0]} | {added[1]} |")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])
