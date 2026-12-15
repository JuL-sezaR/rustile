"""ARC 1.0's published signal goldens, matched to the token ids they were made
from. Shared by tools/signal_activation.py and tools/arc_reference.py.

    python3 -I tools/arc_goldens.py ~/models/arc-goldens      # prints a summary

The directory holds three files (docs/design/arc-forward.md, "Golden files" has
the download commands and their sha256):

- `goldens.signals.jsonl`: Rayline's expected probabilities of the three signal
  heads, from Hugging Face `rayline-ai/ARC-1.0` at 3b581eac. 28 of its 54 rows
  have empty `scopes` and carry none; 26 carry them.
- `tokens.jsonl`: the token ids and readout offsets of every golden request,
  from `rayline-ai/rayline-cli` at 7096ee75 (crate `rayline-arc-input`,
  `tests/fixtures/arc-1.0-20261111-goldens.jsonl`).
- `provenance.json`: the class order of each head.

The two files name a request differently: the fixture's `case_id` has a suffix
(`...@4a773c`) and 3 of its 54 rows repeat another's request. So rows are matched
by the request body (`messages`, `system`, `tools`), never by id.
"""

import json
import os
import sys

HEADS = ("pii.payload", "topic.domain", "topic.operation")


def _body_key(body):
    return json.dumps({k: body.get(k) for k in ("messages", "system", "tools")}, sort_keys=True)


def load_classes(goldens_dir):
    """`{head: [class names in the order of the head's output]}`."""
    with open(os.path.join(goldens_dir, "provenance.json")) as f:
        signals = json.load(f)["components"]["signals"]
    if set(signals) != set(HEADS):
        raise RuntimeError(f"the heads are {sorted(signals)}, not {sorted(HEADS)}")
    return {head: list(signals[head]["classes"]) for head in HEADS}


def load_rows(goldens_dir):
    """The golden rows that carry probabilities, in file order.

    Each row is a dict: `case_id` (the golden's own), `ids` and `offsets` (from
    the fixture), and `golden`, `{head: [probability per class, in class
    order]}`. Raises if something the later steps rely on does not hold:
    equal bodies must have equal ids, the last readout offset must be the last
    token (the heads read the last token of the request), and every row must
    have `conversation` scope in all three heads or in none.
    """
    classes = load_classes(goldens_dir)
    by_body = {}
    with open(os.path.join(goldens_dir, "tokens.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            seen = by_body.setdefault(_body_key(json.loads(row["body"])), row)
            if seen["tokens"] != row["tokens"]:
                raise RuntimeError(f"{row['case_id']} and {seen['case_id']} have one body, two token lists")
    rows = []
    with open(os.path.join(goldens_dir, "goldens.signals.jsonl")) as f:
        for line in f:
            golden = json.loads(line)
            scopes = {head: golden["signals"][head]["scopes"] for head in HEADS}
            have = ["conversation" in s for s in scopes.values()]
            if not any(have):
                if any(scopes.values()):
                    raise RuntimeError(f"{golden['case_id']}: scopes without a conversation one")
                continue
            if not all(have):
                raise RuntimeError(f"{golden['case_id']}: conversation scope in some heads only")
            fixture = by_body.get(_body_key(golden["request"]["request"]))
            if fixture is None:
                raise RuntimeError(f"{golden['case_id']}: no request in the token fixture")
            ids, offsets = fixture["tokens"], fixture["offsets"]
            if offsets[-1] != len(ids) - 1:
                raise RuntimeError(f"{golden['case_id']}: the last readout offset is not the last token")
            probabilities = {}
            for head in HEADS:
                by_class = scopes[head]["conversation"]["probabilities"]
                if set(by_class) != set(classes[head]):
                    raise RuntimeError(f"{golden['case_id']} {head}: classes differ from provenance.json")
                probabilities[head] = [float(by_class[c]) for c in classes[head]]
            rows.append({"case_id": golden["case_id"], "ids": ids, "offsets": offsets, "golden": probabilities})
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: arc_goldens.py GOLDENS_DIR")
    classes = load_classes(sys.argv[1])
    rows = load_rows(sys.argv[1])
    lengths = [len(r["ids"]) for r in rows]
    per_row = sum(len(c) for c in classes.values())
    print(f"{len(rows)} rows with probabilities; {per_row} classes in 3 heads; {len(rows) * per_row} probabilities")
    print(f"tokens: {min(lengths)} to {max(lengths)}; {sum(n <= 64 for n in lengths)} rows have at most 64")
