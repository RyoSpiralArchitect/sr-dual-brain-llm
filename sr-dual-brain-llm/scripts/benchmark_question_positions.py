"""Two supplementary checks of position using only the already frozen utterances."""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_question_recovery as trial

first = trial.primary
cases = first.cases
FILL = (3, 5, 6, 7, 9, 10, 11, 13)
ORDER = (2, 4, 8, 12)
EXTRA = {
    "interval": "66a464da2b1b2606891143ef352e03831479f995af8c1a3a4dc8d5731cdc957c",
    "permuted": "5c8b4e9cdb34dc0a4fb82abf2d4e72ea25f1a90bdbe9a3fb7aba080e22a2e053",
}
ENGINES = dict(trial.ENGINES, adjacent=first.ENGINES["adjacent"])
HISTORY = (*cases.FIT, *cases.TEST, *first.REFERENCE, *cases.EXTRA, *cases.FOLLOW_UP)
ORIGINAL = {"interval": "adjacent", "permuted": "number", "returning": "number"}


def interval():
    # Keep both directions, every ending, and the same prefix at each gap.
    full = cases.scheduled("distance")
    if set(FILL) != set(range(1, 14)) - set(cases.FRESH):
        raise ValueError("Lengths overlap or leave gaps")
    for n in FILL:
        for scene, probe, a, b, warm, qs, gold in full:
            length, suffix = probe.split("_", 1)
            if length == "16":
                seq = (*qs[: n + 1], qs[-1])
                target = {len(seq): gold[len(qs)]} if gold else {}
                yield scene, f"{n}_{suffix}", a, b, warm, seq, target


def permuted():
    for scene, probe, a, b, warm, qs, gold in trial.scheduled("returning"):
        if int(probe.split("_", 1)[0]) in ORDER:
            seq = (qs[0], *qs[2:-1], qs[1], qs[-1])
            if seq == qs or Counter(seq) != Counter(qs):
                raise ValueError("The matched order control changed wording or did not move the observation")
            yield scene, probe, a, b, warm, seq, gold


def inventory(panel):
    if panel in HISTORY:
        return first.inventory(panel)
    if panel == "returning":
        return trial.scheduled(panel), trial.PINS[panel]
    rows = list({"interval": interval, "permuted": permuted}[panel]())
    list(cases.pairs(rows))
    if trial.worker.bench.digest(rows) != EXTRA[panel] or len({r[2:6] for r in rows}) != len(rows):
        raise ValueError(f"Different or repeated inputs for {panel}")
    return rows, EXTRA[panel]


def location(panel, arm):
    """Reuse the original observations when the source experiment has already run."""
    if arm not in (ORIGINAL.get(panel, "closing"), "dormant"):
        raise ValueError("Reader is outside the matched comparison")
    if panel in HISTORY:
        return "compatibility" if arm == "dormant" else "study"
    return {"interval": "intervals", "permuted": "order", "returning": "recovery"}[panel]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=(*ORIGINAL, *HISTORY))
    parser.add_argument("arm", choices=ENGINES)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    rows, pin = inventory(args.panel)
    folder = args.directory / location(args.panel, args.arm) / "rows"
    args.rows = folder / f"{args.panel}{args.arm}{os.environ['PYTHONHASHSEED']}.json"
    snapshot = trial.snapshot if args.panel in ("permuted", "returning") else first.snapshot
    trial.worker.run_worker(
        args,
        {ENGINES[args.arm]},
        pin,
        inventory=rows,
        snapshot=None if args.panel in first.REFERENCE else snapshot,
    )
