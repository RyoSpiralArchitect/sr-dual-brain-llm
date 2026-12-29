#!/usr/bin/env python3
"""Post-hoc analysis of identical final questions. Reads only the frozen context captures."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_cue_order as order

REPORT = Path(__file__).resolve().parents[2] / "docs/benchmarks/unconscious-cue-context-2026-12-30.metrics.json"


def contrasts(data):
    """Hold both source texts and the final utterance fixed within a scene."""
    groups = defaultdict(list)
    for scene in data["scenes"]:
        for case in order.cases(scene, data):
            groups[scene["id"], case.question].append(case)
    mixed = {}
    for key, group in groups.items():
        if len({c.expected for c in group}) < 2:
            continue
        if len({c.history for c in group}) != len(group):
            raise ValueError("Duplicated history in a contrast")
        mixed[key] = group
    return mixed


def summarize(groups, pairs):
    """A policy that ignores history can choose at most one role list per group."""
    counts = Counter()
    failures = []
    for (scene, _), group in groups.items():
        majority = max(Counter(c.expected for c in group).values())
        rows = [pairs[scene, c.name] for c in group]
        exact = sum(map(order.exact, rows))
        counts.update(decisions=len(rows), final_text_only_ceiling=majority, exact=exact,
                      groups=1, all_correct=int(exact == len(rows)),
                      all_clean=int(all(order.prior.clean(r) for pair in rows for r in pair)))
        if exact != len(rows):
            failures.append(dict(scene=scene, missed_probes=[c.name for c, pair in zip(group, rows, strict=True)
                                                           if not order.exact(pair)]))
    return dict(counts, failures=failures)


def archived_pairs(directory, arm, data, expected):
    copies = []
    for seed in order.prior.SEEDS:
        capture = order.prior.read(directory / f"{arm}.{seed}.json")
        order.verify(capture, arm, seed, data, context=True)
        blocks = capture["orders"]
        if not capture["complete"] or order.digest(blocks) != expected[seed]:
            raise ValueError("Not the retained complete context capture")
        copies.append(blocks)
    if copies[0] != copies[1]:
        raise ValueError("Hash seeds disagree")
    pairs = order.paired(*(copies[0][key]["rows"] for key in order.ORDERS))
    return {(a["scene"], a["probe"]): (a, b) for a, b in pairs}


def audit(directory):
    data = order.load(context=True)
    groups = contrasts(data)
    report = order.prior.read(REPORT)
    if report["fixture"] != order.CONTEXT_SHA:
        raise ValueError("Unexpected comparison fixture")
    arms = {}
    for arm in order.CONTEXT_ARMS:
        pairs = archived_pairs(directory, arm, data, report["arms"][arm]["order_digests"])
        arms[arm] = summarize(groups, pairs)
    return dict(post_hoc=True, fixture=order.CONTEXT_SHA, arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="The context subdirectory from the reproduction script")
    print(json.dumps(audit(parser.parse_args().directory), ensure_ascii=False, sort_keys=True, indent=2))
