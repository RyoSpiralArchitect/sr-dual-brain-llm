#!/usr/bin/env python3
"""Limit changes in observed behavior to the explicitly re-opened cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_speech_roles as previous

PINS = previous.experiment.FORMS
LITERAL = {"boundaries": previous.BOUNDARY_LITERAL["boundaries"],
           "forms": "b20d96a3b51136324ef98746f8be4234d123618ecd81a2d8b9e287858a43c5c0"}
AFFECTED = {"roles": [["ja302", "authored"], ["ja305", "authored"]],
            "boundaries": [["en1002", "close"]]}
read = previous.word.grade.read


def changed_rows(left, right, panel):
    """Include changed nonterminal turns and the resident cache observations."""
    changes = set()
    for order, rows in left["orders"].items():
        other = right["orders"][order]
        if panel == "boundaries":
            if rows["warmup"] != other["warmup"]:
                raise ValueError("A warm-up changed")
            rows, other = rows["rows"], other["rows"]
        for i, (a, b) in enumerate(zip(rows, other, strict=True)):
            if (a != b or panel == "boundaries" and
                    left["resident"][order][i] != right["resident"][order][i]):
                changes.add((a["scene"], a["probe"]))
    return [list(k) for k in sorted(changes)]


def score(directory):
    archive = previous.first.ARCHIVE.with_name("unconscious-cue-roles-boundaries.metrics.json")
    if previous.repair(directory) != read(archive):
        raise ValueError("Previous boundary result changed")
    hashes, changes, checks = {}, {}, {}
    for panel in (*previous.compact.PANELS, "speech", "boundaries"):
        folder = directory / panel
        hashes[panel] = obs = {k: {} for k in PINS}
        for seed in previous.first.SEEDS:
            for arm in PINS:
                obs[arm][seed] = previous.compact.fingerprint(folder, arm, seed, pins=PINS)
            if panel in AFFECTED:
                a, b = (read(folder / f"{arm}.{seed}.json") for arm in PINS)
                changes.setdefault(panel, {})[seed] = changed_rows(a, b, panel)
        if panel in AFFECTED:
            checks[panel] = all(v == AFFECTED[panel] for v in changes[panel].values())
        else:
            checks[panel] = obs["boundaries"] == obs["forms"]

    roles = previous.previous.study(directory, "roles", pins=PINS, edges=(tuple(PINS),))
    replay = previous.primary(directory, "boundaries", PINS)
    new = roles["arms"]["forms"]
    checks["weak_clues"] = (new["summary"]["clean"] == 640 and not new["refused"]
                            and new["repeatable"] and not roles["paired"]["boundaries_to_forms"]["common_exposures"])
    checks["proposals"] = (replay["arms"]["forms"]["summary"]["clean"] == 256
                           and replay["arms"]["forms"]["repeatable"] and not replay["delta"]["new_exposures"])
    saved = previous.first.prior.order.prior.saved_results(directory / "saved", fingerprints=LITERAL)
    checks["literal"] = all(v["rows_digest"] == previous.first.prior.ARCHIVED_TRANSFER and v["repeatable"]
                            for v in saved.values())
    return dict(engines=PINS, checks=checks, forms_pass=all(checks.values()), changed=changes,
                roles=new["summary"], boundaries=replay["arms"]["forms"]["summary"],
                literal={k: v["rows_digest"] for k, v in saved.items()}, observations=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["forms_pass"] else 1)
