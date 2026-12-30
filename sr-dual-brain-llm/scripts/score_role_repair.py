#!/usr/bin/env python3
"""Check repairs on old failures separately from transfer to additional words."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_same_word as word

previous, first = word.previous, word.first
PINS = word.experiment.REPAIR_PINS
LITERAL = {"clause": word.LITERAL["clause"],
           "repair": "fec0cc723fd2ea0ce471bb3af8ebb09e2e141545fb792cc11c24884eb11083bb"}
EDGES = (("clause", "repair"), ("owner", "repair"))
SHARED = ("resident", "arrives", "both")


def count(arm, probes, key):
    return sum(arm["by_probe"][p][key] for p in probes)


def score(directory):
    archive = first.ARCHIVE.with_name("unconscious-cue-roles-same-word.metrics.json")
    if word.score(directory) != word.grade.read(archive):
        raise ValueError("First ownership study changed")
    old, saved = previous.regressions(directory, engines={k: PINS[k] for k in LITERAL},
                                      literal=LITERAL, compare_to="clause")
    prior = {split: previous.study(directory, split, pins=PINS, edges=EDGES) for split in ("roles", "transfer")}
    experiments = {panel: word.primary(directory, panel=panel, pins=PINS, edges=EDGES)
                   for panel in word.experiment.INVENTORIES}
    panels = prior | experiments
    arms = [p["arms"]["repair"] for p in panels.values()]
    changes = [r for p in panels.values() for r in p["paired"].values()]
    earlier = [d["versus_clause"]["repair"] for d in old.values()]
    comparisons = [(p["arms"]["clause"], p["arms"]["repair"]) for p in experiments.values()]
    checks = {
        "complete_deposits": all(not v["refused"] for p in panels.values() for v in p["arms"].values()),
        "gains_en_and_ja": all(new["by_language"][l]["clean"] > base["by_language"][l]["clean"]
                               for base, new in comparisons for l in ("en", "ja")),
        "verb_conflicts": all(count(new, word.NEGATIVES, "wrong") < count(base, word.NEGATIVES, "wrong")
                              for base, new in comparisons),
        "releases_under_competition": all(count(new, SHARED, "two_clean") > 0 for _, new in comparisons),
        "no_lost_paths": not any(v["lost"] or v["dropped"] or v.get("pairs_lost") for v in changes),
        "no_new_exposures": not any(v["new_unwanted"] or v["new_path_exposures"] or v["common_exposures"]
                                    for v in changes),
        "no_wrong_or_repeat": not any(a["summary"][k] for a in arms for k in
                                      ("wrong_source", "repeat", "warmup", "order_disagreement")),
        "contained": not any(v for a in arms for k, v in a["audit"].items() if k != "turns"),
        "protected_intake": not prior["transfer"]["arms"]["repair"]["intake"]["false_storage"],
        "supplier_switch": ["en506", "switch"] not in experiments["same_word"]["arms"]["repair"]["remaining"],
        # The two en103 paths were clean in Clause. Require the complete set of
        # Clause successes, not just another pair of compensating gains.
        "earlier_successes": all(v["lost"] == 0 and not v.get("clean_losses") for v in earlier),
        "earlier_exposure": not any(v["new_exposures"] for v in earlier),
        "literal_traces": all(v["rows_digest"] == first.prior.ARCHIVED_TRANSFER and v["repeatable"]
                              for v in saved.values()),
        "repeatable": all(v["repeatable"] for d in (panels | old).values() for v in d["arms"].values()),
    }
    return dict(engines=PINS, fixtures={p: v[1] for p, v in word.experiment.INVENTORIES.items()},
                panels={k: {"repair": v["arms"]["repair"], "paired": v["paired"]} for k, v in prior.items()},
                previous={k: v["versus_clause"]["repair"] for k, v in old.items()},
                protected={k: v["arms"]["repair"] for k, v in old.items()}, **experiments,
                literal=saved, checks=checks, repair_pass=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["repair_pass"] else 1)


if __name__ == "__main__":
    main()
