#!/usr/bin/env python3
"""Count lost and restored directions separately from the weak-clue studies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_episode_direction as experiment
import score_role_repair as repair

word, first, previous = repair.word, repair.first, repair.previous
PINS = experiment.PINS
LITERAL = {"repair": repair.LITERAL["repair"],
           "direction": "c7a398658fb993cd39ebf7029f49d2f1acafccdbe12bda2a440d6498020219ae"}


def describe(rows):
    # Direct competition requires two matching records, no pending cue.
    live = [p for p in rows if all(r["sixth"]["shared"] >= 2 and
            r["sixth"]["owners"] == ["foil", "target"] for r in p)]
    return dict(first.summarize(rows), two_owners=len(live), two_clean=sum(map(word.grade.clean, live)))


def evaluate(directory, pins=PINS, literal=LITERAL, before="repair", after="direction"):
    edges = ((before, after),)
    old, saved = previous.regressions(directory, engines=pins, literal=literal, compare_to=before)
    earlier = {k: v["versus_" + before][after] for k, v in old.items()}
    protected = {k: previous.study(directory, k, pins=pins, edges=edges) for k in ("roles", "transfer")}
    for k in word.experiment.INVENTORIES:
        protected[k] = word.primary(directory, panel=k, pins=pins, edges=edges)
    study = word.primary(directory, panel="direction", pins=pins, edges=edges, schedule=experiment.schedules,
                         inventory=(experiment.SHA256, experiment.load()), describe=describe)
    base, result = study["arms"][before], study["arms"][after]
    panels = dict(protected, direction=study)
    changes = {k: v["paired"][before + "_to_" + after] for k, v in panels.items()}
    arms = [p["arms"][after] for p in panels.values()]
    dual = ("forward", "inverse")
    absent = ("absent_a", "absent_b")
    checks = {
        "complete_deposits": all(not v["refused"] for p in panels.values() for v in p["arms"].values()),
        "gains_en_and_ja": all(result["by_language"][l]["clean"] > base["by_language"][l]["clean"]
                               for l in ("en", "ja")),
        "absent_relation": repair.count(result, absent, "wrong") < repair.count(base, absent, "wrong"),
        "two_way_gains": all(result["by_probe"][k]["two_clean"] > base["by_probe"][k]["two_clean"] for k in dual),
        "no_lost_paths": not any(v["lost"] or v["dropped"] or v.get("pairs_lost") for v in changes.values()),
        "no_new_exposures": not any(v["new_unwanted"] or v["new_path_exposures"] or v["common_exposures"]
                                    for v in changes.values()),
        "no_wrong_or_repeat": not any(a["summary"][k] for a in arms for k in
                                      ("wrong_source", "repeat", "warmup", "order_disagreement")),
        "contained": not any(v for a in arms for k, v in a["audit"].items() if k != "turns"),
        "protected_intake": not protected["transfer"]["arms"][after]["intake"]["false_storage"],
        "earlier_successes": all(v["lost"] == 0 and not v.get("clean_losses") for v in earlier.values()),
        "earlier_exposure": not any(v["new_exposures"] for v in earlier.values()),
        "literal_traces": all(v["rows_digest"] == first.prior.ARCHIVED_TRANSFER and v["repeatable"]
                              for v in saved.values()),
        "repeatable": all(v["repeatable"] for d in (panels | old).values() for v in d["arms"].values()),
    }
    return dict(engines=pins, fixture=experiment.SHA256, direction=study, previous=earlier, paired=changes,
                protected={k: v["arms"][after]["summary"] for k, v in (protected | old).items()},
                observations={k: v["arms"][after].get("observations", v["arms"][after].get("order_digests"))
                              for k, v in (protected | old).items()},
                literal=saved, checks=checks, direction_pass=all(checks.values()))


def score(directory):
    archive = first.ARCHIVE.with_name("unconscious-cue-roles-repair.metrics.json")
    if repair.score(directory) != word.grade.read(archive):
        raise ValueError("Earlier repair study changed")
    return evaluate(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["direction_pass"] else 1)


if __name__ == "__main__":
    main()
