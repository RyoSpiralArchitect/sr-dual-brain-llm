#!/usr/bin/env python3
"""Compare role inhibition and owner selection without discarding failed paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_same_word as experiment
import score_role_admission as previous
from benchmark_unconscious_cue_dynamics import digest

grade, first = previous.grade, previous.first
PINS = experiment.PINS
LITERAL = {"clause": previous.LITERAL["clause"],
           "inhibit": "7281e62c8d0942f7ada4c607c1ce356ab08f7a39ea618fd2c127f50beabcd542",
           "owner": "a802a26e24b17315f558e730de5c90ecb3d0aa7a8a28b84fc4972bb8cf2b293c"}
EDGES = (("clause", "inhibit"), ("inhibit", "owner"), ("clause", "owner"))
NEGATIVES = ("verb_absent", "verb_resident", "verb_arrives")


def validate(record, arm, seed, plan, *, pins=PINS, fixture=experiment.SHA256):
    orders = experiment.bench.retention.ORDERS
    if (record["complete"] is not True or record["fixture"] != fixture
            or record["hash_seed"] != seed or digest(record["runtime"]) != pins[arm]
            or type(record["blocked_requests"]) is not int or record["blocked_requests"] != 0
            or set(record["refused"]) != set(orders)):
        raise ValueError("Unpinned or incomplete word study")
    a, b = [record["refused"][k] for k in orders]
    labels = [[p["scene"], p["probe"]] for p in plan]
    if a != b or a != [k for k in labels if k in a] or len(a) == len(plan):
        raise ValueError("Unpaired source coverage")
    pairs = grade.validate_orders(record, [p for k, p in zip(labels, plan, strict=True) if k not in a])
    for pair in pairs:
        for r in pair:
            obs = r["sixth"]
            owners = obs["owners"]
            if (type(obs["ready"]) is not bool or type(obs["shared"]) is not int or obs["shared"] < 0
                    or bool(owners) != bool(obs["shared"]) or owners != sorted(owners)
                    or set(owners) - {"target", "foil", "fifth", "other"}
                    or ("fifth" in owners and not r["latent"])
                    or (obs["ready"] and r["turns"][4]["cue"]["level"] < 3)):
                raise ValueError("Inconsistent participants at turn six")
    return pairs


def summarize(rows):
    live = [p for p in rows if all(r["sixth"]["ready"] and r["sixth"]["shared"] == 1
                                  and "target" in r["sixth"]["owners"] and len(r["sixth"]["owners"]) == 2
                                  for r in p)]
    return dict(first.summarize(rows), two_owners=len(live), two_clean=sum(map(grade.clean, live)))


def primary(directory, *, panel="same_word", pins=PINS, edges=EDGES, schedule=experiment.schedules,
            inventory=None, describe=summarize):
    checksum, data = inventory or (experiment.INVENTORIES[panel][1], experiment.load(panel))
    plan = [experiment.bench.retention.metadata(s, name, questions, gold)
            for s in data["scenes"] for name, _, _, questions, gold in schedule(s, data)]
    arms, reports = {}, {}
    for arm in pins:
        observations = {}
        for seed in first.SEEDS:
            record = grade.read(directory / panel / f"{arm}.{seed}.json")
            pairs = validate(record, arm, seed, plan, pins=pins, fixture=checksum)
            observations[seed] = digest([record["orders"], record["refused"]])
            if seed == first.SEEDS[0]:
                arms[arm] = pairs
                refused = record["refused"][experiment.bench.retention.ORDERS[0]]
        rows = arms[arm]
        by_probe = {}
        for name in sorted({p["probe"] for p in plan}):
            group = [p for p in rows if p[0]["probe"] == name]
            stats = describe(group)
            by_probe[name] = {k: stats[k] for k in
                              ("cases", "clean", "early", "wrong", "missing", "two_owners", "two_clean")}
        reports[arm] = dict(
            refused=refused, assigned=len(plan), summary=describe(rows), audit=first.audit(rows),
            by_language={l: describe([p for p in rows if p[0]["language"] == l]) for l in ("en", "ja")},
            by_probe=by_probe, observations=observations, repeatable=len(set(observations.values())) == 1,
            remaining=[[p[0]["scene"], p[0]["probe"]] for p in rows if not grade.clean(p)])
    return dict(arms=reports, paired={a + "_to_" + b: previous.compare(arms[a], arms[b]) for a, b in edges})


def score(directory):
    if previous.score(directory) != grade.read(first.ARCHIVE.with_name("unconscious-cue-roles-admission.metrics.json")):
        raise ValueError("Earlier panels changed")
    old, saved = previous.regressions(directory, engines=PINS, literal=LITERAL, compare_to="clause")
    prior = {split: previous.study(directory, split, pins=PINS, edges=EDGES) for split in ("roles", "transfer")}
    word = primary(directory)
    base, inhibited, owner = (word["arms"][k] for k in PINS)
    earlier = [d["versus_clause"]["owner"] for d in old.values()]
    changes = [r["paired"]["clause_to_owner"] for r in [word, *prior.values()]]

    def count(arm, probes, key):
        return sum(arm["by_probe"][p][key] for p in probes)

    shared = ("resident", "arrives", "both")
    checks = {
        "complete_deposits": all(not v["refused"] for d in (word, *prior.values()) for v in d["arms"].values()),
        "gains_en_and_ja": all(owner["by_language"][l]["clean"] > base["by_language"][l]["clean"]
                               for l in ("en", "ja")),
        "verb_conflicts": count(owner, NEGATIVES, "wrong") < count(base, NEGATIVES, "wrong"),
        "shared_role_gain": count(owner, shared, "two_clean") > count(inhibited, shared, "two_clean"),
        "no_lost_paths": not any(v["lost"] or v["dropped"] or v.get("pairs_lost") for v in changes),
        "no_new_exposures": not any(v["new_unwanted"] or v["new_path_exposures"] or v["common_exposures"]
                                    for v in changes),
        "no_wrong_or_repeat": not any(owner["summary"][k] for k in
                                      ("wrong_source", "repeat", "warmup", "order_disagreement")),
        "contained": not any(v for k, v in owner["audit"].items() if k != "turns"),
        "protected_intake": prior["transfer"]["arms"]["clause"]["intake"] == prior["transfer"]["arms"]["owner"]["intake"],
        "earlier_successes": all(v["lost"] == 0 and not v.get("clean_losses") for v in earlier),
        "earlier_exposure": not any(v["new_exposures"] for v in earlier),
        "literal_traces": all(v["rows_digest"] == first.prior.ARCHIVED_TRANSFER and v["repeatable"]
                              for v in saved.values()),
        "repeatable": all(v["repeatable"] for d in [word, *prior.values(), *old.values()] for v in d["arms"].values()),
    }
    # Keep compact regression deltas. Earlier panels retain the full inventories.
    return dict(fixture=experiment.SHA256, engines=PINS, word=word,
                panels={k: v["paired"] for k, v in prior.items()},
                previous={k: v["versus_clause"] for k, v in old.items()},
                observations={k: {arm: r.get("observations", r.get("order_digests")) for arm, r in v["arms"].items()}
                              for k, v in (prior | old).items()},
                literal=saved, checks=checks, word_pass=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["word_pass"] else 1)


if __name__ == "__main__":
    main()
