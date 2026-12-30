#!/usr/bin/env python3
"""Compare exact, two-order conversation paths and protected regressions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_cue_retention as experiment
import score_cue_competition as previous
from benchmark_unconscious_cue_dynamics import digest

SEEDS = experiment.bench.SEEDS
REPLAY = "cc9c02ebba056ed743f57132f98cd4ab294d16f676e46987019513657d5541b5"
FACTORIAL = Path(__file__).resolve().parents[2] / "docs/benchmarks/unconscious-cue-competition.metrics.json"


def read(path):
    return json.loads(path.read_bytes())


def protected(directory):
    reference = read(FACTORIAL)
    reports = {}
    for split in ("context", "fresh"):
        fixture, plan = previous.plan_for(split)
        traces, residents = {}, {}
        for seed in SEEDS:
            record = read(directory / split / f"retention.{seed}.json")
            previous.validate(record, "retention", seed, fixture, plan, fingerprints=experiment.RECHECK)
            traces[seed] = digest(record["orders"])
            residents[seed] = digest(record["resident"])
            if seed == SEEDS[0]:
                primary = record
        rows = previous.aligned(primary)
        prior = reference[split]["arms"]["combined"]
        reports[split] = dict(
            robust=previous.order.robust(rows), order_digests=traces, resident_digests=residents,
            audit=previous.audit(primary), all_observations_preserved=traces == prior["order_digests"],
            repeatable=len(set(traces.values())) == len(set(residents.values())) == 1,
        )
        if split == "fresh":
            reports[split]["residence"] = previous.residence(primary, rows)
    saved = previous.order.prior.saved_results(directory / "saved", fingerprints={"retention": REPLAY})["retention"]
    reports["saved"] = dict(repeatable=saved["repeatable"], first=saved["first"]["delivered"],
                            rows_digest=saved["rows_digest"], quoted=len(saved["recovered"]),
                            all_observations_preserved=saved["rows_digest"] == previous.ARCHIVED_TRANSFER)
    return reports


def validate(record, arm, seed, split, *, pins=experiment.PINS):
    fixture, data = experiment.load(split)
    capture = record[split]
    if (record["complete"] is not True or digest(record["runtime"]) != pins[arm]
            or record["hash_seed"] != seed or capture["fixture"] != fixture
            or type(record["blocked_requests"]) is not int or record["blocked_requests"] != 0
            or set(capture["orders"]) != set(experiment.ORDERS)):
        raise ValueError(f"Incomplete or unpinned {arm} run")
    plan = [experiment.metadata(s, *probe) for s in data["scenes"] for probe in experiment.probes(s, data, split)]
    return validate_orders(capture, plan)


def validate_orders(capture, plan):
    if set(capture["orders"]) != set(experiment.ORDERS):
        raise ValueError("Missing or unexpected order")
    for rows in capture["orders"].values():
        for row, fields in zip(rows, plan, strict=True):
            if (any(row[k] != v for k, v in fields.items()) or type(row["warmup"]) is not int
                    or row["warmup"] not in (0, 1) or len(row["turns"]) != len(row["expected"]) + 1
                    or any(type(row[k]) is not bool for k in ("qa", "latent"))):
                raise ValueError("Invalid history coverage or timing")
            for step, t in enumerate(row["turns"], 1):
                previous.order.prior.check_turn(t, True)
                if (type(t["fifth"]) is not bool or
                        (t["fifth"] and (t["delivered"] != ["new"] or step <= 5 or not row["qa"] or not row["latent"]))):
                    raise ValueError("Invalid detour attribution")
    return list(zip(*(capture["orders"][k] for k in experiment.ORDERS), strict=True))


def turns(pair):
    for row in pair:
        yield from zip([*row["expected"], None], row["turns"], strict=True)


def correct(wanted, actual):
    if wanted == "detour":
        return actual["fifth"] and actual["delivered"] == ["new"]
    return actual["delivered"] == ([wanted] if wanted else [])


def unwanted(pair):
    return {i for i, (w, t) in enumerate(turns(pair)) if t["delivered"] and not correct(w, t)}


def clean(pair):
    return not any(r["warmup"] for r in pair) and all(correct(w, t) for w, t in turns(pair))


def summarize(pairs):
    return dict(
        cases=len(pairs), clean=sum(map(clean, pairs)), qa=sum(all(r["qa"] for r in p) for p in pairs),
        latent=sum(all(r["latent"] for r in p) for p in pairs),
        early=sum(any(not w and t["delivered"] for r in p for w, t in
                      zip(r["expected"][:-1], r["turns"][:-2], strict=True)) for p in pairs),
        repeat=sum(any(r["turns"][-1]["delivered"] for r in p) for p in pairs),
        wrong=sum(bool(unwanted(p)) for p in pairs),
        missing=sum(any(w and not t["delivered"] for w, t in turns(p)) for p in pairs),
        warmup=sum(any(r["warmup"] for r in p) for p in pairs),
        order_disagreement=sum(any((t["delivered"], t["fifth"]) != (u["delivered"], u["fifth"])
                                   for t, u in zip(a["turns"], b["turns"], strict=True)) for a, b in pairs),
    )


def compare(left, right):
    matched = list(zip(left, right, strict=True))
    for a, b in matched:
        if any(a[0][k] != b[0][k] for k in ("scene", "probe", "expected")):
            raise ValueError("Unpaired conditions")
    return dict(gained=sum(not clean(a) and clean(b) for a, b in matched),
                lost=sum(clean(a) and not clean(b) for a, b in matched),
                new_unwanted=sum(bool(unwanted(b) - unwanted(a)) for a, b in matched))


def audit(pairs):
    entries = [item for pair in pairs for item in turns(pair)]
    return dict(turns=len(entries),
                unexpected_markers=sum(bool((set(t["left"]) | set(t["consult"])) - {w}) for w, t in entries),
                disagreement=sum(not (t["emerged"] == t["routed"] == t["delivered"]) for _, t in entries),
                intent_not_first=sum(not t["intent_first"] for _, t in entries),
                **{k: sum(t[k] for _, t in entries) for k in ("draft_exposed", "leak", "reply_changed")})


def study(directory, split):
    arms, primary = {}, {}
    for arm in experiment.PINS:
        digests = {}
        for seed in SEEDS:
            record = read(directory / "returns" / f"{arm}.{seed}.json")
            pairs = validate(record, arm, seed, split)
            digests[seed] = digest(record[split]["orders"])
            if seed == SEEDS[0]:
                primary[arm] = pairs
        rows = primary[arm]
        by_probe = {k: summarize([p for p in rows if p[0]["probe"] == k])
                    for k in sorted({p[0]["probe"] for p in rows})}
        arms[arm] = dict(summary=summarize(rows), audit=audit(rows), by_probe=by_probe, order_digests=digests,
                         repeatable=len(set(digests.values())) == 1)
    changes = {a: compare(primary[a], primary["retention"]) for a in ("context", "combined")}
    return dict(arms=arms, versus=changes)


def score(directory):
    regression = protected(directory)
    prior = study(directory, "exploratory")
    new = study(directory, "retention")
    arms = new["arms"]
    candidate = arms["retention"]
    checks = {
        "protected": all(r["all_observations_preserved"] and r["repeatable"] for r in regression.values()),
        "reproducible": all(v["repeatable"] for d in (prior, new) for v in d["arms"].values()),
        "main_gain": candidate["by_probe"]["main"]["clean"] > arms["context"]["by_probe"]["main"]["clean"],
        "aside_gain": candidate["by_probe"]["aside"]["clean"] > arms["combined"]["by_probe"]["aside"]["clean"],
        "no_losses": all(not v["lost"] and not v["new_unwanted"] for v in new["versus"].values()),
        "protected_sources": not any(candidate["summary"][k] for k in
                                     ("warmup", "wrong", "early", "repeat", "order_disagreement")),
        "contained": not any(v for k, v in candidate["audit"].items() if k != "turns"),
    }
    return dict(engines=experiment.PINS, fixture=experiment.SHA256, protected=regression, exploratory=prior,
                retention=new, checks=checks, retention_pass=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["retention_pass"] else 1)


if __name__ == "__main__":
    main()
