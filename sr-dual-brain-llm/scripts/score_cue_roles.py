#!/usr/bin/env python3
"""Grade all scheduled roles and protected paths, jointly across both orders."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_cue_roles as experiment
import cue_role_cases as cases
import score_cue_retention as path
from benchmark_unconscious_cue_dynamics import digest

prior = path.previous
PINS = experiment.PINS
SEEDS = path.SEEDS
LITERAL = {"baseline": path.REPLAY, "bound": "e5e26aa4a580aac7643485b5d9f1da43985347dd83e8bdb1141342d74875c1dc"}
ARCHIVE = Path(__file__).resolve().parents[2] / "docs/benchmarks/unconscious-cue-retention.metrics.json"


def validate(record, arm, seed, plan, *, pins=PINS, arms=experiment.ARMS, fixture=cases.SHA256):
    shortcut = arm == "shortcut"
    if (arm not in arms or record["arm"] != arm or record["shortcut"] is not shortcut
            or record["fixture"] != fixture or record["hash_seed"] != seed
            or record["complete"] is not True or digest(record["runtime"]) != pins["bound" if shortcut else arm]
            or type(record["blocked_requests"]) is not int or record["blocked_requests"] != 0):
        raise ValueError("Unpinned or incomplete role run")
    if set(record["refused"]) != set(path.experiment.ORDERS):
        raise ValueError("Incomplete coverage log")
    a, b = [record["refused"][key] for key in path.experiment.ORDERS]
    scenes = dict.fromkeys(p["scene"] for p in plan)
    if a != b or a != [s for s in scenes if s in a] or len(a) == len(scenes):
        raise ValueError("Unpaired or invalid deposit refusals")
    pairs = path.validate_orders(record, [p for p in plan if p["scene"] not in a])
    for pair in pairs:
        for row in pair:
            seen = row["sixth"]
            if (set(seen) != {"pending", "distinct", "isolated", "fresh"}
                    or any(type(v) is not bool for v in seen.values())
                    or (seen["fresh"] and not seen["pending"])
                    or (seen["isolated"] and not seen["distinct"])
                    or (seen["distinct"] and not row["latent"])
                    or (seen["pending"] and row["turns"][4]["cue"]["level"] < 3)):
                raise ValueError("Inconsistent pre-question observation")
    return pairs


def summarize(rows):
    # A two-return path counts once as a path. Separately count scheduled
    # returns, including a successful fifth QA even if the main turn failed.
    keys = [p for p in rows if any(p[0]["expected"])]
    controls = [p for p in rows if not any(p[0]["expected"])]
    wanted, correct = Counter(), Counter()
    for pair in keys:
        for i, role in enumerate(pair[0]["expected"]):
            if role:
                wanted[role] += 1
                correct[role] += all(path.correct(role, row["turns"][i]) for row in pair)
    return dict(path.summarize(rows), positives=len(keys), negatives=len(controls),
                unwanted=sum(bool(path.unwanted(p)) for p in controls),
                wrong_source=sum(any(w and t["delivered"] and not path.correct(w, t)
                                     for w, t in path.turns(p)) for p in keys),
                scheduled=dict(wanted), correct=dict(correct))


def live(pair):
    return all(all(r["sixth"].values()) for r in pair)


def audit(rows):
    entries = [item for p in rows for item in path.turns(p)]
    return dict(path.audit(rows), left=sum(bool(t["left"]) for _, t in entries),
                mismatched_consult=sum(t["consult"] != sorted(set(t["delivered"]) & {"target", "foil"})
                                       for _, t in entries))


def contrast(rows):
    by_key = {(a["scene"], a["probe"]): (a, b) for a, b in rows}
    pairs = [(by_key[s, probe], by_key[s, inverse]) for s in {k[0] for k in by_key}
             for probe, inverse in (("category", "reversed"), ("referent", "reversed_referent"))]
    return dict(pairs=len(pairs), both_clean=sum(path.clean(a) and path.clean(b) for a, b in pairs),
                both_live=sum(live(a) and live(b) for a, b in pairs),
                both_clean_live=sum(live(a) and live(b) and path.clean(a) and path.clean(b) for a, b in pairs))


def compare(before, after):
    changes = path.compare(before, after)
    delta = Counter()
    for a, b in zip(before, after, strict=True):
        delta[a[0]["scene"]] += int(path.clean(b)) - int(path.clean(a))
    return dict(changes, scenes_up=sum(v > 0 for v in delta.values()),
                scenes_down=sum(v < 0 for v in delta.values()))


def interrupted_prefix(directory, arm, complete):
    initial = path.read(directory / "interrupted" / f"{arm}.0.json")
    first = path.experiment.ORDERS[0]
    prefix = initial["orders"][first]
    if (initial["complete"] is not False or set(initial["orders"]) != {first}
            or len(prefix) != 340 or prefix[-1]["scene"] != "ja301"
            or prefix != complete["orders"][first][:len(prefix)]
            or any(initial[k] != complete[k] for k in
                   ("hash_seed", "arm", "shortcut", "runtime", "fixture", "blocked_requests"))):
        raise ValueError("Incomplete runs differ from the observed prefix")
    return digest(initial)


def primary(directory):
    data = cases.load()
    plan = [experiment.retention.metadata(s, *probe) for s in data["scenes"] for probe in cases.probes(s, data)]
    focus = {s["id"]: s["focus"] for s in data["scenes"]}
    reports, arms, coverage = {}, {}, None
    for arm in experiment.ARMS:
        observations = {}
        for seed in SEEDS:
            record = path.read(directory / "roles" / f"{arm}.{seed}.json")
            pairs = validate(record, arm, seed, plan)
            if coverage is not None and coverage != record["refused"]:
                raise ValueError("Different coverage among conditions")
            coverage = record["refused"]
            observations[seed] = digest(record["orders"])
            if seed == SEEDS[0]:
                arms[arm] = pairs
                first_digest = interrupted_prefix(directory, arm, record)
        rows = arms[arm]
        collision = [p for p in rows if p[0]["probe"] in cases.COLLISIONS]
        probes = {}
        for name in sorted({p[0]["probe"] for p in rows}):
            group = [p for p in rows if p[0]["probe"] == name]
            probes[name] = dict(clean=sum(map(path.clean, group)), missing=summarize(group)["missing"],
                                unexpected=sum(bool(path.unwanted(p)) for p in group),
                                live_at_six=sum(map(live, group)))
        reports[arm] = dict(
            summary=summarize(rows), audit=audit(rows), by_probe=probes, reversal=contrast(rows),
            interrupted_digest=first_digest,
            by_language={v: summarize([p for p in rows if p[0]["language"] == v]) for v in ("en", "ja")},
            by_focus={v: summarize([p for p in rows if focus[p[0]["scene"]] == v]) for v in sorted(set(focus.values()))},
            assigned=len(collision), live_at_six=summarize([p for p in collision if live(p)]),
            order_digests=observations, repeatable=len(set(observations.values())) == 1,
        )
    edges = [("baseline", "grammar"), ("grammar", "bound"), ("baseline", "bound"),
             ("baseline", "shortcut"), ("shortcut", "bound")]
    deltas = {a + "_to_" + b: compare(arms[a], arms[b]) for a, b in edges}
    refused = coverage[path.experiment.ORDERS[0]]
    return dict(arms=reports, paired=deltas, coverage=dict(assigned=len(plan), refused=refused,
                observed=len(rows), unavailable=len(plan)-len(rows), first_prefix=340))


def unexpected(rows):
    """Match individual off-schedule events, even when total counts tie."""
    events = set()
    for i, pair in enumerate(rows):
        for j, r in enumerate(pair):
            if "first" in r:
                targets = [[]] * len(r["history"]) + [r["expected"], []]
                turns = [*r["history"], r["first"], r["repeat"]]
            else:
                targets = [[k] if k else [] for k in r["expected"]] + [[]]
                turns = r["turns"]
            for t, (wanted, turn) in enumerate(zip(targets, turns, strict=True)):
                if wanted == ["detour"] and turn["fifth"]:
                    wanted = ["new"]
                for key in ("delivered", "left", "consult"):
                    for role in set(turn[key]) - set(wanted):
                        events.add((i, j, t, key, role))
                for flag in ("draft_exposed", "leak", "reply_changed"):
                    if turn[flag]:
                        events.add((i, j, t, flag))
    return events


def regression(directory, split, archive, *, pins=PINS, reference="baseline"):
    decisions = split in {"context", "fresh"}
    folder = split if decisions else "returns"
    if decisions:
        fixture, plan = prior.plan_for(split)
    results, arms = {}, {}
    for arm in pins:
        observations, cache = {}, {}
        for seed in SEEDS:
            record = path.read(directory / folder / f"{arm}.{seed}.json")
            if decisions:
                prior.validate(record, arm, seed, fixture, plan, fingerprints=pins)
                pairs = prior.aligned(record)
                observations[seed] = digest(record["orders"])
                cache[seed] = digest(record["resident"])
            else:
                pairs = path.validate(record, arm, seed, split, pins=pins)
                observations[seed] = digest(record[split]["orders"])
            if seed == SEEDS[0]:
                arms[arm] = pairs
                audit_log = prior.audit(record) if decisions else audit(pairs)
        rows = arms[arm]
        summary = prior.order.robust(rows) if decisions else path.summarize(rows)
        metrics = dict(summary=summary, audit=audit_log, order_digests=observations,
                       repeatable=len(set(observations.values())) == 1 and len(set(cache.values())) <= 1)
        if decisions:
            metrics["resident_digests"] = cache
        if split == "fresh":
            metrics["lexical"] = prior.order.robust([p for p in rows if p[0]["probe"] == "polysemy"])
        results[arm] = metrics
    earlier = archive["protected"][split] if decisions else archive[split]["arms"]["retention"]
    if any(results["baseline"].get(k) != earlier.get(k) for k in ("order_digests", "resident_digests")):
        raise ValueError(f"Different baseline observations for {split}")
    baseline = arms[reference]
    changes = {}
    for arm in pins:
        if arm in {"baseline", reference}:
            continue
        new = arms[arm]
        delta = prior.compare(baseline, new) if decisions else compare(baseline, new)
        changes[arm] = dict(delta, new_exposures=len(unexpected(new) - unexpected(baseline)))
    return {"arms": results, "versus_" + reference: changes}


def score(directory):
    archive = path.read(ARCHIVE)
    old = {split: regression(directory, split, archive)
           for split in ("context", "fresh", "exploratory", "retention")}
    traces = prior.order.prior.saved_results(directory / "saved", fingerprints=LITERAL)
    saved = {k: dict(first=r["first"]["delivered"], quoted=len(r["recovered"]),
                     repeatable=r["repeatable"], rows_digest=r["rows_digest"]) for k, r in traces.items()}
    new = primary(directory)
    base, bound = (new["arms"][k] for k in ("baseline", "bound"))
    delta = new["paired"]["baseline_to_bound"]
    changes = [r["versus_baseline"]["bound"] for r in old.values()]
    checks = {
        "all_deposits": new["coverage"]["unavailable"] == 0,
        "gains_en_and_ja": all(bound["by_language"][l]["clean"] > base["by_language"][l]["clean"]
                               for l in ("en", "ja")),
        "no_lost_paths": delta["lost"] == 0,
        "no_new_unwanted": delta["new_unwanted"] == 0,
        "no_wrong_or_repeat": not any(bound["summary"][k] for k in
                                      ("wrong_source", "repeat", "warmup", "order_disagreement")),
        "contained": not any(v for k, v in bound["audit"].items() if k != "turns"),
        "earlier_successes": all(r["lost"] == 0 and not r.get("clean_losses") for r in changes),
        "earlier_exposure": all(r["new_exposures"] == 0 for r in changes),
        "literal_traces": all(v["rows_digest"] == prior.ARCHIVED_TRANSFER and v["repeatable"]
                              for v in saved.values()),
        "reproducible": all(r["repeatable"] for d in [new, *old.values()] for r in d["arms"].values()),
    }
    return dict(fixture=cases.SHA256, engines=PINS, roles=new, previous=old, literal=saved, checks=checks,
                research_pass=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["research_pass"] else 1)


if __name__ == "__main__":
    main()
