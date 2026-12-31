#!/usr/bin/env python3
"""Separate conditional gains from restored admission. Never score a missing run as silence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_role_admission as experiment
import score_cue_roles as first
from benchmark_unconscious_cue_dynamics import digest

grade = first.path
cases = experiment.cases
PINS = experiment.PINS
LITERAL = {"bound": first.LITERAL["bound"], "intake": "c46c7d6fbfdbf92d2827cd35f77cd173648011155930291b1cb2234aeb208f2d",
           "clause": "c46c7d6fbfdbf92d2827cd35f77cd173648011155930291b1cb2234aeb208f2d"}


def admissions(plan, rows):
    pairs, missed, unwanted, different = set(), [], [], []
    for p, r in zip(plan, rows, strict=True):
        if r["id"] != p["id"]:
            raise ValueError("Unpaired intake record")
        ok = True
        for key in ("description", "control"):
            desc = key == "description"
            disposition = "neutral" if desc else p["disposition"]
            obs = r[key]
            if (type(obs["stored"]) is not bool
                    or obs["disposition"] not in {"neutral", "ambiguous", "continue", "withdraw"}):
                raise ValueError("Invalid intake observation")
            if obs["stored"] != desc:
                (missed if desc else unwanted).append(p["id"])
                ok = False
            if obs["disposition"] != disposition:
                different.append([p["id"], key, obs["disposition"]])
                ok = False
        if ok:
            pairs.add(p["id"])
    return dict(pairs=len(plan), correct=len(pairs), missed=missed, false_storage=unwanted,
                wrong_disposition=different), pairs


def compare(before, after):
    def index(rows):
        return {(r[0]["scene"], r[0]["probe"]): r for r in rows}

    a, b = index(before), index(after)
    shared = sorted(a.keys() & b.keys())
    left, right = [a[k] for k in shared], [b[k] for k in shared]
    additions = [b[k] for k in sorted(b.keys() - a.keys())]
    return dict(common=len(shared), dropped=len(a)-len(shared), new_paths=len(additions),
                new_clean=sum(map(grade.clean, additions)), new_path_exposures=len(first.unexpected(additions)),
                common_exposures=len(first.unexpected(right) - first.unexpected(left)),
                **first.compare(left, right))


def study(directory, split, *, pins=PINS, edges=(("bound", "intake"), ("intake", "clause"), ("bound", "clause"))):
    transfer = split == "transfer"
    fixture = experiment if transfer else cases
    data = fixture.load()
    plan = [experiment.bench.retention.metadata(s, *probe)
            for s in data["scenes"] for probe in cases.probes(s, data)]
    arms, pairs, correct = {}, {}, {}
    for arm in pins:
        observations = {}
        for seed in first.SEEDS:
            record = grade.read(directory / split / f"{arm}.{seed}.json")
            rows = first.validate(record, arm, seed, plan, pins=pins, arms=pins, fixture=fixture.SHA256)
            observations[seed] = digest([record["orders"], record["refused"], record.get("pairs")])
            if seed == first.SEEDS[0]:
                primary = record
                pairs[arm] = rows
        rows = pairs[arm]
        arms[arm] = dict(
            refused=primary["refused"][experiment.bench.retention.ORDERS[0]], assigned=len(plan),
            summary=first.summarize(rows), audit=first.audit(rows), reversal=first.contrast(rows),
            by_language={l: first.summarize([p for p in rows if p[0]["language"] == l]) for l in ("en", "ja")},
            observations=observations, repeatable=len(set(observations.values())) == 1,
            remaining=[[p[0]["scene"], p[0]["probe"]] for p in rows if not grade.clean(p)],
        )
        if transfer:
            panel = primary["pairs"]
            summary, correct[arm] = admissions(data["pairs"], panel)
            by_lang = {}
            for language in ("en", "ja"):
                matched = [(p, r) for p, r in zip(data["pairs"], panel, strict=True) if p["language"] == language]
                by_lang[language], _ = admissions(*zip(*matched))
            arms[arm].update(intake=summary, by_language_intake=by_lang)
    changes = {}
    for a, b in edges:
        changes[a + "_to_" + b] = delta = compare(pairs[a], pairs[b])
        if transfer:
            delta.update(pairs_gained=sorted(correct[b] - correct[a]), pairs_lost=sorted(correct[a] - correct[b]))
    return dict(arms=arms, paired=changes)


def regressions(directory, *, engines=PINS, literal=LITERAL, compare_to="bound"):
    reference = grade.read(first.ARCHIVE)
    pins = {"baseline": first.PINS["baseline"], **engines}
    old = {split: first.regression(directory, split, reference, pins=pins, reference=compare_to)
           for split in ("context", "fresh", "exploratory", "retention")}
    raw = first.prior.order.prior.saved_results(directory / "saved", fingerprints=literal)
    saved = {k: dict(first=r["first"]["delivered"], quoted=len(r["recovered"]),
                     repeatable=r["repeatable"], rows_digest=r["rows_digest"]) for k, r in raw.items()}
    return old, saved


def score(directory):
    # The previous coverage failure is permanent even when an adaptation
    # now admits the refused scene. Revalidate each original observation.
    if first.score(directory) != grade.read(first.ARCHIVE.with_name("unconscious-cue-roles.metrics.json")):
        raise ValueError("First challenge changed")
    old, saved = regressions(directory)
    prior = study(directory, "roles")
    fresh = study(directory, "transfer")
    contrasts = [r["paired"][edge] for r in (prior, fresh) for edge in ("bound_to_clause", "intake_to_clause")]
    candidates = [s["arms"]["clause"] for s in (prior, fresh)]
    previous = [d["versus_bound"]["clause"] for d in old.values()]
    base, final = (fresh["arms"][k] for k in ("bound", "clause"))
    checks = {
        "final_coverage": all(s["summary"]["cases"] == s["assigned"] for s in candidates),
        "more_clean_transfer": final["summary"]["clean"] > base["summary"]["clean"],
        "more_correct_pairs": final["intake"]["correct"] > base["intake"]["correct"],
        "no_lost_pairs": all(not r.get("pairs_lost") for r in contrasts),
        "control_storage": not final["intake"]["false_storage"],
        "no_lost_common": not any(r["dropped"] or r["lost"] for r in contrasts),
        "no_new_exposures": not any(r["new_path_exposures"] or r["common_exposures"] or r["new_unwanted"]
                                    for r in contrasts),
        "no_wrong_or_repeat": not any(r["summary"][k] for r in candidates for k in
                                       ("wrong_source", "repeat", "warmup", "order_disagreement")),
        "contained": not any(v for r in candidates for k, v in r["audit"].items() if k != "turns"),
        "earlier_successes": all(r["lost"] == 0 and not r.get("clean_losses") for r in previous),
        "earlier_exposure": all(r["new_exposures"] == 0 for r in previous),
        "literal_traces": all(v["rows_digest"] == first.prior.ARCHIVED_TRANSFER and v["repeatable"]
                              for v in saved.values()),
        "reproducible": all(r["repeatable"] for d in [prior, fresh, *old.values()] for r in d["arms"].values()),
    }
    return dict(fixture=experiment.SHA256, engines=PINS, adaptive=prior, transfer=fresh, protected=old,
                literal=saved, checks=checks, second_pass=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["second_pass"] else 1)


if __name__ == "__main__":
    main()
