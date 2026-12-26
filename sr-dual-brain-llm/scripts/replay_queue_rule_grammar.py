#!/usr/bin/env python3
"""Replay only the extra grammar on audited historical queue calls.

The same archives informed the wording extension. This diagnostic can
estimate eligibility and omissions, not independent generalization.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import replay_queue_field_reconciliation as history
from benchmark_critic_reviewer_only import ROOT
from benchmark_event_queue_check import FINAL
from benchmark_queue_matched import QueueReconciliationTrial, next_revision_input
from critic_e2e_score import grade
from offline_provider_guard import forbid_provider_network
from queue_replication_score import read_audited_journal
from queue_rule_arms import ComposedRules


def project(case, raw, trial):
    output, reason, _, needed = history.project(case, raw, trial_type=trial)
    calls = None if needed is None else 2 + sum(needed.values())
    solo = None
    if calls is not None and len(raw["revisions"]) >= calls - 1:
        current = raw["stages"]["draft"]
        for revision in raw["revisions"][:calls - 1]:
            current = next_revision_input(current, revision)
        solo = grade(case["expected"], current)["grade"]
    return {"grade": grade(case["expected"], output)["grade"] if output else None,
            "solo": solo, "calls": calls, "reason": reason, "downstream": needed}


def _outcomes(rows, arm):
    return {"exact": sum(r[arm]["grade"] == "exact" for r in rows),
            "repaired": sum(r["draft"] == "semantic_wrong" and r[arm]["grade"] == "exact" for r in rows),
            "damaged": sum(r["draft"] == "exact" and r[arm]["grade"] != "exact" for r in rows),
            "solo": dict(Counter(r[arm]["solo"] or "unobserved" for r in rows)),
            "calls": sum(r[arm]["calls"] for r in rows),
            "downstream": {k: sum(r[arm]["downstream"][k] for r in rows) for k in ("verifier", FINAL)}}


def summarize(rows):
    comparable = [r for r in rows if r["reference"]["grade"] and r["grammar"]["grade"]]
    with_solo = [r for r in comparable if r["reference"]["solo"] and r["grammar"]["solo"]]
    return {"including_both_solo_prefixes": {"draws": len(with_solo),
                                             "reference": _outcomes(with_solo, "reference"),
                                             "grammar": _outcomes(with_solo, "grammar")},
            "draws": len(rows), "unique_cases": len({r["id"] for r in rows}),
            "comparable": len(comparable), "comparable_cases": len({r["id"] for r in comparable}),
            "drafts": dict(Counter(r["draft"] for r in comparable)),
            "reference": _outcomes(comparable, "reference"), "grammar": _outcomes(comparable, "grammar"),
            "wins": [r["key"] for r in comparable
                     if r["reference"]["grade"] != "exact" and r["grammar"]["grade"] == "exact"],
            "losses": [r["key"] for r in comparable
                       if r["reference"]["grade"] == "exact" and r["grammar"]["grade"] != "exact"],
            "shortcuts": [r["key"] for r in comparable if r["reference"]["calls"] > r["grammar"]["calls"]],
            "unobserved": {arm: [r["key"] for r in rows if r[arm]["grade"] is None]
                           for arm in ("reference", "grammar")}}


def replay(replication, retention, verifier):
    previous = history.replay(replication, retention, verifier)
    published = ROOT.parent / "docs/benchmarks/queue-field-reconciliation-2026-12-04.metrics.json"
    if previous != json.loads(published.read_bytes()):
        raise ValueError("Reference archive no longer matches the original field reconciliation report")
    sources = (
        (history.load_replication, [replication / f"round-{i}" for i in (1, 2, 3)]),
        (history.load_retention, [retention]),
        (history.load_verifier, [verifier / f"panel-{i}" for i in (1, 2)]),
    )
    ids, rows = set(), []
    for cohort, (loader, directories) in zip(previous["cohorts"], sources, strict=True):
        indexed = {c["id"]: c for c in loader()[0]}
        original = {(r["draw"], r["case_id"]): r for r in cohort["rows"]}
        for number, (directory, manifest) in enumerate(zip(directories, cohort["journals"], strict=True), 1):
            journal = read_audited_journal(directory, manifest["sha256"], ids)
            for raw in journal["rows"]:
                case = indexed[raw["case_id"]]
                prior = original[number, case["id"]]
                ref = project(case, raw, QueueReconciliationTrial)
                if (ref["grade"] != (prior["candidate"] or {}).get("grade")
                        or ref["downstream"] != prior["new_downstream"]):
                    raise ValueError("Historical replay mismatch")
                rows.append({"key": f"{case['id']}/{number}", "id": case["id"],
                             "draft": prior["draft"]["grade"], "reference": ref,
                             "grammar": project(case, raw, ComposedRules)})
    return {"kind": "development_replay", "new_calls": 0, "native_response_ids": len(ids),
            "summary": summarize(rows),
            "changed_or_missing": [r for r in rows if r["reference"] != r["grammar"]
                                   or r["reference"]["grade"] is None]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replication", "retention", "verifier"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with forbid_provider_network():
        result = replay(args.replication, args.retention, args.verifier)
    print(json.dumps(result, indent=2))
