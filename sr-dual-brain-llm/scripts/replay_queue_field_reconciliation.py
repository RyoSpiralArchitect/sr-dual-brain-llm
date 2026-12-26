#!/usr/bin/env python3
"""Replay source derivation and per-field reconciliation on archived native runs."""
import argparse
import json
from pathlib import Path

from benchmark_critic_e2e import NEUTRAL
from benchmark_event_queue_check import FINAL, local_answer, summarize
from benchmark_queue_incomplete_retention import score_directory as score_retention
from benchmark_queue_matched import FIELDS, EFFORT, TRIAL_BY_POLICY, QueueReconciliationTrial
from benchmark_queue_verifier_json import score_directory as score_verifier
from coordinated_policy import answer_fields
from coordinated_receipt import validate_revision
from critic_e2e_score import grade
from offline_provider_guard import forbid_provider_network
from queue_coordination import plan_coordination
from queue_incomplete_retention_cases import load_cases as load_retention
from queue_replication_cases import load_cases as load_replication
from queue_replication_score import read_audited_journal, score_root
from queue_verifier_json_cases import load_cases as load_verifier, load_panels


def _downstream(stages):
    return {name: int(bool(stages[name]["admission"])) for name in ("verifier", FINAL)}


def _matching_revision(case, row, notes):
    stages = row["stages"]
    stages_to_check = [stages[FINAL], row.get("previous_regeneration", {}).get("stage")]
    for stage in stages_to_check:
        if stage is None or stage["fatal"] or not stage["admission"]:
            continue
        # The archived policy auditors have already validated each recorded
        # request. This is a second validation against the new counterfactual
        # prompt, so a notes-conditioned answer cannot count as corroboration.
        try:
            validate_revision(stage, FINAL, case["question"], stages["draft"], notes,
                              response_ids=set(), reasoning_effort=EFFORT)
        except ValueError:
            continue
        return stage
    return None


def project(case, row, *, trial_type=QueueReconciliationTrial, reconcile_queue_fields=True):
    stages, question = row["stages"], case["question"]
    draft, critic = stages["draft"], stages["critic"]
    decision = trial_type.candidate_check(question, FIELDS, draft, critic)
    if decision.output is not None:
        return (local_answer(decision), decision.status, decision.mismatched_fields,
                dict.fromkeys(("verifier", FINAL), 0))

    verifier = stages["verifier"]
    original = answer_fields(draft["output"], FIELDS) if draft["output_status"] == "complete" else None
    text = verifier["output"] if verifier["output_status"] == "complete" else None
    if original is not None and (not verifier["admission"] or verifier["fatal"]):
        return None, "missing_matching_verification", (), None
    coordination = plan_coordination(
        question, original, text, row["claims"],
        normalize=trial_type.verifier_normalizer, reconcile_queue_fields=reconcile_queue_fields,
    )
    downstream = {"verifier": int(bool(verifier["admission"])), FINAL: int(not coordination.route.retain)}
    regenerated = None
    if not coordination.route.retain:
        regenerated = _matching_revision(case, row, coordination.notes or NEUTRAL)
        if regenerated is None:
            return None, "missing_matching_regeneration", (), downstream
    terminal, reason, result, status, fields = coordination.deliver(draft, original, regenerated)
    return {"output": result, "output_status": status, "terminal": terminal}, reason, fields, downstream


def _audit(label, directories, cases, scored, identifiers):
    indexed = {c["id"]: c for c in cases}
    rows, journals = [], []
    for draw, (directory, receipt) in enumerate(zip(directories, scored, strict=True), 1):
        digest = receipt["journal_sha256"]
        native = read_audited_journal(directory, digest, identifiers)
        if not native["complete"] or native.get("stop_reason"):
            raise ValueError("Replay requires a complete archive")
        old_policy = TRIAL_BY_POLICY[native["queue_policy"]]
        journals.append({"sha256": digest, "fixture_sha256": native["fixture_sha256"],
                         "policy": native["queue_policy"], "source": native["source"]})
        for row in native["rows"]:
            case = indexed[row["case_id"]]
            stages = row["stages"]
            original = stages["candidate"]
            expected = case["expected"]
            stage, reason, fields, calls = project(case, row)
            old_decision = old_policy.candidate_check(case["question"], FIELDS, stages["draft"], stages["critic"])
            before = grade(expected, original)
            candidate = grade(expected, stage) if stage is not None else None
            local = stage is not None and stage["terminal"] in {
                "retain_queue_confirmed", "commit_queue_claims", "commit_queue_source",
            }
            rows.append({
                "archive": label, "draw": draw, "case_id": case["id"], "group": case["group"],
                "draft": grade(expected, stages["draft"]), "previous": before, "candidate": candidate,
                "previous_only_exact": candidate is not None and before["grade"] == "exact" and candidate["grade"] != "exact",
                "candidate_only_exact": candidate is not None and before["grade"] != "exact" and candidate["grade"] == "exact",
                "previous_local": old_decision.output is not None, "candidate_local": local,
                "reason": reason, "edited_fields": list(fields), "old_downstream": _downstream(stages),
                "new_downstream": calls,
            })
    return {"name": label, "journals": journals, **_summary(rows), "rows": rows}


def _summary(rows):
    observed = [r for r in rows if r["candidate"] is not None]
    return {
        "pairs": len(rows), "observed_pairs": len(observed), "unobserved_pairs": len(rows) - len(observed),
        "previous": summarize(observed, "previous"), "candidate": summarize(observed, "candidate"),
        "previous_local": sum(r["previous_local"] for r in rows),
        "candidate_local": sum(r["candidate_local"] for r in rows),
        "previous_exact_losses": [r["case_id"] for r in observed if r["previous_only_exact"]],
        "candidate_exact_gains": [r["case_id"] for r in observed if r["candidate_only_exact"]],
        "old_downstream_observed": {name: sum(r["old_downstream"][name] for r in observed) for name in ("verifier", FINAL)},
        "new_downstream_observed": {name: sum(r["new_downstream"][name] for r in observed) for name in ("verifier", FINAL)},
        "reconciled_rows": sum(r["reason"] == "independent_field_agreement" for r in observed),
    }


def replay(replication, retention, verifier):
    old_cases, old_digest = load_replication()
    recent_cases, recent_digest = load_retention()
    new_cases, new_digest = load_verifier()
    reports = (score_root(old_cases, old_digest, replication), score_retention(recent_cases, recent_digest, retention),
               score_verifier(load_panels(), new_digest, verifier))
    if not all(report["complete"] for report in reports):
        raise ValueError("The three source experiments must be complete")
    identifiers = set()
    cohorts = [
        _audit("unseen_replication", [replication / f"round-{i}" for i in range(1, 4)],
               old_cases, reports[0]["rounds"], identifiers),
        _audit("incomplete_retention", [retention], recent_cases, [reports[1]], identifiers),
        _audit("verifier_json", [verifier / f"panel-{i}" for i in range(1, 3)],
               new_cases, reports[2]["panels"], identifiers),
    ]
    return {"cohorts": cohorts, "pooled": _summary([r for cohort in cohorts for r in cohort["rows"]])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replication", type=Path)
    parser.add_argument("retention", type=Path)
    parser.add_argument("verifier", type=Path)
    args = parser.parse_args()
    with forbid_provider_network():
        report = replay(args.replication, args.retention, args.verifier)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
