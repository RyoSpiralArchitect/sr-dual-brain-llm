#!/usr/bin/env python3
"""Evaluate the opt-in verifier recovery against 40 prior native queue draws."""
import argparse
from collections import Counter
import json
from pathlib import Path

from benchmark_critic_e2e import NEUTRAL
from benchmark_event_queue_check import FINAL
from benchmark_queue_incomplete_retention import score_directory
from benchmark_queue_matched import FIELDS
from coordinated_policy import (
    answer_fields, inspect_draft, inspect_verification, select_answer, select_route, usable_values,
)
from critic_claim_gate import render_notes
from critic_e2e_score import grade
from offline_provider_guard import forbid_provider_network
from queue_incomplete_retention_cases import load_cases as load_retention
from queue_replication_cases import load_cases as load_replication
from queue_replication_score import read_audited_journal, score_root
from queue_verifier_response import normalize_verifier_response


def _compare(case, row):
    stages = row["stages"]
    draft, verifier = stages["draft"], stages["verifier"]
    expected = case["expected"]
    original = answer_fields(draft["output"], FIELDS) if draft["output_status"] == "complete" else None
    raw = verifier["output"] if verifier["output_status"] == "complete" else None
    normalized = normalize_verifier_response(raw)
    if original is None or normalized == raw:
        return None
    claims = row["claims"]
    raw_checks, raw_approved = inspect_verification(case["question"], original, raw, claims)
    checks, approved = inspect_verification(case["question"], original, raw, claims,
                                            normalize=normalize_verifier_response)
    values = usable_values(inspect_draft(case["question"], original, normalized))
    old_route = select_route(original, raw_checks, raw_approved)
    new_route = select_route(original, checks, approved)
    old_final = row.get("previous_regeneration", {}).get("stage", stages["candidate"])
    if new_route.retain:
        candidate = draft
        mode = "retain_draft"
    elif (render_notes(raw_approved) or NEUTRAL) == (render_notes(approved) or NEUTRAL) and not old_route.retain:
        result, _, text, status, _ = select_answer(new_route, draft, original, old_final)
        candidate = {"terminal": result, "output": text, "output_status": status}
        mode = "reuse_v3_regeneration"
    else:
        candidate = None
        mode = "unobserved_changed_notes"

    # All accepted suffix cases previously went to neutral v3 regeneration.
    # Use its stage (including its native completion status) when replaying.
    if old_route.reason != "verification_incomplete":
        raise ValueError("Normalized archive row did not have an incomplete strict-verifier route")
    return {
        "case_id": row["case_id"], "usable_fields": len(values),
        "oracle_exact_fields": sorted(f for f, v in values.items() if type(v) is type(expected[f]) and v == expected[f]),
        "approved_fields": sorted(item["field"] for item in approved),
        "oracle_exact_approved_fields": sorted(item["field"] for item in approved
                                               if type(item["replacement"]) is type(expected[item["field"]])
                                               and item["replacement"] == expected[item["field"]]),
        "draft_grade": grade(expected, draft)["grade"], "strict_v3_grade": grade(expected, old_final)["grade"],
        "candidate_grade": grade(expected, candidate)["grade"] if candidate is not None else None,
        "route": new_route.reason, "final_source": mode,
    }


def replay(replication, retention):
    replication_cases, replication_digest = load_replication()
    old = score_root(replication_cases, replication_digest, replication)
    retention_cases, retention_digest = load_retention()
    recent = score_directory(retention_cases, retention_digest, retention)
    if not old["complete"] or not recent["complete"]:
        raise ValueError("Replay requires the two complete native archives")
    cohorts = [
        (f"replication-{i}", replication / f"round-{i}", replication_cases, info["journal_sha256"])
        for i, info in enumerate(old["rounds"], 1)
    ]
    cohorts.append(("retention", retention, retention_cases, recent["journal_sha256"]))
    rows = []
    provenance = {}
    strict_finals = 0
    identifiers = set()
    for label, folder, cases, digest in cohorts:
        journal = read_audited_journal(folder, digest, identifiers)
        by_id = {case["id"]: case for case in cases}
        grades = Counter()
        for row in journal["rows"]:
            case = by_id[row["case_id"]]
            v3 = row.get("previous_regeneration", {}).get("stage", row["stages"]["candidate"])
            grades[grade(case["expected"], v3)["grade"]] += 1
            checked = _compare(case, row)
            if checked is not None:
                rows.append({"archive": label, **checked})
        strict_finals += grades["exact"]
        provenance[label] = {"journal_sha256": digest, "fixture_sha256": journal["fixture_sha256"],
                             "pairs": len(journal["rows"]), "strict_exact": grades["exact"]}

    shared_or_observed = [r for r in rows if r["candidate_grade"] is not None]
    unknown = [r for r in rows if r["candidate_grade"] is None]
    old_exact_on_observed = strict_finals - sum(r["strict_v3_grade"] == "exact" for r in unknown)
    candidate_exact_on_observed = old_exact_on_observed + sum(
        (row["candidate_grade"] == "exact") - (row["strict_v3_grade"] == "exact") for row in shared_or_observed
    )
    return {
        "archives": provenance, "total_pairs": sum(v["pairs"] for v in provenance.values()),
        "normalized_responses": len(rows), "unknown_candidate_finals": len(unknown),
        "strict_exact_on_observed": old_exact_on_observed, "candidate_exact_on_observed": candidate_exact_on_observed,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replication", type=Path)
    parser.add_argument("retention", type=Path)
    args = parser.parse_args()
    with forbid_provider_network():
        result = replay(args.replication, args.retention)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
