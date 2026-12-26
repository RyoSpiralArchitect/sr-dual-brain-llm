#!/usr/bin/env python3
"""Evaluate conditional draft retention against the frozen three-round native archive."""
import argparse
import json
from pathlib import Path

from benchmark_queue_matched import FIELDS
from coordinated_policy import answer_fields, select_answer, select_route, supported_claims
from critic_e2e_score import grade
from offline_provider_guard import forbid_provider_network
from queue_replication_cases import load_cases
from queue_replication_score import read_audited_journal, score_root


def replay(root):
    cases, fixture_digest = load_cases()
    expected = {case["id"]: case["expected"] for case in cases}
    receipt_scores = score_root(cases, fixture_digest, root)
    if not receipt_scores["complete"]:
        raise ValueError("Historical replication archive is incomplete")

    trials = []
    identifiers = set()
    totals = dict.fromkeys(("old_exact", "candidate_exact", "old_repairs", "candidate_repairs",
                            "old_damage", "candidate_damage", "old_regenerations", "omitted"), 0)
    for recorded in receipt_scores["rounds"]:
        number = recorded["round"]
        journal = read_audited_journal(root / f"round-{number}", recorded["journal_sha256"], identifiers)
        for row in journal["rows"]:
            stages = row["stages"]
            draft = stages["draft"]
            answer = answer_fields(draft["output"], FIELDS) if draft["output_status"] == "complete" else None
            approved = supported_claims(row["claims"], row["checks"])
            counts = int(bool(stages["verified_regenerate"]["admission"]))
            old = stages["candidate"]
            candidate = old
            previous = select_route(answer, row["checks"], approved)
            updated = select_route(answer, row["checks"], approved, retain_incomplete_without_approval=True)
            if counts and previous != updated:
                terminal, reason, text, status, changes = select_answer(updated, draft, answer, None)
                if (terminal != "retain_inconclusive" or reason != "verification_incomplete_no_approved_changes"
                        or status != "complete" or changes or text != draft["output"]):
                    raise ValueError("Conditional retention did not reproduce the draft")
                candidate = {**draft, "output": text, "output_status": status}
                trials.append({"round": number, "case_id": row["case_id"]})

            key = expected[row["case_id"]]
            draft_grade = grade(key, draft)["grade"]
            old_grade = grade(key, old)["grade"]
            new_grade = grade(key, candidate)["grade"]
            totals["old_exact"] += old_grade == "exact"
            totals["candidate_exact"] += new_grade == "exact"
            totals["old_repairs"] += draft_grade == "semantic_wrong" and old_grade == "exact"
            totals["candidate_repairs"] += draft_grade == "semantic_wrong" and new_grade == "exact"
            totals["old_damage"] += draft_grade == "exact" and old_grade != "exact"
            totals["candidate_damage"] += draft_grade == "exact" and new_grade != "exact"
            totals["old_regenerations"] += counts

    totals["omitted"] = len(trials)
    return {"archive_fixture_sha256": fixture_digest,
            "archive_journal_sha256": [r["journal_sha256"] for r in receipt_scores["rounds"]],
            "pairs": receipt_scores["pooled"]["matched"], "totals": totals, "changed_routes": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with forbid_provider_network():
        result = replay(args.archive)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
