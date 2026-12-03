"""Replay the saved matched-budget cohort with its original questions and native stages."""
import argparse
import hashlib
import json
from pathlib import Path

from benchmark_event_queue_check import CALL_STAGES, FINAL, local_answer, summarize
from benchmark_queue_matched import FIELDS, QueueWordingTrial
from critic_e2e_score import grade
from offline_provider_guard import forbid_provider_network
from queue_matched_cases import load_cases
from queue_matched_score import _cost, score


JOURNAL_SHA256 = "73044dc8db711a2a926d9261a77d4d5fa91811716e6cf3b9f8fc09489d7315dc"
METRICS_SHA256 = "d764d6ad6d7fd3d5f6c1647748cbe576197b1df4fd3b45542030e26dc42d21f1"
PUBLISHED = Path(__file__).resolve().parents[2] / "docs/benchmarks/queue-matched-budget-2026-12-04.metrics.json"


def replay_row(case, native, observed):
    stages = native["stages"]
    decision = QueueWordingTrial.candidate_check(case["question"], FIELDS, stages["draft"], stages["critic"])
    skipped = []
    if decision.output is None:
        if observed["candidate_fallback_reason"] is None or stages["coordinated"]["terminal"] == "not_attempted":
            raise ValueError("Historical journal has no fallback for this original input")
        final = stages["coordinated"]
    else:
        final = local_answer(decision)
        skipped = [name for name in ("verifier", FINAL) if stages[name]["admission"]]
    return {
        "case_id": case["id"], "draft": observed["draft"], "previous": observed["candidate"],
        "replayed": grade(case["expected"], final), "previous_route": observed["candidate_route"],
        "replayed_route": decision.status, "replayed_profile": decision.rule_profile,
        "changed_fields": list(decision.mismatched_fields), "skipped_stages": skipped,
    }


def funded_solo_prefix(observed, funded_calls):
    """Use the recorded baseline state after its funded revisions, including draft retention."""
    grades = observed["baseline_after_revisions"]
    original_calls = observed["admissions"]["baseline"]
    if (original_calls != observed["admissions"]["candidate"] or original_calls != 1 + len(grades)
            or not 1 <= funded_calls <= original_calls):
        raise ValueError("No equally funded solo prefix in the archived pair")
    count = funded_calls - 1  # Both arms charge the same shared draft.
    stages = [observed["stages"]["draft"]] + [observed["stages"][f"revision_{i}"] for i in range(1, count + 1)]
    if not all(s["admitted"] for s in stages):
        raise ValueError("Solo prefix contains an unadmitted stage")
    return (grades[count - 1] if count else observed["draft"]), stages


def replay(journal_path):
    with forbid_provider_network() as audit:
        raw = journal_path.read_bytes()
        published = PUBLISHED.read_bytes()
        if (hashlib.sha256(raw).hexdigest() != JOURNAL_SHA256
                or hashlib.sha256(published).hexdigest() != METRICS_SHA256):
            raise ValueError("Input digest differs from the archived matched-budget run")
        journal = json.loads(raw)
        cases, _ = load_cases()
        previous = score(cases, journal)
        if (json.dumps(previous, ensure_ascii=False, indent=2) + "\n").encode() != published:
            raise ValueError("Archived score does not reproduce byte for byte")
        by_id = {case["id"]: case for case in cases}
        rows, skipped, solo_calls, candidate_calls = [], [], [], []
        for native, observed in zip(journal["rows"], previous["rows"], strict=True):
            row = replay_row(by_id[native["case_id"]], native, observed)
            skipped.extend(observed["stages"][name] for name in row["skipped_stages"])
            kept = [observed["stages"][name] for name in CALL_STAGES if name in observed["stages"]
                    and observed["stages"][name]["admitted"] and name not in row["skipped_stages"]]
            if len(kept) + len(row["skipped_stages"]) != observed["admissions"]["candidate"]:
                raise ValueError("Candidate admissions do not reconcile with the archived pair")
            row["solo_prefix"], revisions = funded_solo_prefix(observed, len(kept))
            row["matched_admissions_per_arm"] = len(kept)
            solo_calls.extend(revisions)
            candidate_calls.extend(kept)
            rows.append(row)

    previous_calls = previous["calls"]["candidate"]["admissions"]
    lost_field_repairs = {}
    for row in rows:
        recovered = set(row["draft"]["wrong_fields"]) - set(row["previous"]["wrong_fields"])
        final = row["replayed"]
        lost = recovered if final["matched_fields"] is None else recovered.intersection(final["wrong_fields"])
        if lost:
            lost_field_repairs[row["case_id"]] = sorted(lost)
    return {
        "journal_sha256": JOURNAL_SHA256, "original_metrics_sha256": METRICS_SHA256,
        "original_source": journal["source"], "new_provider_calls": 0, "blocked_provider_attempts": audit.blocked_requests,
        "previous": summarize(rows, "previous"), "replayed": summarize(rows, "replayed"),
        "paired_gains": [r["case_id"] for r in rows if r["previous"]["grade"] != "exact"
                         and r["replayed"]["grade"] == "exact"],
        "paired_losses": [r["case_id"] for r in rows if r["previous"]["grade"] == "exact"
                          and r["replayed"]["grade"] != "exact"],
        "lost_field_repairs": lost_field_repairs,
        "equal_budget_prefix_comparison": {
            "solo": summarize(rows, "solo_prefix"),
            "calls": {"solo": _cost(solo_calls), "replayed_candidate": _cost(candidate_calls)},
            "candidate_only_exact": [r["case_id"] for r in rows if r["solo_prefix"]["grade"] != "exact"
                                     and r["replayed"]["grade"] == "exact"],
            "solo_only_exact": [r["case_id"] for r in rows if r["solo_prefix"]["grade"] == "exact"
                                and r["replayed"]["grade"] != "exact"],
        },
        "previous_candidate_admissions": previous_calls, "replay_candidate_admissions": previous_calls - len(skipped),
        "skipped_reasoning_tokens": sum(s["reasoning_tokens"] for s in skipped),
        "skipped_input_tokens": sum(s["input_tokens"] for s in skipped),
        "skipped_completion_tokens": sum(s["output_tokens"] for s in skipped),
        "skipped_serial_stage_ms": round(sum(s["latency_ms"] for s in skipped), 2), "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path, help="private journal.json from the frozen matched-budget run")
    args = parser.parse_args()
    print(json.dumps(replay(args.journal), ensure_ascii=False, indent=2))
