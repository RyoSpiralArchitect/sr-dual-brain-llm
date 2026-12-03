"""Replay the saved matched-budget cohort with its original questions and native stages."""
import argparse
import hashlib
import json
from pathlib import Path

from benchmark_event_queue_check import FINAL, local_answer, summarize
from benchmark_queue_matched import FIELDS, QueueWordingTrial
from critic_e2e_score import grade
from offline_provider_guard import forbid_provider_network
from queue_matched_cases import load_cases
from queue_matched_score import score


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
        rows, skipped = [], []
        for native, observed in zip(journal["rows"], previous["rows"], strict=True):
            row = replay_row(by_id[native["case_id"]], native, observed)
            rows.append(row)
            skipped.extend(observed["stages"][name] for name in row["skipped_stages"])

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
