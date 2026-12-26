#!/usr/bin/env python3
"""Compare conditional draft retention with matched solo Luna and the existing v3 fallback."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess

from benchmark_critic_reviewer_only import ROOT, write_json
from benchmark_event_queue_check import FINAL
from benchmark_queue_matched import MAX_PHYSICAL_CALLS, RETAIN_INCOMPLETE_POLICY, live
from offline_provider_guard import forbid_provider_network
from queue_matched_score import score
from queue_replication_score import CASES, _audit_receipts, prior_ids


def score_directory(cases, digest, root, *, excluded_journals=()):
    raw = (root / "journal.json").read_bytes()
    journal = json.loads(raw)
    if (len(cases) != CASES or journal["fixture_sha256"] != digest
            or journal["queue_policy"] != RETAIN_INCOMPLETE_POLICY):
        raise ValueError("Journal does not match the frozen incomplete-verification experiment")
    report = score(cases, journal)
    native = _audit_receipts(root, cases, journal, prior_ids(excluded_journals))
    old = report["v3_comparison"]
    physical = old["all_physical_cost"]
    if (native["checkpointed_requests"] > MAX_PHYSICAL_CALLS
            or (journal["complete"] and native["checkpointed_requests"] != physical["admissions"])):
        raise ValueError("Native request count exceeds budget or fails to reconcile")
    accounted = (report["complete"] and report["matched_pairs"] == old["comparable_recorded_pairs"] == CASES
                 and native["terminal_receipts"] == native["unique_response_ids"] == native["checkpointed_requests"]
                 and all(info["missing_admissions"] == 0 for info in physical["usage"].values()))
    candidate = report["arms"]["candidate"]
    criteria = {
        "full_accounting": accounted,
        "repair_and_preservation": accounted and candidate["exact_drafts"] > 0 and candidate["wrong_to_exact"] > 0
                                   and candidate["exact_to_nonexact"] == 0,
        "no_loss_against_v3": accounted and not old["previous_only_exact"],
        "stage_savings": accounted and old["net_omitted"]["verifier"] == 0 and old["net_omitted"][FINAL] > 0,
    }
    return {**report, "journal_sha256": hashlib.sha256(raw).hexdigest(),
            "interruption": (journal.get("interrupted") or {}).get("type"),
            "receipts": native, "criteria": criteria, "passes": all(criteria.values())}


async def run(cases, digest, source, path):
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        return await live(cases, digest, source, path, policy=RETAIN_INCOMPLETE_POLICY)
    finally:
        # The matched runner preserves the journal prefix on interrupted waves.
        if (path / "journal.json").exists():
            with forbid_provider_network():
                write_json(path / "metrics.json", score_directory(cases, digest, path))


def main():
    from queue_incomplete_retention_cases import load_cases

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live", type=Path, metavar="NEW_PRIVATE_DIR")
    modes.add_argument("--score", type=Path, metavar="PRIVATE_DIR")
    parser.add_argument("--exclude-journal", action="append", type=Path, default=[], metavar="PRIOR_JOURNAL")
    args = parser.parse_args()
    cases, digest = load_cases()
    if args.score:
        with forbid_provider_network():
            report = score_directory(cases, digest, args.score, excluded_journals=args.exclude_journal)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.exclude_journal:
        parser.error("--exclude-journal applies to offline scoring")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not configured")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip():
        raise SystemExit("Freeze the experiment in a clean commit before running")
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    os.umask(0o077)
    if not asyncio.run(run(cases, digest, source, args.live)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
