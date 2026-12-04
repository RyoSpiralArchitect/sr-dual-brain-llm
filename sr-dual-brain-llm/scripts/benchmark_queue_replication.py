#!/usr/bin/env python3
"""Run three independent matched-budget queue draws or replay their private journals."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess

from benchmark_critic_reviewer_only import ROOT, write_json
import benchmark_queue_matched as bench
from offline_provider_guard import forbid_provider_network
from queue_replication_score import ROUNDS, score_root


async def run(cases, digest, source, path):
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(path / "protocol.json", {"rounds": ROUNDS, "fixture_sha256": digest,
                                        "source": source, "policy": bench.TRANSFER_POLICY})
    for number in range(1, ROUNDS + 1):
        print(f"Round {number} of {ROUNDS}", flush=True)
        current = path / f"round-{number}"
        current.mkdir(mode=0o700)
        try:
            finished = await bench.live(cases, digest, source, current, policy=bench.TRANSFER_POLICY)
        finally:
            # Preserve a report after an interrupted wave as well as after each complete draw.
            with forbid_provider_network():
                metrics = score_root(cases, digest, path)
                write_json(path / "metrics.json", metrics)
        if not finished:
            return False
    return metrics["complete"]


def main():
    from queue_replication_cases import load_cases

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", type=Path, metavar="NEW_PRIVATE_DIR")
    mode.add_argument("--score", type=Path, metavar="PRIVATE_DIR")
    parser.add_argument("--exclude-journal", action="append", type=Path, default=[], metavar="PRIOR_JOURNAL",
                        help="verify that response IDs also differ from a previous run during offline scoring")
    args = parser.parse_args()
    cases, digest = load_cases()
    if args.score:
        with forbid_provider_network():
            report = score_root(cases, digest, args.score, excluded_journals=args.exclude_journal)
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
