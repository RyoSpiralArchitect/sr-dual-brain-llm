#!/usr/bin/env python3
"""Compare bounded grammar and blind rule reads on four mixed matched-budget panels."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess

from benchmark_critic_reviewer_only import MODEL, ROOT, CAP, SECONDS, canonical, sha, write_json
from benchmark_queue_matched import EFFORT, RULE_READING_POLICY, live
from offline_provider_guard import forbid_provider_network
from queue_matched_score import score
from queue_replication_score import CASES, _audit_receipts, prior_ids
from queue_rule_score import pooled_report, summarize_rules, verdict


PANELS = 4
PLANNED = PANELS * CASES
MAX_PER_CASE = 8
PHYSICAL_CAP = PLANNED * MAX_PER_CASE


def _manifest(panels, digest, source):
    cases = [case for panel, _ in panels for case in panel]
    if (len(panels) != PANELS or any(len(panel) != CASES for panel, _ in panels)
            or len({c["id"] for c in cases}) != PLANNED or sha(canonical(cases)) != digest
            or any(sha(canonical(panel)) != panel_sha for panel, panel_sha in panels)
            or not isinstance(source, str) or not source):
        raise ValueError("Panel IDs, order or digests do not reproduce")
    return {"policy": RULE_READING_POLICY, "source": source, "fixture_sha256": digest,
            "model": MODEL, "effort": EFFORT, "completion_tokens": CAP, "seconds": SECONDS,
            "planned": PLANNED, "physical_cap": PHYSICAL_CAP,
            "panel_sha256": [panel_sha for _, panel_sha in panels]}


def score_directory(panels, digest, root, *, excluded_journals=()):
    source = json.loads((root / "protocol.json").read_bytes()).get("source")
    return _score_panels(panels, root, _manifest(panels, digest, source), prior_ids(excluded_journals))


def _score_panels(panels, root, manifest, identifiers):
    if json.loads((root / "protocol.json").read_bytes()) != manifest:
        raise ValueError("Unexpected experiment manifest")
    seen = set(identifiers)
    excluded = len(seen)
    rows, results = [], []
    complete = True
    if any(p.name not in {f"panel-{i}" for i in range(1, PANELS + 1)} for p in root.glob("panel-*")):
        raise ValueError("Unexpected panel")
    for index, (cases, panel_sha) in enumerate(panels, 1):
        path = root / f"panel-{index}"
        if path.exists() and not complete:
            raise ValueError("Experiment continued beyond an incomplete panel")
        journal_path = path / "journal.json"
        if not journal_path.is_file():
            if list(path.glob("checkpoints/*.json")):
                raise ValueError("Checkpoints exist without a journal header")
            complete = False
            results.append({"panel": index, "status": "missing_journal" if path.exists() else "not_started"})
            continue
        raw = journal_path.read_bytes()
        journal = json.loads(raw)
        if (journal["source"], journal["queue_policy"], journal["fixture_sha256"]) != (
                manifest["source"], RULE_READING_POLICY, panel_sha):
            raise ValueError("Journal disagrees with the frozen panel")
        scored = score(cases, journal)["rule_comparison"]
        audit = _audit_receipts(path, cases, journal, seen, max_per_case=MAX_PER_CASE)
        complete = journal["complete"]
        if (audit["checkpointed_requests"] > MAX_PER_CASE * len(cases) or
                (complete and (scored["physical"]["admissions"] != audit["checkpointed_requests"]
                               or journal.get("interrupted") or audit["completed_rows_outside_scored_prefix"]))):
            raise ValueError("Panel exceeds cap or contains unaccounted requests")
        rows.extend(scored["rows"])
        results.append({"panel": index, "status": "complete" if complete else "incomplete",
                        "stop_reason": journal.get("stop_reason"),
                        "interruption": (journal.get("interrupted") or {}).get("type"),
                        "fixture_sha256": panel_sha, "journal_sha256": hashlib.sha256(raw).hexdigest(),
                        "receipts": audit, "summary": summarize_rules(scored["rows"]), "rows": scored["rows"]})
    receipts = {name: sum(p.get("receipts", {}).get(name, 0) for p in results) for name in (
        "checkpointed_requests", "terminal_receipts", "unique_response_ids", "requests_outside_scored_prefix")}
    if receipts["checkpointed_requests"] > manifest["physical_cap"]:
        raise ValueError("Experiment exceeded the physical cap")
    pooled = pooled_report(rows)
    return {**manifest, "complete": complete, "panels": results, "pooled": pooled,
            "receipts": receipts, "prior_ids_checked": excluded,
            **verdict(pooled, complete, manifest["planned"], receipts)}


async def run(panels, digest, source, root):
    return await _run_panels(panels, root, _manifest(panels, digest, source), set())


async def _run_panels(panels, root, manifest, identifiers):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(root / "protocol.json", manifest)
    for index, (cases, panel_sha) in enumerate(panels, 1):
        path = root / f"panel-{index}"
        path.mkdir(mode=0o700)
        print(f"Panel {index}/{PANELS}", flush=True)
        try:
            if not await live(cases, panel_sha, manifest["source"], path, policy=RULE_READING_POLICY):
                return False
        finally:
            with forbid_provider_network():
                write_json(root / "metrics.json", _score_panels(panels, root, manifest, identifiers))
    return True


def main():
    from queue_rule_read_cases import load_panels

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live", type=Path, metavar="NEW_PRIVATE_DIR")
    modes.add_argument("--score", type=Path, metavar="PRIVATE_DIR")
    parser.add_argument("--exclude-journal", action="append", type=Path, default=[], metavar="PRIOR_JOURNAL")
    args = parser.parse_args()
    panels, digest = load_panels()
    if args.score:
        with forbid_provider_network():
            report = score_directory(panels, digest, args.score, excluded_journals=args.exclude_journal)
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
    if not asyncio.run(run(panels, digest, source, args.live)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
