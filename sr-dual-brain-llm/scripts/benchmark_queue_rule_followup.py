#!/usr/bin/env python3
"""Run only the 34 unsubmitted rule questions in the original waves, or audit that run."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess

from benchmark_critic_reviewer_only import CAP, MODEL, ROOT, SECONDS, canonical, sha
from benchmark_event_queue_check import BATCH_SIZE, schedule
from benchmark_queue_matched import EFFORT, RULE_READING_POLICY, RULE_TAIL_SHA256
from benchmark_queue_rule_read import MAX_PER_CASE, _run_panels, _score_panels, score_directory
from offline_provider_guard import forbid_provider_network
from queue_replication_score import _record_journal_ids, read_audited_journal
from queue_rule_read_cases import load_panels


INVENTORY = ROOT / "examples" / "queue_rule_followup_v1.json"
INVENTORY_SHA256 = "b867b3e601e5c293d1ce7aced836e31aaa2f3a3848140d105db39a13a7eff2fa"
HISTORY_SHA256 = "0bbf454541548921e633d7499236816b70717452a1df1ae5760701ac5683aded"


def frozen_plan(source):
    raw = INVENTORY.read_bytes()
    if sha(raw) != INVENTORY_SHA256:
        raise ValueError("The unsubmitted inventory changed")
    inventory = json.loads(raw)
    original, digest = load_panels()
    settings = dict(model=MODEL, effort=EFFORT, completion_tokens=CAP, seconds=SECONDS)
    skipped = inventory["previously_attempted_excluded"]
    if (digest != inventory["original_fixture_sha256"] or BATCH_SIZE != 2 or not source
            or any(inventory[k] != v for k, v in settings.items())):
        raise ValueError("The original settings or fixture changed")

    panels = []
    for index, ((cases, _), block) in enumerate(zip(original, inventory["unsubmitted_cases"], strict=True), 1):
        ordered = [case for case, _ in schedule(cases, "natural")]
        if index == 1:
            if [c["id"] for c in ordered[:len(skipped)]] != skipped or len(skipped) % BATCH_SIZE:
                raise ValueError("Excluded cases must be the exact original wave prefix")
            ordered = ordered[len(skipped):]
            # Invert the unchanged natural scheduler over four slots. Simply
            # shuffling the remaining four would change both pairs.
            cases = [None] * len(ordered)
            for position, (slot, _) in enumerate(schedule(range(len(ordered)), "natural")):
                cases[slot] = ordered[position]
        panel_sha = sha(canonical(cases))
        if (block["source_panel"] != index or [c["id"] for c in ordered] != block["ordered_ids"]
                or sha(canonical(ordered)) != block["ordered_cases_sha256"]
                or [c for c, _ in schedule(cases, "natural")] != ordered
                or len(cases) != BATCH_SIZE * block["waves_of_two"]
                or len(cases) * MAX_PER_CASE != block["max_additional_admissions"]
                or (index == 1 and panel_sha != RULE_TAIL_SHA256)):
            raise ValueError("The original order, wave or case budget changed")
        panels.append((cases, panel_sha))
    selected = [c for panel, _ in panels for c in panel]
    if (len(selected) != inventory["unsubmitted_count"]
            or len({c["id"] for c in selected}.union(skipped)) != 40
            or len(selected) * MAX_PER_CASE != inventory["max_possible_additional_admissions"]):
        raise ValueError("Incorrect follow-up membership or ceiling")
    manifest = {
        **settings, "policy": RULE_READING_POLICY, "source": source, "planned": len(selected),
        "physical_cap": len(selected) * MAX_PER_CASE, "fixture_sha256": sha(canonical(selected)),
        "panel_sizes": [len(panel) for panel, _ in panels], "panel_sha256": [s for _, s in panels],
        "inventory_sha256": INVENTORY_SHA256, "history_sha256": HISTORY_SHA256,
        "previous_journal_sha256": inventory["journal_sha256"], "previous_source": inventory["source"],
    }
    return panels, manifest, inventory


def audit_previous(previous, exclusions, inventory):
    """Require the original stopped archive and all six earlier journals before any admission."""
    history = [p.read_bytes() for p in exclusions]
    if sha(canonical(sorted(map(sha, history)))) != HISTORY_SHA256:
        raise ValueError("Expected the six frozen comparison journals")
    seen = set()
    for raw in history:
        _record_journal_ids(json.loads(raw), seen)
    original = score_directory(*load_panels(), previous)
    first, *others = original["panels"]
    if (original["source"] != inventory["source"] or first.get("journal_sha256") != inventory["journal_sha256"]
            or first["status"] != "incomplete" or first["stop_reason"] != "transport_error"
            or any(p["status"] != "not_started" for p in others)
            or [r["case_id"] for r in first["rows"]] != inventory["previously_attempted_excluded"]
            or first["summary"]["paired"] != 5 or first["receipts"]["completed_rows_outside_scored_prefix"]
            or original["receipts"] != {"checkpointed_requests": inventory["original_admissions"],
                                        "terminal_receipts": 30, "unique_response_ids": 29,
                                        "requests_outside_scored_prefix": 0}):
        raise ValueError("The stopped acquisition does not prove the unsubmitted suffix")
    read_audited_journal(previous / "panel-1", inventory["journal_sha256"], seen)
    if len(seen) != 353:
        raise ValueError("Missing earlier provider responses")
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--live", type=Path, metavar="NEW_PRIVATE_DIR")
    modes.add_argument("--score", type=Path, metavar="PRIVATE_DIR")
    parser.add_argument("--previous", required=True, type=Path, metavar="STOPPED_PRIVATE_DIR")
    parser.add_argument("--exclude-journal", action="append", required=True, type=Path, metavar="PRIOR_JOURNAL")
    args = parser.parse_args()
    source = (json.loads((args.score / "protocol.json").read_bytes())["source"] if args.score else
              subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    with forbid_provider_network():
        panels, manifest, inventory = frozen_plan(source)
        identifiers = audit_previous(args.previous, args.exclude_journal, inventory)
        if args.score or args.preflight:
            report = (_score_panels(panels, args.score, manifest, identifiers) if args.score else
                      {**manifest, "prior_ids_checked": len(identifiers)})
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not configured")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip():
        raise SystemExit("Freeze the experiment in a clean commit before running")
    os.umask(0o077)
    if not asyncio.run(_run_panels(panels, args.live, manifest, identifiers)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
