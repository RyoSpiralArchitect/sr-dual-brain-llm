#!/usr/bin/env python3
"""Run two disjoint matched-budget panels with narrow verifier JSON recovery."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess

from benchmark_critic_reviewer_only import MODEL, ROOT, canonical, sha, write_json
from benchmark_event_queue_check import FINAL
from benchmark_queue_matched import EFFORT, VERIFIER_JSON_CAP, VERIFIER_JSON_POLICY, live
from offline_provider_guard import forbid_provider_network
from queue_matched_score import score
from queue_replication_score import CASES, _audit_receipts, prior_ids
from queue_verifier_json_score import summarize_pairs


PANELS = 2
PLANNED = PANELS * CASES
PHYSICAL_CAP = PANELS * VERIFIER_JSON_CAP


def _manifest(panels, digest, source):
    if len(panels) != PANELS or any(len(cases) != CASES for cases, _ in panels):
        raise ValueError("Expected two ten-question panels")
    cases = [case for panel, _ in panels for case in panel]
    if (len({case["id"] for case in cases}) != len(cases) or sha(canonical(cases)) != digest
            or any(sha(canonical(panel)) != panel_sha for panel, panel_sha in panels)
            or not isinstance(source, str) or not source):
        raise ValueError("Panel IDs, order or digests do not reproduce")
    return {"policy": VERIFIER_JSON_POLICY, "source": source, "fixture_sha256": digest,
            "panel_sha256": [panel_sha for _, panel_sha in panels]}


def _cost_totals(providers):
    result = {}
    for arm in ("candidate", "solo", "v3", "shadow", "physical"):
        costs = [provider[arm] for provider in providers]
        result[arm] = {
            "admissions": sum(c["admissions"] for c in costs),
            "completion_token_allowance": sum(c["completion_token_allowance"] for c in costs),
            "usage": {name: {metric: sum(c["usage"][name][metric] for c in costs)
                             for metric in ("known_total", "missing_admissions")}
                      for name in ("reasoning_tokens", "output_tokens", "input_tokens")},
        }
    return result


def score_directory(panels, digest, root, *, excluded_journals=()):
    manifest = json.loads((root / "protocol.json").read_bytes())
    if manifest != _manifest(panels, digest, manifest.get("source")):
        raise ValueError("Unexpected experiment manifest")
    seen = prior_ids(excluded_journals)
    rows, results, providers = [], [], []
    checkpointed = terminal = response_ids = 0
    completed_prefix = True
    for index, (cases, panel_sha) in enumerate(panels, 1):
        path = root / f"panel-{index}"
        if not path.exists():
            completed_prefix = False
            results.append({"panel": index, "status": "not_started"})
            continue
        if not completed_prefix:
            raise ValueError("Experiment continued past an interrupted panel")
        journal_path = path / "journal.json"
        if not journal_path.is_file():
            if list(path.glob("checkpoints/*.json")):
                raise ValueError("Checkpoints exist without a journal header")
            completed_prefix = False
            results.append({"panel": index, "status": "missing_journal"})
            continue
        raw = journal_path.read_bytes()
        journal = json.loads(raw)
        if (journal["source"], journal["queue_policy"], journal["fixture_sha256"]) != (
                manifest["source"], VERIFIER_JSON_POLICY, panel_sha):
            raise ValueError("Journal disagrees with the frozen panel")
        scorecard = score(cases, journal)
        receipts = _audit_receipts(path, cases, journal, seen, max_per_case=8)
        v3 = scorecard["v3_comparison"]
        physical = v3["all_physical_cost"]
        count = receipts["checkpointed_requests"]
        if count > VERIFIER_JSON_CAP or (journal["complete"] and count != physical["admissions"]):
            raise ValueError("Native requests exceed panel cap or fail to reconcile")
        checkpointed += count
        terminal += receipts["terminal_receipts"]
        response_ids += receipts["unique_response_ids"]
        completed_prefix = journal["complete"]
        provider = {"candidate": scorecard["calls"]["candidate"], "solo": scorecard["calls"]["baseline"],
                    "v3": v3["previous_policy_cost"], "shadow": v3["shadow_only_cost"], "physical": physical}
        panel_rows = v3["rows"]
        rows.extend(panel_rows)
        providers.append(provider)
        results.append({"panel": index, "status": "complete" if completed_prefix else "incomplete",
                        "stop_reason": journal.get("stop_reason"),
                        "interruption": (journal.get("interrupted") or {}).get("type"),
                        "fixture_sha256": panel_sha, "journal_sha256": hashlib.sha256(raw).hexdigest(),
                        **summarize_pairs(panel_rows), "provider": provider, "receipts": receipts,
                        "rows": panel_rows})
    if checkpointed > PHYSICAL_CAP:
        raise ValueError("Experiment exceeded the total physical cap")
    pooled = summarize_pairs(rows)
    pooled["provider"] = costs = _cost_totals(providers)
    pooled["receipts"] = {"checkpointed_requests": checkpointed, "terminal_receipts": terminal,
                          "unique_response_ids": response_ids}
    complete = all(panel["status"] == "complete" for panel in results)
    accounted = (complete and pooled["matched_pairs"] == pooled["comparable_pairs"] == PLANNED
                 and checkpointed == terminal == response_ids == costs["physical"]["admissions"]
                 and all(not usage["missing_admissions"] for usage in costs["physical"]["usage"].values()))
    flags = {
        "full_accounting": accounted,
        "preservation": accounted and pooled["candidate"]["exact_drafts"] > 0
                        and pooled["candidate"]["exact_to_nonexact"] == 0,
        "no_loss_against_v3": accounted and not pooled["paired_vs_v3"]["v3_only_exact"],
        "equal_downstream_admissions": accounted and pooled["net_omitted"] == {"verifier": 0, FINAL: 0},
        "practical_benefit": accounted and pooled["candidate"]["wrong_to_exact"] > pooled["v3"]["wrong_to_exact"],
    }
    return {**manifest, "model": MODEL, "effort": EFFORT, "planned": PLANNED, "physical_cap": PHYSICAL_CAP,
            "complete": complete, "criteria": flags, "passes": all(flags.values()),
            "panels": results, "pooled": pooled}


async def run(panels, digest, source, root):
    manifest = _manifest(panels, digest, source)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(root / "protocol.json", manifest)
    for index, (cases, panel_sha) in enumerate(panels, 1):
        path = root / f"panel-{index}"
        path.mkdir(mode=0o700)
        print(f"Panel {index}/{len(panels)}", flush=True)
        try:
            if not await live(cases, panel_sha, source, path, policy=VERIFIER_JSON_POLICY):
                return False
        finally:
            with forbid_provider_network():
                write_json(root / "metrics.json", score_directory(panels, digest, root))
    return True


def main():
    from queue_verifier_json_cases import load_cases, load_panels

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live", type=Path, metavar="NEW_PRIVATE_DIR")
    modes.add_argument("--score", type=Path, metavar="PRIVATE_DIR")
    parser.add_argument("--exclude-journal", action="append", type=Path, default=[], metavar="PRIOR_JOURNAL")
    args = parser.parse_args()
    _, digest = load_cases()
    panels = load_panels()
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
