#!/usr/bin/env python3
"""Compare critic-dependent and executable-source queue repairs."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

from benchmark_coordinated_critic import CoordinatedTrial
from benchmark_event_queue_check import BUDGET, CALL_STAGES, FINAL, fixed_inputs, live, local_answer, schedule, summarize
from benchmark_critic_reviewer_only import ROOT
from critic_claim_gate import parse_claims
from critic_e2e_score import _stage_metrics, _stage_summary, grade
from event_queue_policy import check_queue_draft
from queue_source_cases import load_cases


def fixed_review(case, variant):
    draft, critic = fixed_inputs(case, variant)
    if variant == "wrong" and critic["output"]["verdict"] == "issues":
        # Inject the false proposal only. The correct replacement is uncovered.
        review = critic["output"]
        critic = {**critic, "output": {**review, "issues": review["issues"][1:]}}
    return draft, critic


class SourceTrial(CoordinatedTrial):
    async def run(self, *, case_id, fields, variant, fixed=None, shadow=False):
        prepared = None
        if fixed is not None:
            draft_text, review = fixed
            claims, rejections = parse_claims(draft_text, review["output"])
            prepared = (draft_text, claims)
        row = await self.review(case_id=case_id, rep=1, order=(FINAL,), fixed=prepared)
        stages = row["stages"]
        row["variant"] = variant
        if fixed is not None:
            stages["critic"] = review
            row["parse_rejections"] = rejections
        draft, critic = stages["draft"], stages["critic"]
        source = check_queue_draft(self.question, fields, draft, critic, source_repairs=True)
        if source.output is not None:
            stages["source"] = local_answer(source)
            if not shadow:
                return row
        reference = check_queue_draft(self.question, fields, draft, critic)
        if reference.output is None:
            await self.coordinate(row, fields, measure_retained=False)
            stages["reference"] = stages["coordinated"]
        else:
            stages["reference"] = local_answer(reference)
        if source.output is None:
            stages["source"] = stages["reference"]
        return row


def score(cases, journal):
    cohort = journal["cohort"]
    trials = schedule(cases, cohort)
    raw = journal["rows"]
    if len(raw) > len(trials) or (journal["complete"] and (
        len(raw) != len(trials) or "stop_reason" in journal
    )):
        raise ValueError("Journal does not match the frozen trial count")
    rows, observed, avoided, logical = [], [], [], []
    gains, losses, field_losses, incorrect_source_outputs = [], [], [], []
    for raw_row, (case, variant) in zip(raw, trials):
        key = [case["id"], variant]
        if [raw_row["case_id"], raw_row["variant"]] != key:
            raise ValueError("Journal does not match the frozen schedule")
        stages, expected = raw_row["stages"], case["expected"]
        draft, critic = stages["draft"], stages["critic"]
        if variant != "natural":
            text, review = fixed_review(case, variant)
            if draft["output"] != text or critic != review or draft["admission"]:
                raise ValueError("Journal does not match the frozen controls")
        reference = check_queue_draft(case["question"], sorted(expected), draft, critic)
        source = check_queue_draft(case["question"], sorted(expected), draft, critic, source_repairs=True)
        baseline = stages["coordinated"] if reference.output is None else local_answer(reference)
        candidate = baseline if source.output is None else local_answer(source)
        if stages["reference"] != baseline or stages["source"] != candidate:
            raise ValueError("Recorded control or candidate does not reproduce")
        if journal["complete"] and (baseline["terminal"] == "not_attempted"
                                    or any(stages[name]["fatal"] for name in CALL_STAGES)):
            raise ValueError("Complete comparison lacks a baseline route")
        if reference.output is not None and any(stages[k]["admission"] for k in ("verifier", FINAL)):
            raise ValueError("Locally resolved control requested a fallback")
        skipped = []
        for name in CALL_STAGES:
            item = _stage_metrics(stages[name])
            if item["admitted"]:
                observed.append(item)
                if source.output is not None and name in {"verifier", FINAL}:
                    avoided.append(item)
                    skipped.append(name)
                else:
                    logical.append(item)
        before, base, new = (grade(expected, stage) for stage in (draft, baseline, candidate))
        if base["grade"] == "exact" and new["grade"] != "exact":
            losses.append(key)
        if base["grade"] != "exact" and new["grade"] == "exact":
            gains.append(key)
        if source.output is not None and new["grade"] != "exact":
            incorrect_source_outputs.append(key)
        if before["matched_fields"] is not None and base["matched_fields"] is not None:
            fixed_fields = set(before["wrong_fields"]) - set(base["wrong_fields"])
            lost = fixed_fields if new["matched_fields"] is None else fixed_fields.intersection(new["wrong_fields"])
            if lost:
                field_losses.append([*key, sorted(lost)])
        rows.append({
            "case_id": case["id"], "variant": variant, "draft": before, "baseline": base, "candidate": new,
            "baseline_local_route": reference.status, "baseline_terminal": baseline["terminal"],
            "baseline_reason": raw_row["route_reason"], "source_route": source.status,
            "mismatched_fields": list(source.mismatched_fields), "avoided_stages": skipped,
        })
    if len(observed) > BUDGET[cohort]:
        raise ValueError("Run exceeded the frozen provider call cap")
    outcomes = {arm: summarize(rows, arm) for arm in ("baseline", "candidate")}
    no_regression = journal["complete"] and not any((losses, field_losses, incorrect_source_outputs))
    return {
        "source": journal["source"], "fixture_sha256": journal["fixture_sha256"], "cohort": cohort,
        "complete": journal["complete"], "stop_reason": journal.get("stop_reason"), "trials": len(rows),
        "arms": outcomes, "source_routes": dict(Counter(r["source_route"] for r in rows)),
        "paired_exact_gains": gains, "paired_exact_losses": losses,
        "lost_field_repairs": field_losses, "incorrect_local_outputs": incorrect_source_outputs,
        "quality_advantage": no_regression and bool(gains)
        and outcomes["baseline"]["wrong_to_exact"] > 0,
        "efficiency_without_paired_loss": no_regression and bool(avoided),
        "calls": {"physical_baseline": _stage_summary(observed), "logical_candidate": _stage_summary(logical),
                  "avoided": _stage_summary(avoided), "avoided_by_stage": dict(Counter(
                      stage for row in rows for stage in row["avoided_stages"]
                  ))},
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=BUDGET)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live", type=Path, metavar="NEW_PRIVATE_DIRECTORY")
    modes.add_argument("--score", type=Path, metavar="JOURNAL")
    args = parser.parse_args()
    cases, digest = load_cases()
    if args.score:
        journal = json.loads(args.score.read_bytes())
        if journal["cohort"] != args.cohort or journal["fixture_sha256"] != digest:
            raise SystemExit("Journal does not match frozen input")
        print(json.dumps(score(cases, journal), ensure_ascii=False, indent=2))
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not configured")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip():
        raise SystemExit("Freeze the fixtures and protocol in a clean commit before running")
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    os.umask(0o077)
    args.live.mkdir(mode=0o700, parents=True, exist_ok=False)
    if not asyncio.run(live(cases, digest, source, args.cohort, args.live,
                            trial_type=SourceTrial, fixed_builder=fixed_review, scorer=score)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
