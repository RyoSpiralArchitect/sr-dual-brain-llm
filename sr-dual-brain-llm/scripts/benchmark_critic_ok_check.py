#!/usr/bin/env python3
"""Compare matched coordinated answers with and without an independent OK check."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
from time import perf_counter_ns

from benchmark_coordinated_critic import CoordinatedTrial
from benchmark_critic_e2e import unavailable
from benchmark_critic_reviewer_only import CAP, ENV, MODEL, ROOT, SECONDS, now, write_json
from core.llm_client import LLMConfig
from critic_e2e_score import _stage_metrics, _stage_summary, grade
from ok_check_cases import load_cases
from ok_check_policy import check_ok_draft

SEED = 3011
REPS = 2
BATCH_SIZE = 2
FINAL = "verified_regenerate"
CALL_STAGES = ("draft", "critic", "verifier", FINAL)
MAX_ADMISSIONS = 96
MAX_FORCED_ADMISSIONS = 12
INJECTED_OK = {**unavailable(), "terminal": "returned", "output_status": "ok", "output": {
    "verdict": "ok", "issues": [], "fixes": [], "critic_kind": "external",
    "critic_status": "ok", "critic_review_valid": True, "critic_external_review_valid": True,
    "critic_validation": {"initial": {"status": "ok", "error_type": None}, "repair": None},
}}


def plan(cases, *, forced=False):
    if forced:
        yield from ((case, 1) for case in cases if case["domain"] == "sql")
        return
    rng = random.Random(SEED)
    for rep in range(1, REPS + 1):
        subjects = list(cases)
        rng.shuffle(subjects)
        for case in subjects:
            yield case, rep


def checked_answer(draft):
    return {**unavailable(), "output": draft["output"], "output_status": "complete",
            "terminal": "retain_locally_checked"}


class CheckedTrial(CoordinatedTrial):
    async def run(self, *, case_id, fields, rep, shadow=False, injected_draft=None):
        fixed = (injected_draft, []) if injected_draft is not None else None
        row = await self.review(case_id=case_id, rep=rep, order=(FINAL,), fixed=fixed)
        stages = row["stages"]
        if fixed is not None:
            stages["critic"] = INJECTED_OK
        draft, critic = stages["draft"], stages["critic"]
        started = perf_counter_ns()
        check = check_ok_draft(self.question, fields, draft, critic)
        row["local_check"] = {"status": check.status, "mismatched_fields": list(check.mismatched_fields),
                              "elapsed_ns": perf_counter_ns() - started}
        if check.retain:
            # Commit this output before the benchmark retrieves the baseline.
            stages["local_checked"] = checked_answer(draft)
            if not shadow:
                return row
        await self.coordinate(row, fields, measure_retained=False)
        if not check.retain:
            stages["local_checked"] = stages["coordinated"]
        return row


def score(cases, journal):
    forced = journal.get("cohort") == "forced_ok"
    trials = list(plan(cases, forced=forced))
    rows = journal["rows"]
    if len(rows) > len(trials) or (journal["complete"] and len(rows) != len(trials)):
        raise ValueError("Journal does not match the frozen trial count")
    if journal["complete"] and "stop_reason" in journal:
        raise ValueError("A stopped journal cannot qualify")
    outcomes = []
    physical_calls, candidate_calls, avoided_calls = [], [], []
    for row, (case, rep) in zip(rows, trials):
        if (row["case_id"], row["rep"]) != (case["id"], rep):
            raise ValueError("Journal order does not match the frozen schedule")
        stages, expected = row["stages"], case["expected"]
        draft, critic = stages["draft"], stages["critic"]
        if forced and (draft["terminal"] != "fixture" or draft["admission"]
                       or draft["output"] != json.dumps(plant_error(expected)) or critic != INJECTED_OK):
            raise ValueError("Forced control does not match the frozen draft and verdict")
        check = check_ok_draft(case["question"], sorted(expected), draft, critic)
        receipt = row["local_check"]
        if (receipt["status"] != check.status
                or receipt["mismatched_fields"] != list(check.mismatched_fields)):
            raise ValueError("Local check does not reproduce")
        baseline, candidate = stages["coordinated"], stages["local_checked"]
        if candidate != (checked_answer(draft) if check.retain else baseline):
            raise ValueError("Candidate did not keep the draft or match the existing route")
        if journal["complete"] and (baseline["terminal"] == "not_attempted" or any(
            stages[name]["fatal"] for name in CALL_STAGES
        )):
            raise ValueError("Complete comparison lacks a baseline route")
        if stages[FINAL]["admission"] and baseline["terminal"] == "retain_confirmed":
            raise ValueError("Retained baseline draft admitted an unnecessary final call")
        avoided = []
        for name in CALL_STAGES:
            measured = _stage_metrics(stages[name])
            if measured["admitted"]:
                physical_calls.append(measured)
                if check.retain and name in {"verifier", FINAL}:
                    avoided_calls.append(measured)
                    avoided.append(name)
                else:
                    candidate_calls.append(measured)
        outcomes.append({
            "case_id": case["id"], "rep": rep, "domain": case["domain"],
            "local_check": check.status, "mismatched_fields": receipt["mismatched_fields"],
            "check_elapsed_ns": receipt["elapsed_ns"],
            "draft": grade(expected, draft), "baseline": grade(expected, baseline),
            "candidate": grade(expected, candidate),
            "baseline_route": baseline["terminal"], "candidate_route": candidate["terminal"],
            "baseline_reason": row["route_reason"], "avoided_stages": avoided,
            "fatal_stages": {name: stages[name]["fatal"] for name in CALL_STAGES if stages[name]["fatal"]},
        })
    if len(physical_calls) > (MAX_FORCED_ADMISSIONS if forced else MAX_ADMISSIONS):
        raise ValueError("Journal exceeded the frozen provider call cap")
    totals = {arm: summarize(outcomes, arm) for arm in ("baseline", "candidate")}
    losses, repairs_lost, field_repairs_lost, wrong_retains, gains = [], [], [], [], []
    for outcome in outcomes:
        key = [outcome["case_id"], outcome["rep"]]
        start, base, new = (outcome[arm] for arm in ("draft", "baseline", "candidate"))
        if base["grade"] == "exact" and new["grade"] != "exact":
            losses.append(key)
            if start["grade"] == "semantic_wrong":
                repairs_lost.append(key)
        if base["grade"] != "exact" and new["grade"] == "exact":
            gains.append(key)
        if outcome["candidate_route"] == "retain_locally_checked" and new["grade"] != "exact":
            wrong_retains.append(key)
        if start["matched_fields"] is not None and base["matched_fields"] is not None:
            fixed = set(start["wrong_fields"]) - set(base["wrong_fields"])
            lost = fixed if new["matched_fields"] is None else fixed.intersection(new["wrong_fields"])
            if lost:
                field_repairs_lost.append([*key, sorted(lost)])
    both_draft_grades = totals["baseline"]["wrong_drafts"] > 0 and totals["baseline"]["exact_drafts"] > 0
    qualified = (journal["complete"] and both_draft_grades and bool(avoided_calls)
                 and totals["baseline"]["wrong_to_exact"] > 0
                 and not any((losses, field_repairs_lost, wrong_retains)))
    result = {
        "source": journal["source"], "fixture_sha256": journal["fixture_sha256"],
        "sqlite_version": journal["sqlite_version"],
        "complete": journal["complete"], "stop_reason": journal.get("stop_reason"),
        "trials": len(outcomes), "planned_trials": len(trials), "arms": totals,
        "local_check_statuses": dict(Counter(row["local_check"] for row in outcomes)),
        "paired_exact_losses": losses, "paired_exact_gains": gains, "lost_exact_repairs": repairs_lost,
        "lost_field_repairs": field_repairs_lost, "wrong_local_retains": wrong_retains,
        "calls": {"physical_baseline": _stage_summary(physical_calls),
                  "logical_candidate": _stage_summary(candidate_calls),
                  "avoided": _stage_summary(avoided_calls),
                  "avoided_by_stage": dict(Counter(
                      name for row in outcomes for name in row["avoided_stages"]
                  ))},
        "qualified_on_this_cohort": qualified, "rows": outcomes,
    }
    if forced:
        result["cohort"] = "forced_ok"
    return result


def summarize(rows, arm):
    return {
        "exact_finals": sum(row[arm]["grade"] == "exact" for row in rows),
        "wrong_drafts": sum(row["draft"]["grade"] == "semantic_wrong" for row in rows),
        "wrong_to_exact": sum(row["draft"]["grade"] == "semantic_wrong" and row[arm]["grade"] == "exact"
                              for row in rows),
        "exact_drafts": sum(row["draft"]["grade"] == "exact" for row in rows),
        "exact_to_nonexact": sum(row["draft"]["grade"] == "exact" and row[arm]["grade"] != "exact"
                                for row in rows),
        "draft_grades": dict(Counter(row["draft"]["grade"] for row in rows)),
        "final_grades": dict(Counter(row[arm]["grade"] for row in rows)),
    }


def plant_error(exact):
    first = next(iter(exact))
    if type(exact[first]) is not int:
        raise ValueError("The frozen defect requires an integer")
    return {**exact, first: exact[first] + 1}


def local_controls(cases):
    outcomes = []
    for case in cases:
        if case["domain"] != "sql":
            continue
        exact = case["expected"]
        for label, answer in (("exact", exact), ("wrong", plant_error(exact))):
            draft = {**unavailable(), "output_status": "complete", "output": json.dumps(answer)}
            check = check_ok_draft(case["question"], sorted(exact), draft, INJECTED_OK)
            if check.retain and label == "wrong":
                raise ValueError(f"Wrong forced-OK draft retained: {case['id']}")
            outcomes.append({"case_id": case["id"], "draft": label, "status": check.status,
                             "mismatched_fields": list(check.mismatched_fields)})
    return outcomes


async def live(cases, digest, source, path, *, forced=False):
    config = LLMConfig("openai", MODEL, os.environ["OPENAI_API_KEY"],
                       api_base="https://api.openai.com/v1", max_output_tokens=CAP,
                       timeout_seconds=SECONDS, auto_continue=False, max_continuations=0)
    os.environ.update(ENV, DUALBRAIN_ANSWER_REASONING_EFFORT="provider_default",
                      DUALBRAIN_ANSWER_TOKEN_BUDGET=str(CAP), DUALBRAIN_COMPLETION_WORK_PRODUCTS="0")
    trials = list(plan(cases, forced=forced))
    budget = MAX_FORCED_ADMISSIONS if forced else MAX_ADMISSIONS
    if len(trials) * (2 if forced else len(CALL_STAGES)) != budget:
        raise ValueError("Unexpected frozen admission budget")
    journal = {"source": source, "fixture_sha256": digest, "sqlite_version": sqlite3.sqlite_version,
               "started_at": now(), "complete": False, "rows": []}
    if forced:
        journal["cohort"] = "forced_ok"
    write_json(path / "journal.json", journal)
    for offset in range(0, len(trials), BATCH_SIZE):
        wave = await asyncio.gather(*(CheckedTrial(config, case["question"]).run(
            case_id=case["id"], fields=sorted(case["expected"]), rep=rep, shadow=True,
            injected_draft=json.dumps(plant_error(case["expected"])) if forced else None,
        ) for case, rep in trials[offset:offset + BATCH_SIZE]))
        journal["rows"].extend(wave)
        fatal = next((stage["fatal"] for row in wave for stage in row["stages"].values()
                      if stage["fatal"]), None)
        if fatal:
            journal["stop_reason"] = fatal
        write_json(path / "journal.json", journal)
        print(f"{len(journal['rows'])}/{len(trials)} matched rows recorded", flush=True)
        if fatal:
            break
    journal["complete"] = len(journal["rows"]) == len(trials) and "stop_reason" not in journal
    journal["finished_at"] = now()
    write_json(path / "journal.json", journal)
    write_json(path / "metrics.json", score(cases, journal))
    return journal["complete"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live", type=Path, metavar="NEW_PRIVATE_DIRECTORY")
    modes.add_argument("--live-forced-ok", type=Path, metavar="NEW_PRIVATE_DIRECTORY")
    modes.add_argument("--score", type=Path, metavar="JOURNAL")
    modes.add_argument("--controls", action="store_true", help="Check local injected-OK controls")
    args = parser.parse_args()
    cases, digest = load_cases()
    if args.controls:
        print(json.dumps(local_controls(cases), ensure_ascii=False, indent=2))
        return
    if args.score:
        journal = json.loads(args.score.read_bytes())
        if journal["fixture_sha256"] != digest:
            raise SystemExit("Journal does not match the frozen input")
        print(json.dumps(score(cases, journal), ensure_ascii=False, indent=2))
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not configured")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip():
        raise SystemExit("Freeze the fixtures and protocol in a clean commit before running")
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    os.umask(0o077)
    path = args.live or args.live_forced_ok
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    if not asyncio.run(live(cases, digest, source, path, forced=args.live_forced_ok is not None)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
