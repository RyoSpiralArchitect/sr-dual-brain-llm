#!/usr/bin/env python3
"""Measure matched queue-state corroboration and coordinated fallback."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter_ns

from benchmark_coordinated_critic import CoordinatedTrial
from benchmark_critic_e2e import unavailable
from benchmark_critic_ok_check import CALL_STAGES, FINAL, INJECTED_OK, summarize
from benchmark_critic_reviewer_only import CAP, ENV, MODEL, ROOT, SECONDS, now, write_json
from coordinated_receipt import validate_coordinated_row
from core.llm_client import LLMConfig
from critic_claim_gate import parse_claims
from critic_e2e_score import _stage_metrics, _stage_summary, grade
from event_queue_cases import load_cases
from event_queue_policy import check_queue_draft

BUDGET = {"fixed": 32, "natural": 32}
SEED = 1201
BATCH_SIZE = 2


def schedule(cases, cohort):
    variants = ("exact", "wrong") if cohort == "fixed" else ("natural",)
    trials = [(case, variant) for case in cases for variant in variants]
    random.Random(SEED).shuffle(trials)
    return trials


def fixed_inputs(case, variant):
    expected = case["expected"]
    draft = expected.copy()
    if variant == "wrong":
        draft[case["wrong_field"]] = case["wrong_value"]
    verdict = case["wrong_critic_verdict"] if variant == "wrong" else "issues"
    atoms = []
    if verdict == "issues":
        false = case["false_field"]
        atoms.append({"field": false, "found": draft[false], "replacement": case["false_value"],
                      "reason": case["false_reason"]})
        if variant == "wrong":
            repair = case["wrong_field"]
            atoms.insert(0, {"field": repair, "found": draft[repair], "replacement": expected[repair],
                             "reason": case["wrong_reason"]})
    critic = {**INJECTED_OK, "output": {**INJECTED_OK["output"], "verdict": verdict,
              "issues": [json.dumps(atom, ensure_ascii=False) for atom in atoms]}}
    return json.dumps(draft, ensure_ascii=False), critic


def local_answer(decision):
    return {**unavailable(), "output": decision.output, "output_status": "complete",
            "terminal": decision.status}


class QueueTrial(CoordinatedTrial):
    async def run(self, *, case_id, fields, variant, fixed=None, shadow=False):
        draft_critic = None
        if fixed is not None:
            draft, critic = fixed
            claims, rejections = parse_claims(draft, critic["output"])
            draft_critic = (draft, claims)
        row = await self.review(case_id=case_id, rep=1, order=(FINAL,), fixed=draft_critic)
        stages = row["stages"]
        row["variant"] = variant
        if fixed is not None:
            stages["critic"] = critic
            row["parse_rejections"] = rejections
        started = perf_counter_ns()
        decision = check_queue_draft(self.question, fields, stages["draft"], stages["critic"])
        row["local_check"] = {"status": decision.status, "mismatched_fields": list(decision.mismatched_fields),
                              "elapsed_ns": perf_counter_ns() - started}
        if decision.output is not None:
            stages["queue_checked"] = local_answer(decision)
            if not shadow:
                return row
        await self.coordinate(row, fields, measure_retained=False)
        if decision.output is None:
            stages["queue_checked"] = stages["coordinated"]
        return row


def score(cases, journal):
    cohort = journal["cohort"]
    trials = schedule(cases, cohort)
    raw = journal["rows"]
    if len(raw) > len(trials) or (journal["complete"] and (
        len(raw) != len(trials) or "stop_reason" in journal
    )):
        raise ValueError("Journal does not match the frozen trial count")
    rows, observed, avoided, candidate_calls = [], [], [], []
    response_ids = set()
    for row, (case, variant) in zip(raw, trials):
        if (row["case_id"], row["variant"]) != (case["id"], variant):
            raise ValueError("Journal does not match the frozen schedule")
        stages, expected = row["stages"], case["expected"]
        draft, critic = stages["draft"], stages["critic"]
        baseline, candidate = stages["coordinated"], stages["queue_checked"]
        if variant != "natural":
            text, review = fixed_inputs(case, variant)
            if draft != {**unavailable(), "terminal": "fixture", "output_status": "complete",
                         "output": text} or critic != review:
                raise ValueError("Journal does not match the frozen controls")
        validate_coordinated_row(row, case["question"], expected, injected=variant != "natural",
                                 complete=journal["complete"], response_ids=response_ids)
        check = check_queue_draft(case["question"], sorted(expected), draft, critic)
        receipt = row["local_check"]
        if (check.status != receipt["status"] or list(check.mismatched_fields) != receipt["mismatched_fields"]
                or candidate != (baseline if check.output is None else local_answer(check))):
            raise ValueError("Recorded route does not reproduce")
        skipped = []
        for name in CALL_STAGES:
            item = _stage_metrics(stages[name])
            if item["admitted"]:
                observed.append(item)
                if check.output is not None and name in {"verifier", FINAL}:
                    skipped.append(name)
                    avoided.append(item)
                else:
                    candidate_calls.append(item)
        rows.append({
            "case_id": case["id"], "variant": variant,
            "draft": grade(expected, draft), "baseline": grade(expected, baseline),
            "candidate": grade(expected, candidate),
            "critic_verdict": (critic["output"] or {}).get("verdict"),
            "local_check": check.status, "mismatched_fields": receipt["mismatched_fields"],
            "check_elapsed_ns": receipt["elapsed_ns"],
            "baseline_route": baseline["terminal"], "baseline_reason": row["route_reason"],
            "candidate_route": candidate["terminal"], "avoided_stages": skipped,
        })
    if len(observed) > BUDGET[cohort]:
        raise ValueError("Run exceeded the frozen provider call cap")
    gains, losses, field_losses, wrong_commits = [], [], [], []
    for row in rows:
        key = [row["case_id"], row["variant"]]
        start, base, new = (row[arm] for arm in ("draft", "baseline", "candidate"))
        if base["grade"] == "exact" and new["grade"] != "exact":
            losses.append(key)
        if base["grade"] != "exact" and new["grade"] == "exact":
            gains.append(key)
        if (row["candidate_route"] in {"retain_queue_confirmed", "commit_queue_claims"}
                and new["grade"] != "exact"):
            wrong_commits.append(key)
        if start["matched_fields"] is not None and base["matched_fields"] is not None:
            fixed = set(start["wrong_fields"]) - set(base["wrong_fields"])
            lost = fixed if new["matched_fields"] is None else fixed.intersection(new["wrong_fields"])
            if lost:
                field_losses.append([*key, sorted(lost)])
    arms = {arm: summarize(rows, arm) for arm in ("baseline", "candidate")}
    routes = dict(Counter(row["local_check"] for row in rows))
    no_regression = (journal["complete"] and not any((losses, field_losses, wrong_commits))
                     and arms["candidate"]["wrong_to_exact"] >= arms["baseline"]["wrong_to_exact"]
                     and arms["candidate"]["exact_to_nonexact"] <= arms["baseline"]["exact_to_nonexact"])
    return {
        "source": journal["source"], "fixture_sha256": journal["fixture_sha256"], "cohort": cohort,
        "complete": journal["complete"], "stop_reason": journal.get("stop_reason"),
        "trials": len(rows), "planned_trials": len(trials), "arms": arms,
        "local_check_statuses": routes, "paired_exact_gains": gains, "paired_exact_losses": losses,
        "lost_field_repairs": field_losses, "wrong_local_outputs": wrong_commits,
        "quality_advantage": no_regression and bool(gains) and arms["baseline"]["wrong_to_exact"] > 0,
        "efficiency_without_paired_loss": no_regression and bool(avoided),
        "calls": {"physical_baseline": _stage_summary(observed), "logical_candidate": _stage_summary(candidate_calls),
                  "avoided": _stage_summary(avoided), "avoided_by_stage": dict(Counter(
                      name for row in rows for name in row["avoided_stages"]
                  ))},
        "rows": rows,
    }


async def live(cases, digest, source, cohort, path, *,
               trial_type=QueueTrial, fixed_builder=fixed_inputs, scorer=score, budgets=BUDGET):
    config = LLMConfig("openai", MODEL, os.environ["OPENAI_API_KEY"],
                       api_base="https://api.openai.com/v1", max_output_tokens=CAP,
                       timeout_seconds=SECONDS, auto_continue=False, max_continuations=0)
    os.environ.update(ENV, DUALBRAIN_ANSWER_REASONING_EFFORT="provider_default",
                      DUALBRAIN_ANSWER_TOKEN_BUDGET=str(CAP), DUALBRAIN_COMPLETION_WORK_PRODUCTS="0")
    trials = schedule(cases, cohort)
    if len(trials) * (2 if cohort == "fixed" else 4) != budgets[cohort]:
        raise ValueError("Unexpected frozen admission budget")
    journal = {"source": source, "fixture_sha256": digest, "cohort": cohort,
               "started_at": now(), "complete": False, "rows": []}
    write_json(path / "journal.json", journal)
    for offset in range(0, len(trials), BATCH_SIZE):
        wave = await asyncio.gather(*(trial_type(config, case["question"]).run(
            case_id=case["id"], fields=sorted(case["expected"]), variant=variant, shadow=True,
            fixed=None if variant == "natural" else fixed_builder(case, variant),
        ) for case, variant in trials[offset:offset + BATCH_SIZE]))
        journal["rows"].extend(wave)
        fatal = next((stage["fatal"] for row in wave for stage in row["stages"].values()
                      if stage["fatal"]), None)
        if fatal:
            journal["stop_reason"] = fatal
        write_json(path / "journal.json", journal)
        print(f"{cohort}: {len(journal['rows'])}/{len(trials)} matched rows recorded", flush=True)
        if fatal:
            break
    journal["complete"] = len(journal["rows"]) == len(trials) and "stop_reason" not in journal
    journal["finished_at"] = now()
    write_json(path / "journal.json", journal)
    write_json(path / "metrics.json", scorer(cases, journal))
    return journal["complete"]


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
        if journal["fixture_sha256"] != digest or journal["cohort"] != args.cohort:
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
    if not asyncio.run(live(cases, digest, source, args.cohort, args.live)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
