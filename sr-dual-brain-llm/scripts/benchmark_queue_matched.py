#!/usr/bin/env python3
"""Compare the queue collaboration policy with iterative solo revision at a matched call budget."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

from benchmark_critic_reviewer_only import CAP, ENV, MODEL, ROOT, SECONDS, now, write_json
from benchmark_event_queue_check import BATCH_SIZE, CALL_STAGES, FINAL, local_answer, schedule
from benchmark_queue_order import QueueOrderTrial
from core.llm_client import LLMConfig
from offline_provider_guard import forbid_provider_network

EFFORT = "medium"
FIELDS = ("expired", "ignored", "pending", "served", "successes")
SELF_REFINE_NOTE = (
    "Independently solve the original task again, tracing its rules and actions. "
    "Check each requested field against your draft. Keep correct values, fix any errors, "
    "and return your best final answer in the requested format."
)
MAX_PHYSICAL_CALLS = 70
EXACT_POLICY = "exact-v1"
WORDING_POLICY = "bounded-wording-v1"


def next_revision_input(previous, revision):
    """Continue from the most recent complete answer, including a natively retained draft."""
    return revision if revision["output_status"] == "complete" else previous


def row_stop_reason(row):
    for name in CALL_STAGES:
        if row["stages"][name]["fatal"]:
            return row["stages"][name]["fatal"]
    return next((stage["fatal"] for stage in row["revisions"] if stage["fatal"]), None)


def require_admission(stage, name):
    if not stage["admission"] and not stage["fatal"]:
        stage["fatal"] = f"missing_{name}_admission"
    return stage


class MatchedTrial(QueueOrderTrial):
    effort = EFFORT

    async def stage(self, name, *, draft=None, note=None):
        result = await super().stage(name, draft=draft, note=note)
        return require_admission(result, name)

    async def verify(self, fields):
        return require_admission(await super().verify(fields), "verifier")

    async def run_pair(self, case_id):
        row = await self.review(case_id=case_id, rep=1, order=(FINAL,))
        row["variant"] = "natural"
        row["revisions"] = []
        stages = row["stages"]
        draft = stages["draft"]
        started = perf_counter_ns()
        decision = self.candidate_check(self.question, FIELDS, draft, stages["critic"])
        row["local_check"] = {
            "status": decision.status, "rule_profile": decision.rule_profile,
            "mismatched_fields": list(decision.mismatched_fields),
            "elapsed_ns": perf_counter_ns() - started,
        }
        if decision.output is None:
            await self.coordinate(row, FIELDS, measure_retained=False)
            stages["candidate"] = stages["coordinated"]
        else:
            stages["candidate"] = local_answer(decision)

        if row_stop_reason(row):
            return row
        # Only the number of admitted downstream calls is shared with solo revision.
        current = draft
        slots = sum(bool(stages[name]["admission"]) for name in CALL_STAGES if name != "draft")
        for _ in range(slots):
            revision = await self.stage("revision", draft=current, note=SELF_REFINE_NOTE)
            row["revisions"].append(revision)
            if revision["fatal"]:
                break
            current = next_revision_input(current, revision)
        return row


class QueueWordingTrial(MatchedTrial):
    rule_wording = True


TRIAL_BY_POLICY = {EXACT_POLICY: MatchedTrial, WORDING_POLICY: QueueWordingTrial}


async def live(cases, digest, source, path, *, policy=WORDING_POLICY):
    from queue_matched_score import score

    trial_type = TRIAL_BY_POLICY[policy]
    trials = schedule(cases, "natural")
    if len(trials) * (2 * len(CALL_STAGES) - 1) != MAX_PHYSICAL_CALLS:
        raise ValueError("Unexpected cohort size for the frozen physical admission limit")
    config = LLMConfig("openai", MODEL, os.environ["OPENAI_API_KEY"],
                       api_base="https://api.openai.com/v1", max_output_tokens=CAP,
                       timeout_seconds=SECONDS, auto_continue=False, max_continuations=0)
    os.environ.update(ENV, DUALBRAIN_ANSWER_REASONING_EFFORT=EFFORT,
                      DUALBRAIN_ANSWER_TOKEN_BUDGET=str(CAP), DUALBRAIN_COMPLETION_WORK_PRODUCTS="0")
    journal = {"source": source, "fixture_sha256": digest, "cohort": "natural", "queue_policy": policy,
               "started_at": now(), "complete": False, "rows": []}
    write_json(path / "journal.json", journal)
    for offset in range(0, len(trials), BATCH_SIZE):
        wave = await asyncio.gather(*(
            trial_type(config, case["question"]).run_pair(case["id"])
            for case, _ in trials[offset:offset + BATCH_SIZE]
        ))
        journal["rows"].extend(wave)
        fatal = next((reason for row in wave if (reason := row_stop_reason(row))), None)
        if fatal:
            journal["stop_reason"] = fatal
        write_json(path / "journal.json", journal)
        print(f"{len(journal['rows'])}/{len(trials)} matched pairs recorded", flush=True)
        if fatal:
            break
    journal["finished_at"] = now()
    journal["complete"] = len(journal["rows"]) == len(trials) and "stop_reason" not in journal
    write_json(path / "journal.json", journal)
    with forbid_provider_network():
        write_json(path / "metrics.json", score(cases, journal))
    return journal["complete"]


def main():
    from queue_matched_cases import load_cases
    from queue_matched_score import score

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live", type=Path, metavar="NEW_PRIVATE_DIRECTORY")
    modes.add_argument("--score", type=Path, metavar="JOURNAL")
    parser.add_argument("--exact-rules", action="store_true", help="use the original exact-wording policy for a live run")
    args = parser.parse_args()
    if args.exact_rules and args.score:
        parser.error("--exact-rules applies only to --live; replay uses the journal's policy")
    cases, digest = load_cases()
    if args.score:
        with forbid_provider_network():
            journal = json.loads(args.score.read_bytes())
            if journal["fixture_sha256"] != digest or journal["cohort"] != "natural":
                raise SystemExit("Journal does not match frozen input")
            print(json.dumps(score(cases, journal), ensure_ascii=False, indent=2))
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not configured")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip():
        raise SystemExit("Freeze the experiment in a clean commit before running")
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    os.umask(0o077)
    args.live.mkdir(mode=0o700, parents=True, exist_ok=False)
    if not asyncio.run(live(cases, digest, source, args.live,
                            policy=EXACT_POLICY if args.exact_rules else WORDING_POLICY)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
