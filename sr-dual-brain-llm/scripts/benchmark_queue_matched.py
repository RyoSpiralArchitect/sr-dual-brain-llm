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

from benchmark_critic_reviewer_only import CAP, ENV, MODEL, ROOT, SECONDS, canonical, now, sha, write_json
from benchmark_event_queue_check import BATCH_SIZE, CALL_STAGES, FINAL, local_answer, schedule
from benchmark_queue_order import QueueOrderTrial
from core.llm_client import LLMConfig
from offline_provider_guard import forbid_provider_network
from queue_run_evidence import QueueRunEvidence
from queue_verifier_response import normalize_verifier_response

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
ARCHIVED_TRANSFER_POLICY = "bounded-wording-v2-transfer"
TRANSFER_POLICY = "bounded-wording-v3-transfer"
TRANSFER_POLICIES = (ARCHIVED_TRANSFER_POLICY, TRANSFER_POLICY)
RETAIN_INCOMPLETE_POLICY = "bounded-wording-v3-retain-incomplete"
VERIFIER_JSON_POLICY = "bounded-wording-v3-verifier-json"
VERIFIER_JSON_CAP = 80
FIELD_RECONCILIATION_POLICY = "bounded-queue-field-reconciliation"
RULE_READING_POLICY = "bounded-queue-blind-rule-read-v1"
# The four never-admitted rows at the end of the interrupted first rule panel.
RULE_TAIL_SHA256 = "2a7177ec6c28b8ac44bccdc6fdbea910c865c3e05de0916d8109830d3d970a31"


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
    evidence = None

    def make_client(self, name):
        client = super().make_client(name)
        if self.evidence is not None:
            self.call_count += 1
            prefix = f"{self.schedule_index:02d}-{self.call_count:02d}"

            def checkpoint(phase, receipt):
                self.evidence.write(f"{prefix}-{phase}.json", {
                    "case_id": self.case_id, "stage": name, "phase": phase, "receipt": receipt,
                })

            client.record_receipt = checkpoint
        return client

    async def record_pair(self, index, case_id, evidence):
        self.schedule_index, self.case_id = index, case_id
        self.evidence, self.call_count = evidence, 0
        row = await self.run_pair(case_id)
        evidence.write(f"{index:02d}-row.json", row)
        return row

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
    archived_group_scope = True


class QueueTransferTrial(QueueWordingTrial):
    wording_extension = True
    archived_group_scope = False

    async def run_pair(self, case_id):
        from queue_transfer_stages import record_previous_route

        row = await super().run_pair(case_id)
        await record_previous_route(self, row)
        return row


class ArchivedQueueTransferTrial(QueueTransferTrial):
    archived_group_scope = True


class QueueIncompleteRetentionTrial(QueueWordingTrial):
    wording_extension = True
    archived_group_scope = False
    retain_incomplete_without_approval = True

    async def run_pair(self, case_id):
        from queue_incomplete_retention_score import record_previous_regeneration

        row = await super().run_pair(case_id)
        await record_previous_regeneration(self, row)
        return row


class QueueVerifierJSONTrial(QueueWordingTrial):
    wording_extension = True
    archived_group_scope = False

    verifier_normalizer = staticmethod(normalize_verifier_response)

    async def run_pair(self, case_id):
        from queue_verifier_json_score import record_strict_regeneration

        row = await super().run_pair(case_id)
        await record_strict_regeneration(self, row)
        return row


class QueueReconciliationTrial(QueueWordingTrial):
    wording_extension = True
    archived_group_scope = False
    extended_semantics = True
    verifier_normalizer = staticmethod(normalize_verifier_response)
    reconcile_queue_fields = True


class QueueRuleReadingTrial(QueueReconciliationTrial):
    """Acquire the original trial and at most one independent rule-only call."""

    def make_client(self, name):
        if self.evidence is not None and self.call_count >= 8:
            raise RuntimeError("Rule comparison exceeds the physical cap")
        client = super().make_client(name)
        client.stop_on_transport_error = True
        return client

    async def run_pair(self, case_id):
        from queue_rule_arms import deliver_arms
        from queue_rule_reader import RULE_SYSTEM, requested_read, rule_prompt

        row = await super().run_pair(case_id)
        if not row_stop_reason(row):
            parsed = requested_read(self.question, FIELDS, row)
            if parsed is not None:
                stage = await self.independent_call("rule_check", rule_prompt(parsed), RULE_SYSTEM)
                row["rule_check"] = require_admission(stage, "rule_check")
            if not experiment_stop_reason(row, RULE_READING_POLICY):
                row["rule_deliveries"] = deliver_arms(self.question, row["stages"], parsed, row.get("rule_check"))
        return row


TRIAL_BY_POLICY = {
    RULE_READING_POLICY: QueueRuleReadingTrial,
    FIELD_RECONCILIATION_POLICY: QueueReconciliationTrial,
    VERIFIER_JSON_POLICY: QueueVerifierJSONTrial,
    RETAIN_INCOMPLETE_POLICY: QueueIncompleteRetentionTrial,
    EXACT_POLICY: MatchedTrial, WORDING_POLICY: QueueWordingTrial, TRANSFER_POLICY: QueueTransferTrial,
    ARCHIVED_TRANSFER_POLICY: ArchivedQueueTransferTrial,
}


def experiment_stop_reason(row, policy):
    reason = row_stop_reason(row)
    if reason:
        return reason
    if policy == RULE_READING_POLICY and row.get("rule_check", {}).get("fatal"):
        return "rule_check:" + row["rule_check"]["fatal"]
    if policy in (RETAIN_INCOMPLETE_POLICY, VERIFIER_JSON_POLICY):
        from queue_incomplete_retention_score import old_regeneration_stop_reason

        return old_regeneration_stop_reason(row)
    if policy in TRANSFER_POLICIES:
        from queue_transfer_stages import shadow_stop_reason

        return shadow_stop_reason(row)
    return None


async def live(cases, digest, source, path, *, policy=WORDING_POLICY):
    settings = {**ENV, "DUALBRAIN_ANSWER_REASONING_EFFORT": EFFORT,
                "DUALBRAIN_ANSWER_TOKEN_BUDGET": str(CAP), "DUALBRAIN_COMPLETION_WORK_PRODUCTS": "0"}
    previous = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        return await _run_pairs(cases, digest, source, path, policy)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


async def _run_pairs(cases, digest, source, path, policy):
    from queue_matched_score import score

    trial_type = TRIAL_BY_POLICY[policy]
    trials = schedule(cases, "natural")
    tail = (policy == RULE_READING_POLICY and len(trials) == 4
            and digest == RULE_TAIL_SHA256 == sha(canonical(cases)))
    if not tail and len(trials) * (2 * len(CALL_STAGES) - 1) != MAX_PHYSICAL_CALLS:
        raise ValueError("Unexpected cohort size for the frozen physical admission limit")
    config = LLMConfig("openai", MODEL, os.environ["OPENAI_API_KEY"],
                       api_base="https://api.openai.com/v1", max_output_tokens=CAP,
                       timeout_seconds=SECONDS, auto_continue=False, max_continuations=0)
    journal = {"source": source, "fixture_sha256": digest, "cohort": "natural", "queue_policy": policy,
               "started_at": now(), "complete": False, "rows": []}
    evidence = QueueRunEvidence(path)
    write_json(path / "journal.json", journal)
    for offset in range(0, len(trials), BATCH_SIZE):
        tasks = [
            asyncio.create_task(trial_type(config, case["question"]).record_pair(index, case["id"], evidence))
            for index, (case, _) in enumerate(trials[offset:offset + BATCH_SIZE], start=offset)
        ]
        try:
            wave = await asyncio.gather(*tasks)
        except BaseException as exc:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # The scorer consumes a schedule prefix; completed later siblings
            # already have their complete, individually indexed row on disk.
            prefix = []
            for task in tasks:
                if task.cancelled() or task.exception() is not None:
                    break
                prefix.append(task.result())
            journal["rows"].extend(prefix)
            fatal = next((reason for row in prefix if (reason := experiment_stop_reason(row, policy))), None)
            if fatal:
                journal["stop_reason"] = fatal
            journal["interrupted"] = {"wave_offset": offset, "type": type(exc).__name__, "at": now()}
            write_json(path / "journal.json", journal)
            raise
        journal["rows"].extend(wave)
        fatal = next((reason for row in wave if (reason := experiment_stop_reason(row, policy))), None)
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
    from queue_matched_cases import load_cases as load_matched_cases
    from queue_transfer_cases import load_cases as load_transfer_cases
    from queue_matched_score import score

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live", type=Path, metavar="NEW_PRIVATE_DIRECTORY")
    modes.add_argument("--score", type=Path, metavar="JOURNAL")
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--exact-rules", dest="live_policy", action="store_const", const=EXACT_POLICY,
                          help="use exact wording on the original cohort")
    policies.add_argument("--transfer", dest="live_policy", action="store_const", const=TRANSFER_POLICY,
                          help="run the extended grammar on the fresh transfer cohort")
    policies.add_argument("--reconcile-fields", dest="live_policy", action="store_const",
                          const=FIELD_RECONCILIATION_POLICY,
                          help="use extended source semantics and field reconciliation on the transfer cohort")
    args = parser.parse_args()
    if args.live_policy and args.score:
        parser.error("policy selection applies only to --live; replay uses the journal's policy")
    journal = json.loads(args.score.read_bytes()) if args.score else None
    policy = journal.get("queue_policy", EXACT_POLICY) if journal is not None else args.live_policy or WORDING_POLICY
    cases, digest = load_transfer_cases() if policy in (*TRANSFER_POLICIES, FIELD_RECONCILIATION_POLICY) else load_matched_cases()
    if args.score:
        with forbid_provider_network():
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
    if not asyncio.run(live(cases, digest, source, args.live, policy=policy)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
