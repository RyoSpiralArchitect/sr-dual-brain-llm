"""Exercise live policy selection with native stages on a scripted provider."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
import benchmark_queue_matched as bench
from core.llm_client import LLMClient
from core.models import RightBrainModel, _RIGHT_CRITIC_GUARDRAILS
from critic_claim_gate import VERIFIER_SYSTEM
from offline_provider_guard import forbid_provider_network
from queue_matched_cases import load_cases
from queue_matched_score import score
from benchmark_critic_ok_check import INJECTED_OK
from event_queue_cases import RULES, FOOTER


@pytest.mark.parametrize("phase,recognized", [
    ("Once all events in every consecutive block of equal-timestamp events have been processed,",
     {bench.WORDING_POLICY, bench.ARCHIVED_TRANSFER_POLICY}),
    ("Once every event in every consecutive equal-time group has run,", {bench.ARCHIVED_TRANSFER_POLICY}),
    ("Once all events in a consecutive block of equal-timestamp events have been processed,",
     {bench.TRANSFER_POLICY, bench.RETAIN_INCOMPLETE_POLICY, bench.VERIFIER_JSON_POLICY,
      bench.FIELD_RECONCILIATION_POLICY, bench.RULE_READING_POLICY}),
])
def test_journal_policy_id_selects_the_frozen_scope(phase, recognized):
    question = RULES.replace("Before every event", phase) + "\n\n1 put x 0 1\n2 serve\n\n" + FOOTER
    draft = {"output_status": "complete", "output": json.dumps(dict(served="x", successes=1, expired=0, ignored=0, pending=0))}
    for policy, trial in bench.TRIAL_BY_POLICY.items():
        decision = trial.candidate_check(question, bench.FIELDS, draft, INJECTED_OK)
        assert (decision.output is not None) == (policy in recognized), policy


@pytest.mark.asyncio
@pytest.mark.parametrize("exact_rules", [False, True])
async def test_live_journals_and_rescores_the_active_policy(monkeypatch, tmp_path, exact_rules):
    cases, digest = load_cases()
    prompts = []
    draft = dict(served="", successes=0, expired=0, ignored=0, pending=0)

    async def scripted_response(self, url, payload, headers, *, timeout_seconds=None):
        system, question = (msg["content"] for msg in payload["messages"])
        prompts.append(question)
        if system.startswith(_RIGHT_CRITIC_GUARDRAILS):
            result = {"verdict": "ok", "issues": [], "fixes": []}
        elif system == VERIFIER_SYSTEM:
            result = {"fields": []}
        else:
            result = draft
        return {"id": f"scripted-{len(prompts)}", "model": bench.MODEL,
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result)}}]}

    monkeypatch.setattr(LLMClient, "_post_json", scripted_response)
    env = {**bench.ENV, "OPENAI_API_KEY": "scripted", "DUALBRAIN_ANSWER_REASONING_EFFORT": bench.EFFORT,
           "DUALBRAIN_ANSWER_TOKEN_BUDGET": str(bench.CAP), "DUALBRAIN_COMPLETION_WORK_PRODUCTS": "0"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with forbid_provider_network():
        options = {"policy": bench.EXACT_POLICY} if exact_rules else {}
        assert await bench.live(cases, digest, "scripted", tmp_path, **options)
        journal = json.loads((tmp_path / "journal.json").read_bytes())
        assert journal["queue_policy"] == (bench.EXACT_POLICY if exact_rules else bench.WORDING_POLICY)
        metrics = json.loads((tmp_path / "metrics.json").read_bytes())
        assert score(cases, journal) == metrics
        assert metrics["profile_mismatches"] == []
        assert metrics["calls"]["candidate"]["admissions"] == (28 if exact_rules else 24)
        for case in cases:
            assert prompts.count(case["question"]) == 1
            if case["group"] == "paraphrase":
                row = next(row for row in journal["rows"] if row["case_id"] == case["id"])
                assert bool(row["stages"]["verifier"]["admission"]) is exact_rules
                assert len(row["revisions"]) == (3 if exact_rules else 1)
        journal["queue_policy"] = "unknown"
        with pytest.raises(ValueError, match="Unknown queue policy"):
            score(cases, journal)


@pytest.mark.asyncio
async def test_service_catches_a_wrong_fifo_sequence_after_external_ok(monkeypatch):
    monkeypatch.setenv("DUALBRAIN_CRITIC_MICRO_FALLBACK", "1")
    monkeypatch.setenv("DUALBRAIN_CRITIC_MICRO_SANITY_OVERRIDE", "1")
    monkeypatch.setattr("core.models.load_llm_config", lambda *args: None)
    model = RightBrainModel()
    complete = AsyncMock(return_value='{"verdict":"ok","issues":[],"fixes":[]}')
    model._llm_client = SimpleNamespace(complete=complete)
    model.llm_config = SimpleNamespace(timeout_seconds=24)
    cases, _ = load_cases()
    case = next(case for case in cases if case["id"] == "budget_fifo_tail_reworded")
    draft = json.dumps({**case["expected"], "served": ""})
    result = await model.criticise_reasoning("fifo", case["question"], draft)
    complete.assert_awaited_once()
    assert result["critic_external_review_valid"] and result["critic_kind"] == "micro_sanity_override"
    assert result["verdict"] == "issues"
    assert len(result["fixes"]) == 1
    assert "served" in result["fixes"][0] and case["expected"]["served"] in result["fixes"][0]
