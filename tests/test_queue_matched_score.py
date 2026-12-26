"""Replay the real matched-benchmark entry points against scripted wire responses."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_reviewer_only import CAP, ENV, MODEL, SECONDS, canonical, sha
from benchmark_event_queue_check import schedule
from benchmark_queue_matched import EFFORT, MatchedTrial, SELF_REFINE_NOTE
from core.llm_client import LLMClient, LLMConfig
from core.models import _INTEGRATION_GUARDRAILS, _SYSTEM_GUARDRAILS
from critic_claim_gate import VERIFIER_SYSTEM
from queue_matched_cases import load_cases
from queue_matched_score import score


@pytest.mark.asyncio
async def test_replay_matches_caps_shared_draft_and_blind_revision_chain(monkeypatch):
    available, _ = load_cases()
    cases = [next(case for case in available if case["group"] == group)
             for group in ("canonical", "unsupported")]
    identifier = 0
    for key, value in {**ENV, "DUALBRAIN_ANSWER_REASONING_EFFORT": EFFORT,
                       "DUALBRAIN_ANSWER_TOKEN_BUDGET": str(CAP)}.items():
        monkeypatch.setenv(key, value)

    async def scripted_response(self, url, payload, headers, *, timeout_seconds=None):
        nonlocal identifier
        identifier += 1
        system, user = [m["content"] for m in payload["messages"]]
        case = next(case for case in cases if case["question"] in user or system == VERIFIER_SYSTEM)
        wrong = {**case["expected"], "ignored": case["expected"]["ignored"] + 1}
        if system == _SYSTEM_GUARDRAILS:
            output = wrong
        elif system == VERIFIER_SYSTEM:
            output = {"fields": []}
        elif _INTEGRATION_GUARDRAILS in system:
            output = {**wrong, "ignored": identifier} if SELF_REFINE_NOTE in user else case["expected"]
        else:
            output = {"verdict": "ok", "issues": [], "fixes": []}
        return {"id": str(identifier), "model": MODEL,
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(output)}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 12,
                          "completion_tokens_details": {"reasoning_tokens": 6}}}

    monkeypatch.setattr(LLMClient, "_post_json", scripted_response)
    config = LLMConfig("openai", MODEL, "synthetic", api_base="https://api.openai.com/v1",
                       max_output_tokens=CAP, timeout_seconds=SECONDS, auto_continue=False)
    rows = [await MatchedTrial(config, case["question"]).run_pair(case["id"])
            for case, _ in schedule(cases, "natural")]
    rows = json.loads(json.dumps(rows))
    journal = {"source": "synthetic", "fixture_sha256": sha(canonical(cases)), "cohort": "natural",
               "complete": True, "rows": rows}
    metrics = score(cases, journal)
    costs = metrics["calls"]
    assert metrics["matched_pairs"] == 2
    assert costs["physical"]["admissions"] == identifier == 10
    for arm in ("baseline", "candidate"):
        assert costs[arm]["admissions"] == 6
        assert costs[arm]["completion_token_allowance"] == 6 * CAP
        assert costs[arm]["usage"]["reasoning_tokens"] == {"known_total": 36, "missing_admissions": 0}
    assert costs["physical"]["completion_token_allowance"] == 10 * CAP
    assert metrics["arms"]["candidate"]["wrong_to_exact"] == 2
    assert len(metrics["paired_gains"]) == 2
    row = next(row for row in rows if len(row["revisions"]) == 3)
    for key in ("previous_route_shadow", "previous_regeneration"):
        row[key] = {}
        with pytest.raises(ValueError, match=key):
            score(cases, journal)
        del row[key]
    assert row["revisions"][0]["output"] in row["revisions"][1]["admission"]["request"]["messages"][1]["content"]

    for target, key, value, error in (
        (row["revisions"][0]["admission"]["request"], "reasoning_effort", "low", "Unmatched revision"),
        (row["revisions"][1]["admission"]["request"], "messages",
         row["revisions"][0]["admission"]["request"]["messages"], "Unmatched revision"),
        (row["revisions"][0]["admission"]["response"], "id",
         row["stages"]["critic"]["admission"]["response"]["id"], "repeated"),
        (row["stages"]["candidate"], "output", "tampered", "Candidate answer"),
        (row["stages"]["critic"]["admission"]["request"], "max_completion_tokens", CAP - 1, "Unmatched critic"),
    ):
        saved = target[key]
        target[key] = value
        with pytest.raises(ValueError, match=error):
            score(cases, journal)
        target[key] = saved

    missing = row["revisions"].pop()
    with pytest.raises(ValueError, match="Unequal revision"):
        score(cases, journal)
    row["revisions"].append(missing)
    interrupted = deepcopy(journal)
    interrupted.update(complete=False, rows=[])
    assert score(cases, interrupted)["matched_pairs"] == 0
    incomplete_usage = row["revisions"][0]["admission"]["response"].pop("usage")
    assert score(cases, journal)["calls"]["baseline"]["usage"]["reasoning_tokens"]["missing_admissions"] == 1
    row["revisions"][0]["admission"]["response"]["usage"] = incomplete_usage
