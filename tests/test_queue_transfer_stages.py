"""Validate old-policy shadow receipts without calling a provider."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_reviewer_only import CAP, ENV, MODEL, SECONDS, canonical, sha
from benchmark_queue_matched import EFFORT, QueueTransferTrial, TRANSFER_POLICY, experiment_stop_reason
from core.llm_client import LLMClient, LLMConfig
from core.models import _RIGHT_CRITIC_GUARDRAILS
from critic_claim_gate import VERIFIER_SYSTEM
from offline_provider_guard import forbid_provider_network
from queue_matched_score import score
from queue_transfer_cases import load_cases


@pytest.mark.asyncio
@pytest.mark.parametrize("verification", ["confirm", "omit", "fail"])
async def test_shadow_follows_the_verifier_and_never_counts_toward_solo(monkeypatch, verification):
    cases, _ = load_cases()
    case = next(c for c in cases if c["group"] == "prior_miss")
    answer = case["expected"]
    for name, value in {**ENV, "DUALBRAIN_ANSWER_REASONING_EFFORT": EFFORT,
                        "DUALBRAIN_ANSWER_TOKEN_BUDGET": str(CAP), "DUALBRAIN_COMPLETION_WORK_PRODUCTS": "0"}.items():
        monkeypatch.setenv(name, value)
    calls = []

    async def scripted(self, url, payload, headers, *, timeout_seconds=None):
        system = payload["messages"][0]["content"]
        calls.append(system)
        if system == VERIFIER_SYSTEM:
            if verification == "fail":
                raise RuntimeError("openai returned 401: scripted refusal")
            evidence = [{"line": 1, "quote": case["question"].splitlines()[0]}]
            fields = [{"field": k, "value": v, "derivation": "scripted trace", "evidence": evidence}
                      for k, v in answer.items()] if verification == "confirm" else []
            output = {"fields": fields}
        elif system.startswith(_RIGHT_CRITIC_GUARDRAILS):
            output = {"verdict": "ok", "issues": [], "fixes": []}
        else:
            output = answer
        return {"id": f"stage-{len(calls)}", "model": MODEL,
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}]}

    monkeypatch.setattr(LLMClient, "_post_json", scripted)
    config = LLMConfig("openai", MODEL, "fixture", api_base="https://api.openai.com/v1", max_output_tokens=CAP,
                       timeout_seconds=SECONDS, auto_continue=False)
    with forbid_provider_network():
        row = await QueueTransferTrial(config, case["question"]).run_pair(case["id"])
    reason = experiment_stop_reason(row, TRANSFER_POLICY)
    assert bool(reason) == (verification == "fail")
    journal = {"source": "scripted", "cohort": "natural", "fixture_sha256": sha(canonical([case])),
               "queue_policy": TRANSFER_POLICY, "complete": reason is None, "rows": [row]}
    if reason:
        journal["stop_reason"] = reason
    metrics = score([case], journal)
    result = metrics["previous_policy_comparison"]
    regen = int(verification == "omit")
    assert result["comparable_recorded_pairs"] == 1
    assert result["net_omitted"] == {"verifier": 1, "verified_regenerate": regen}
    assert result["previous_finals"]["exact_finals"] == int(verification != "fail")
    assert result["extended_finals"]["exact_finals"] == 1
    assert metrics["calls"]["candidate"]["admissions"] == metrics["calls"]["baseline"]["admissions"] == 2
    assert result["all_physical_cost"]["admissions"] == len(calls) == 4 + regen
    assert result["shadow_only_cost"]["admissions"] == 1 + regen
    if verification == "fail":
        return

    shadow = row["previous_route_shadow"]
    corrupt = deepcopy(journal)
    del corrupt["rows"][0]["previous_route_shadow"]
    with pytest.raises(ValueError, match="Missing or unexpected"):
        score([case], corrupt)
    # A re-used primary ID must fail even with an otherwise well-formed response.
    duplicate = deepcopy(shadow)
    duplicate["stages"]["verifier"]["admission"]["response"]["id"] = row["revisions"][0]["admission"]["response"]["id"]
    corrupt["rows"][0]["previous_route_shadow"] = duplicate
    with pytest.raises(ValueError, match="repeated"):
        score([case], corrupt)
    corrupt["rows"][0]["previous_route_shadow"] = {**shadow, "started_at": row["stages"]["draft"]["admission"]["requested_at"]}
    with pytest.raises(ValueError, match="sealed primary"):
        score([case], corrupt)
