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


async def scripted_pair(monkeypatch, case, verification, *, fail_call=None):
    answer = case["expected"]
    for name, value in {**ENV, "DUALBRAIN_ANSWER_REASONING_EFFORT": EFFORT,
                        "DUALBRAIN_ANSWER_TOKEN_BUDGET": str(CAP), "DUALBRAIN_COMPLETION_WORK_PRODUCTS": "0"}.items():
        monkeypatch.setenv(name, value)
    calls = []

    async def scripted(self, url, payload, headers, *, timeout_seconds=None):
        system = payload["messages"][0]["content"]
        calls.append(system)
        if len(calls) == fail_call:
            raise RuntimeError("openai returned 401: scripted refusal")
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
    journal = {"source": "scripted", "cohort": "natural", "fixture_sha256": sha(canonical([case])),
               "queue_policy": TRANSFER_POLICY, "complete": reason is None, "rows": [row]}
    if reason:
        journal["stop_reason"] = reason
    return journal, score([case], journal), calls


@pytest.mark.asyncio
@pytest.mark.parametrize("verification", ["confirm", "omit", "fail"])
async def test_shadow_follows_the_verifier_and_never_counts_toward_solo(monkeypatch, verification):
    cases, _ = load_cases()
    case = next(c for c in cases if c["group"] == "prior_miss")
    journal, metrics, calls = await scripted_pair(monkeypatch, case, verification)
    row = journal["rows"][0]
    assert bool(journal.get("stop_reason")) == (verification == "fail")
    result = metrics["previous_policy_comparison"]
    regen = int(verification == "omit")
    complete = int(verification != "fail")
    assert result["comparable_recorded_pairs"] == complete
    assert result["unobserved_pairs"] == 1 - complete
    assert result["net_omitted"] == {"verifier": complete, "verified_regenerate": regen}
    assert result["previous_finals"]["exact_finals"] == int(verification != "fail")
    assert result["extended_finals"]["exact_finals"] == complete
    assert metrics["calls"]["candidate"]["admissions"] == metrics["calls"]["baseline"]["admissions"] == 2
    assert result["all_physical_cost"]["admissions"] == len(calls) == 4 + regen
    assert result["shadow_only_cost"]["admissions"] == 1 + regen
    if verification == "fail":
        assert result["rows"][0]["previous_downstream"] is None
        assert result["rows"][0]["incomplete_comparison"] == {
            "previous": {"reason": "verifier:http_401", "observed_downstream": {"verifier": 1, "verified_regenerate": 0}},
        }
        assert metrics["matched_pairs"] == 1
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


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_stage,call", [("draft", 1), ("critic", 2)])
async def test_fatal_shared_input_preserves_cost_without_counting_comparison(monkeypatch, failed_stage, call):
    cases, _ = load_cases()
    case = next(c for c in cases if c["group"] == "prior_miss")
    _, metrics, calls = await scripted_pair(monkeypatch, case, "omit", fail_call=call)
    audit = metrics["previous_policy_comparison"]
    assert audit["all_physical_cost"]["admissions"] == len(calls) == call
    assert audit["comparable_recorded_pairs"] == 0 and audit["unobserved_pairs"] == 1
    assert audit["previous_finals"]["final_grades"] == audit["extended_finals"]["final_grades"] == {}
    assert audit["net_omitted"] == {"verifier": 0, "verified_regenerate": 0}
    row = audit["rows"][0]
    assert row["previous_downstream"] is row["extended_downstream"] is None
    missing = {"reason": f"{failed_stage}:http_401", "observed_downstream": {"verifier": 0, "verified_regenerate": 0}}
    assert row["incomplete_comparison"] == {"previous": missing, "extended": missing}


@pytest.mark.asyncio
@pytest.mark.parametrize("group", ["recognized", "unsupported", "prior_miss"])
async def test_solo_only_failure_does_not_discard_completed_queue_routes(monkeypatch, group):
    cases, _ = load_cases()
    case = next(c for c in cases if c["group"] == group)
    # A shared confirmed fallback calls the verifier before the first solo
    # revision. Both local cases start the solo sequence immediately.
    fail_call = 4 if group == "unsupported" else 3
    _, metrics, calls = await scripted_pair(monkeypatch, case, "confirm", fail_call=fail_call)
    assert metrics["matched_pairs"] == 0
    audit = metrics["previous_policy_comparison"]
    assert audit["all_physical_cost"]["admissions"] == len(calls) == fail_call
    # A divergent old route has no shadow after a fatal solo revision.
    complete = int(group != "prior_miss")
    assert audit["comparable_recorded_pairs"] == complete and audit["unobserved_pairs"] == 1 - complete
    assert audit["previous_finals"]["exact_finals"] == audit["extended_finals"]["exact_finals"] == complete
    assert audit["rows"][0]["extended_final"]["grade"] == "exact"
    if not complete:
        assert audit["rows"][0]["incomplete_comparison"] == {
            "previous": {"reason": "route_unobserved", "observed_downstream": None},
        }


@pytest.mark.asyncio
async def test_unavailable_shadow_final_records_both_admissions_without_claiming_savings(monkeypatch):
    cases, _ = load_cases()
    case = next(c for c in cases if c["group"] == "prior_miss")
    journal, _, _ = await scripted_pair(monkeypatch, case, "omit")
    shadow = journal["rows"][0]["previous_route_shadow"]
    final = shadow["stages"]["verified_regenerate"]
    final.update(terminal="owner_deadline", output="", output_status="owner_deadline", generation_status="owner_deadline")
    del final["admission"]["response"]
    final["admission"]["transport"] = "cancelled"
    shadow["stages"]["coordinated"].update(output="", output_status="owner_deadline")
    audit = score([case], journal)["previous_policy_comparison"]
    assert audit["comparable_recorded_pairs"] == 0 and audit["shadow_only_cost"]["admissions"] == 2
    assert audit["rows"][0]["incomplete_comparison"] == {
        "previous": {"reason": "final_unavailable", "observed_downstream": {"verifier": 1, "verified_regenerate": 1}},
    }
