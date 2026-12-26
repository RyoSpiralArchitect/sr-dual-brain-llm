"""Script native calls to exercise matched budgets and v3 shadow replay."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_e2e import NEUTRAL
from benchmark_queue_incomplete_retention import run, score_directory
from benchmark_queue_matched import MODEL, SELF_REFINE_NOTE
from core.llm_client import LLMClient
from core.models import _RIGHT_CRITIC_GUARDRAILS, _SYSTEM_GUARDRAILS
from coordinated_policy import RETAIN_INCOMPLETE_REASON
from critic_claim_gate import VERIFIER_SYSTEM
from offline_provider_guard import forbid_provider_network
from queue_transfer_cases import load_cases


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "previous_regeneration", "verifier"])
async def test_retention_matches_solo_and_replays_shared_evidence(monkeypatch, tmp_path, failure):
    cases, digest = load_cases()
    trigger_case = next(c for c in cases if c["id"] == "transfer_stack")
    confirm_case = next(c for c in cases if c["id"] == "transfer_backtrack_start")
    by_question = {c["question"]: c for c in cases}
    by_lines = {tuple(line for line in c["question"].splitlines() if line.strip()): c for c in cases}
    calls = 0
    wrong = {"served": "", "successes": 0, "expired": 0, "pending": 0, "ignored": 0}

    async def scripted(self, url, payload, headers, *, timeout_seconds=None):
        nonlocal calls
        calls += 1
        identifier = calls
        system, user = [item["content"] for item in payload["messages"]]
        if system == _SYSTEM_GUARDRAILS:
            case = by_question[user]
            value = wrong if case["group"] == "recognized" else case["expected"]
        elif system.startswith(_RIGHT_CRITIC_GUARDRAILS):
            value = {"verdict": "ok", "issues": [], "fixes": []}
        elif system == VERIFIER_SYSTEM:
            lines = json.loads(user)["question_lines"]
            case = by_lines[tuple(line["text"] for line in lines)]
            value = {"fields": []}
            if case == trigger_case and failure == "verifier":
                raise RuntimeError("openai returned 401: fixture")
            if case == confirm_case:
                line = lines[0]
                value["fields"] = [{"field": name, "value": result,
                                    "evidence": [{"line": line["line"], "quote": line["text"]}],
                                    "derivation": "Scripted derivation"}
                                   for name, result in case["expected"].items()]
        else:
            if trigger_case["question"] in user and NEUTRAL in user and failure == "previous_regeneration":
                raise RuntimeError("openai returned 401: fixture")
            value = wrong
        return {"id": f"retention-test-{identifier}", "model": MODEL,
                "usage": {"prompt_tokens": 10, "completion_tokens": 8,
                          "completion_tokens_details": {"reasoning_tokens": 5}},
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(LLMClient, "_post_json", scripted)
    path = tmp_path / "experiment"
    with forbid_provider_network():
        assert await run(cases, digest, "test", path) == (failure is None)
        result = score_directory(cases, digest, path)
    assert result == json.loads((path / "metrics.json").read_bytes())
    assert result["receipts"]["checkpointed_requests"] == calls <= 70
    raw = json.loads((path / "journal.json").read_bytes())
    row = next(r for r in raw["rows"] if r["case_id"] == trigger_case["id"])
    if failure == "verifier":
        assert "previous_regeneration" not in row
        assert row["route_reason"] == "trial_stopped"
        assert not row["revisions"]
        assert result["stop_reason"] == "http_401"
        assert not result["passes"]
        return

    assert row["route_reason"] == RETAIN_INCOMPLETE_REASON
    assert row["stages"]["candidate"]["output"] == row["stages"]["draft"]["output"]
    assert not row["stages"]["verified_regenerate"]["admission"]
    assert len(row["revisions"]) == 2
    assert all(SELF_REFINE_NOTE in r["admission"]["request"]["messages"][1]["content"] for r in row["revisions"])
    shadow = row["previous_regeneration"]
    assert NEUTRAL in shadow["stage"]["admission"]["request"]["messages"][1]["content"]
    assert shadow["started_at"] >= row["revisions"][-1]["admission"]["requested_at"]
    if failure == "previous_regeneration":
        assert result["stop_reason"] == "previous_regeneration:http_401"
        assert not result["passes"]
        assert result["v3_comparison"]["unobserved_pairs"] == 1
        return

    assert result["passes"]
    assert result["receipts"]["unique_response_ids"] == calls
    comparison = result["v3_comparison"]
    assert comparison["net_omitted"] == {"verifier": 0, "verified_regenerate": comparison["triggered"]}
    assert comparison["previous_only_exact"] == []
    assert comparison["previous_policy_cost"]["admissions"] - result["calls"]["candidate"]["admissions"] == comparison["triggered"]
    assert result["calls"]["candidate"]["admissions"] == result["calls"]["baseline"]["admissions"]
    assert comparison["all_physical_cost"]["admissions"] == calls
    assert result["arms"]["candidate"]["wrong_to_exact"] > 0
    confirm = next(r for r in raw["rows"] if r["case_id"] == confirm_case["id"])
    assert confirm["route_reason"] == "all_fields_confirmed"
    assert "previous_regeneration" not in confirm
    with pytest.raises(ValueError, match="repeated native response ID"):
        score_directory(cases, digest, path, excluded_journals=[path / "journal.json"])
