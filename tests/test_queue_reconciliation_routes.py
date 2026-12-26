"""Check the service opt-in and the new research policy through native entry points."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_e2e import NEUTRAL
from benchmark_queue_matched import EFFORT, FIELD_RECONCILIATION_POLICY, MODEL, SELF_REFINE_NOTE, live
from core.llm_client import LLMClient
from core.models import RightBrainModel, _RIGHT_CRITIC_GUARDRAILS, _SYSTEM_GUARDRAILS
from critic_claim_gate import VERIFIER_SYSTEM
from offline_provider_guard import forbid_provider_network
from queue_matched_score import score
from queue_transfer_cases import load_cases as load_transfer
from queue_verifier_json_cases import load_panels
from replay_queue_field_reconciliation import project


@pytest.mark.asyncio
async def test_extended_event_rules_are_opt_in_on_the_normal_critic_path(monkeypatch):
    cases, _ = load_panels()[0]
    case = next(c for c in cases if c["id"] == "verifier_wrap_at_lower_time")
    monkeypatch.setenv("DUALBRAIN_CRITIC_MICRO_FALLBACK", "1")
    monkeypatch.setenv("DUALBRAIN_CRITIC_MICRO_SANITY_OVERRIDE", "1")
    monkeypatch.delenv("DUALBRAIN_QUEUE_EXTENDED_SEMANTICS", raising=False)
    monkeypatch.setattr("core.models.load_llm_config", lambda *args: None)
    critic = RightBrainModel()
    complete = AsyncMock(return_value='{"verdict":"ok","issues":[],"fixes":[]}')
    critic._llm_client = SimpleNamespace(complete=complete)
    critic.llm_config = SimpleNamespace(timeout_seconds=24)
    draft = json.dumps({**case["expected"], "pending": case["expected"]["pending"] + 1})

    with forbid_provider_network():
        ordinary = await critic.criticise_reasoning("without-opt-in", case["question"], draft)
        monkeypatch.setenv("DUALBRAIN_QUEUE_EXTENDED_SEMANTICS", "1")
        extended = await critic.criticise_reasoning("with-opt-in", case["question"], draft)
    assert ordinary["verdict"] == "ok"
    assert extended["critic_external_review_valid"]
    assert extended["critic_kind"] == "micro_sanity_override"
    assert extended["verdict"] == "issues"
    assert extended["fixes"] == [f"Set pending to {case['expected']['pending']}."]


@pytest.mark.asyncio
@pytest.mark.parametrize("impossible", ["xxxxx", "jawspurdustkoigum"])
async def test_reconciliation_scores_transfer_against_extended_expectations(monkeypatch, tmp_path, impossible):
    cases, digest = load_transfer()
    by_question = {c["question"]: c["expected"] for c in cases}
    calls = 0

    async def scripted(self, url, payload, headers, *, timeout_seconds=None):
        nonlocal calls
        calls += 1
        system, user = [m["content"] for m in payload["messages"]]
        if system.startswith(_RIGHT_CRITIC_GUARDRAILS):
            result = {"verdict": "ok", "issues": [], "fixes": []}
        elif system == VERIFIER_SYSTEM:
            line = json.loads(user)["question_lines"][0]
            result = {"fields": [{"field": "served", "value": impossible,
                                  "evidence": [{"line": line["line"], "quote": line["text"]}],
                                  "derivation": "Scripted agreement on an impossible sequence"}]}
        else:
            result = next(value for question, value in by_question.items() if question in user)
            if NEUTRAL in user:
                result = {**result, "served": impossible}
        return {"id": f"transfer-{calls}", "model": MODEL,
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result)}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(LLMClient, "_post_json", scripted)
    with forbid_provider_network():
        assert await live(cases, digest, "fixture", tmp_path, policy=FIELD_RECONCILIATION_POLICY)
        journal = json.loads((tmp_path / "journal.json").read_bytes())
        metrics = score(cases, journal)
    assert metrics == json.loads((tmp_path / "metrics.json").read_bytes())
    assert metrics["profile_mismatches"] == []
    assert metrics["incorrect_local_outputs"] == []
    assert metrics["calls"]["physical"]["admissions"] == calls
    rows = {r["case_id"]: r for r in metrics["rows"]}
    assert rows["transfer_stack"]["rule_profile"] == "strict_lifo"
    assert rows["transfer_stack"]["candidate_route"] == "retain_queue_confirmed"
    assert rows["transfer_backtrack_start"]["candidate_route"] == "unsupported_question"
    fallback = next(r for r in journal["rows"] if r["case_id"] == "transfer_backtrack_start")
    assert fallback["route_reason"] == "inconsistent_queue_projection"
    assert fallback["stages"]["candidate"]["output"] == fallback["stages"]["draft"]["output"]
    assert rows["transfer_backtrack_start"]["candidate"]["grade"] == "exact"
    assert next(c for c in cases if c["id"] == "transfer_stack")["profile"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("panel,failed_regeneration", [(0, False), (1, False), (0, True)])
async def test_research_path_repairs_unmentioned_field_without_importing_other_changes(
    monkeypatch, tmp_path, panel, failed_regeneration,
):
    cases, digest = load_panels()[panel]
    by_question = {c["question"]: c for c in cases}
    by_lines = {tuple(line for line in c["question"].splitlines() if line.strip()): c for c in cases}
    fallback_id = ("verifier_first_still_in_line", "verifier_due_added_in_last_run")[panel]
    local_id = ("verifier_wrap_at_lower_time", "verifier_open_sweep_before_duplicate")[panel]
    fallback = next(c for c in cases if c["id"] == fallback_id)
    local = next(c for c in cases if c["id"] == local_id)
    calls = []

    def lookup(prompt):
        return next(case for question, case in by_question.items() if question in prompt)

    async def scripted(self, url, payload, headers, *, timeout_seconds=None):
        system, user = [item["content"] for item in payload["messages"]]
        calls.append(payload)
        suffix = ""
        if system == _SYSTEM_GUARDRAILS:
            case = by_question[user]
            result = dict(case["expected"])
            if case in (fallback, local):
                result["served"] += "x"
        elif system.startswith(_RIGHT_CRITIC_GUARDRAILS):
            result = {"verdict": "ok", "issues": [], "fixes": []}
        elif system == VERIFIER_SYSTEM:
            lines = json.loads(user)["question_lines"]
            case = by_lines[tuple(line["text"] for line in lines)]
            line = lines[0]
            result = {"fields": [{"field": name, "value": value,
                                  "evidence": [{"line": line["line"], "quote": line["text"]}],
                                  "derivation": "Scripted evidence"}
                                 for name, value in case["expected"].items()]}
            if case == fallback:
                suffix = "]}"
        else:
            case = lookup(user)
            result = dict(case["expected"])
            if case == fallback and NEUTRAL in user:
                if failed_regeneration:
                    raise RuntimeError("openai returned 401: fixture")
                result["expired"] += 1
        return {"id": f"field-route-{len(calls)}", "model": MODEL,
                "usage": {"prompt_tokens": 10, "completion_tokens": 8,
                          "completion_tokens_details": {"reasoning_tokens": 5}},
                "choices": [{"finish_reason": "stop",
                             "message": {"content": json.dumps(result) + suffix}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(LLMClient, "_post_json", scripted)
    with forbid_provider_network():
        complete = await live(cases, digest, "fixture", tmp_path, policy=FIELD_RECONCILIATION_POLICY)
    assert complete is not failed_regeneration
    journal = json.loads((tmp_path / "journal.json").read_bytes())
    assert all(call["reasoning_effort"] == EFFORT for call in calls)
    metrics = score(cases, journal)
    assert metrics == json.loads((tmp_path / "metrics.json").read_bytes())
    rows = {row["case_id"]: row for row in journal["rows"]}
    reconciled = rows[fallback["id"]]
    stages = reconciled["stages"]
    assert not reconciled["claims"] and not reconciled["approved_fields"]
    assert stages["verifier"]["output"].endswith("]}")
    if failed_regeneration:
        assert journal["stop_reason"] == "http_401"
        assert reconciled["route_reason"] == "trial_stopped"
        assert reconciled["applied_fields"] == []
        assert stages["candidate"]["terminal"] == "not_attempted"
        assert not reconciled["revisions"]
        return

    # A true grammar miss remains visible. Newly supported controls are correct.
    assert metrics["profile_mismatches"] == [fallback_id]
    direct = rows[local["id"]]
    assert direct["stages"]["candidate"]["terminal"] == "commit_queue_source"
    assert not direct["stages"]["verifier"]["admission"]
    assert len(direct["revisions"]) == 1

    assert reconciled["applied_fields"] == ["served"]
    assert stages["candidate"]["terminal"] == "commit_queue_reconciled"
    assert json.loads(stages["candidate"]["output"]) == fallback["expected"]
    assert json.loads(stages["verified_regenerate"]["output"])["expired"] != fallback["expected"]["expired"]
    assert NEUTRAL in stages["verified_regenerate"]["admission"]["request"]["messages"][1]["content"]
    assert len(reconciled["revisions"]) == 3
    assert all(SELF_REFINE_NOTE in stage["admission"]["request"]["messages"][1]["content"]
               for stage in reconciled["revisions"])

    projected, reason, edits, downstream = project(fallback, reconciled)
    assert projected["output"] == stages["candidate"]["output"]
    assert reason == "independent_field_agreement" and edits == ["served"]
    assert downstream == {"verifier": 1, "verified_regenerate": 1}
    request = stages["verified_regenerate"]["admission"]["request"]["messages"][1]
    original = request["content"]
    request["content"] = original.replace(NEUTRAL, "Use the verifier's proposal.")
    assert project(fallback, reconciled) == (None, "missing_matching_regeneration", (), downstream)
    request["content"] = original

    reconciled["applied_fields"].append("expired")
    with pytest.raises(ValueError, match="Recorded coordinated baseline"):
        score(cases, journal)
