"""Exercise the verifier recovery guards, real strict shadow ordering and pooled audit."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_e2e import NEUTRAL
from benchmark_critic_reviewer_only import canonical, sha
from benchmark_queue_matched import MODEL, SELF_REFINE_NOTE
from benchmark_queue_verifier_json import run, score_directory
from core.llm_client import LLMClient
from core.models import _RIGHT_CRITIC_GUARDRAILS, _SYSTEM_GUARDRAILS
from critic_claim_gate import VERIFIER_SYSTEM
from offline_provider_guard import forbid_provider_network
from queue_transfer_cases import load_cases


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_shadow", [False, True])
async def test_json_recovery_matches_prompts_and_audits_physical_calls(tmp_path, monkeypatch, failed_shadow):
    first, _ = load_cases()
    second = [{**case, "id": "repeat-" + case["id"],
               "question": case["question"] + "\n"} for case in first]
    digest = sha(canonical([*first, *second]))
    panels = tuple((cases, sha(canonical(cases))) for cases in (first, second))
    by_question = {case["question"].strip(): case for case in first}
    by_lines = {tuple(line for line in case["question"].splitlines() if line.strip()): case for case in first}
    triggered = next(c for c in first if c["id"] == "transfer_stack")
    guarded = next(c for c in first if c["id"] == "transfer_backtrack_start")
    calls = 0

    def wrong(case):
        return {**case["expected"], "expired": case["expected"]["expired"] + 1}

    def lookup(prompt):
        return next(case for question, case in by_question.items() if question in prompt)

    async def scripted(self, url, payload, headers, *, timeout_seconds=None):
        nonlocal calls
        calls += 1
        identifier = calls
        system, user = [item["content"] for item in payload["messages"]]
        suffix = ""
        if system == _SYSTEM_GUARDRAILS:
            case = by_question[user.strip()]
            value = wrong(case) if case == triggered else case["expected"]
        elif system.startswith(_RIGHT_CRITIC_GUARDRAILS):
            case = lookup(user)
            issues = [json.dumps({"field": "expired", "found": wrong(case)["expired"],
                                  "replacement": case["expected"]["expired"], "reason": "count"})] if case == triggered else []
            value = {"verdict": "issues" if issues else "ok", "issues": issues, "fixes": []}
        elif system == VERIFIER_SYSTEM:
            lines = json.loads(user)["question_lines"]
            case = by_lines[tuple(line["text"] for line in lines)]
            line = lines[0]
            value = {"fields": [{"field": name, "value": result,
                                 "evidence": [{"line": line["line"], "quote": line["text"]}],
                                 "derivation": "Scripted field derivation"}
                                for name, result in case["expected"].items()]}
            suffix = "]}" if case in (triggered, guarded) else ""
        else:
            case = lookup(user)
            if case == triggered and NEUTRAL in user:
                if failed_shadow:
                    raise RuntimeError("openai returned 401: fixture")
                value = wrong(case)
            else:
                value = case["expected"]
        return {"id": f"test-recovery-{identifier}", "model": MODEL,
                "usage": {"prompt_tokens": 10, "completion_tokens": 8,
                          "completion_tokens_details": {"reasoning_tokens": 5}},
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value) + suffix}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(LLMClient, "_post_json", scripted)
    path = tmp_path / "experiment"
    with forbid_provider_network():
        assert await run(panels, digest, "test", path) == (not failed_shadow)
        result = score_directory(panels, digest, path)
    assert result == json.loads((path / "metrics.json").read_bytes())
    assert result["pooled"]["receipts"]["checkpointed_requests"] == calls <= 160
    raw = json.loads((path / "panel-1" / "journal.json").read_bytes())
    row = next(r for r in raw["rows"] if r["case_id"] == triggered["id"])
    assert len(row["revisions"]) == 3
    assert all(SELF_REFINE_NOTE in r["admission"]["request"]["messages"][1]["content"] for r in row["revisions"])
    final = row["stages"]["verified_regenerate"]
    assert "Collaborator-proposed field corrections." in final["admission"]["request"]["messages"][1]["content"]
    shadow = row["previous_regeneration"]
    assert NEUTRAL in shadow["stage"]["admission"]["request"]["messages"][1]["content"]
    assert shadow["started_at"] >= row["revisions"][-1]["admission"]["requested_at"]
    panel_row = next(r for r in result["panels"][0]["rows"] if r["case_id"] == triggered["id"])
    assert panel_row["physical_admissions"] == 8
    if failed_shadow:
        assert result["panels"][0]["stop_reason"] == "previous_regeneration:http_401"
        assert result["panels"][1]["status"] == "not_started"
        assert not panel_row["comparable"]
        return

    guarded_row = next(r for r in raw["rows"] if r["case_id"] == guarded["id"])
    assert guarded_row["route_reason"] == "verification_incomplete"
    assert guarded_row["stages"]["verified_regenerate"]["admission"]
    assert "previous_regeneration" not in guarded_row
    assert result["passes"]
    assert result["pooled"]["candidate"]["wrong_to_exact"] - result["pooled"]["v3"]["wrong_to_exact"] == 2
    assert result["pooled"]["normalization"] == {"normalized": 4, "usable_fields": 20, "exact_fields": 20,
                                                  "supported_claims": 2, "used_responses": 2,
                                                  "shadow_regenerations": 2}
    assert result["pooled"]["provider"]["candidate"]["admissions"] == result["pooled"]["provider"]["solo"]["admissions"]
    assert result["pooled"]["provider"]["shadow"]["admissions"] == 2
    assert result["pooled"]["receipts"]["unique_response_ids"] == calls
    with forbid_provider_network(), pytest.raises(ValueError, match="repeated native response ID"):
        score_directory(panels, digest, path, excluded_journals=[path / "panel-2" / "journal.json"])
