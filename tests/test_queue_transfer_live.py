"""Run the fresh matched trial and previous-policy shadow using native scripted requests."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
import benchmark_queue_matched as bench
from core.llm_client import LLMClient
from core.models import _RIGHT_CRITIC_GUARDRAILS
from critic_claim_gate import VERIFIER_SYSTEM
from offline_provider_guard import forbid_provider_network
from queue_matched_score import score
from queue_transfer_cases import load_cases


@pytest.mark.asyncio
async def test_fresh_trial_shares_drafts_and_counts_distinct_shadow_requests(monkeypatch, tmp_path):
    cases, digest = load_cases()
    assert digest == "0fe6a0ba6c023ae2355dc2b28bbd2704841fca2d305442a9fd7f123e0bfec750"
    prompts = []
    wrong = dict(served="", successes=0, expired=0, ignored=0, pending=0)

    async def respond(self, url, payload, headers, *, timeout_seconds=None):
        system, question = (msg["content"] for msg in payload["messages"])
        prompts.append((system, question))
        if system.startswith(_RIGHT_CRITIC_GUARDRAILS):
            result = {"verdict": "ok", "issues": [], "fixes": []}
        elif system == VERIFIER_SYSTEM:
            result = {"fields": []}
        else:
            result = wrong
        return {"id": f"fixture-{len(prompts)}", "model": bench.MODEL,
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result)}}]}

    monkeypatch.setattr(LLMClient, "_post_json", respond)
    for key, value in {**bench.ENV, "OPENAI_API_KEY": "fixture",
                       "DUALBRAIN_ANSWER_REASONING_EFFORT": bench.EFFORT,
                       "DUALBRAIN_ANSWER_TOKEN_BUDGET": str(bench.CAP),
                       "DUALBRAIN_COMPLETION_WORK_PRODUCTS": "0"}.items():
        monkeypatch.setenv(key, value)
    with forbid_provider_network():
        assert await bench.live(cases, digest, "scripted", tmp_path, policy=bench.TRANSFER_POLICY)
        journal = json.loads((tmp_path / "journal.json").read_bytes())
        metrics = json.loads((tmp_path / "metrics.json").read_bytes())
        assert journal["queue_policy"] == bench.TRANSFER_POLICY
        assert score(cases, journal) == metrics

    raw = {row["case_id"]: row for row in journal["rows"]}
    scored = {row["case_id"]: row for row in metrics["rows"]}
    downstream = ("verifier", "verified_regenerate")
    covered = fallback_count = total_per_arm = 0
    for case in cases:
        row = raw[case["id"]]
        assert sum(q == case["question"] for _, q in prompts) == 1
        assert all(case["id"] not in q and case["expected"]["served"] not in q for pair in prompts for q in pair)
        local = row["local_check"]["rule_profile"] is not None
        if case["group"] != "novel":
            assert local == (case["group"] != "unsupported")
        if local:
            assert row["local_check"]["rule_profile"] == case["profile"]
        for name in downstream:
            assert bool(row["stages"][name]["admission"]) == (not local)
        per_arm = 2 if local else 4
        assert scored[case["id"]]["admissions"] == {"candidate": per_arm, "baseline": per_arm}
        assert len(row["revisions"]) == per_arm - 1
        total_per_arm += per_arm
        fallback_count += int(not local)
        newly_recognized = local and case["group"] in {"prior_miss", "novel"}
        shadow = row.get("previous_route_shadow")
        assert bool(shadow) == newly_recognized
        if newly_recognized:
            covered += 1
            for name in downstream:
                assert shadow["stages"][name]["admission"]

    audit = metrics["previous_policy_comparison"]
    assert audit["previous_downstream"] == dict.fromkeys(downstream, 8)
    assert audit["extended_downstream"] == dict.fromkeys(downstream, fallback_count)
    assert audit["net_omitted"] == dict.fromkeys(downstream, covered)
    assert audit["shadow_only_cost"]["admissions"] == 2 * covered
    assert len(prompts) == audit["all_physical_cost"]["admissions"] == 2 * total_per_arm - len(cases) + 2 * covered
