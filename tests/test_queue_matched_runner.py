"""Exercise native prompts, equal ceilings and the funded solo revision chain."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
import benchmark_queue_matched as bench
from core.llm_client import LLMClient, LLMConfig
from offline_provider_guard import forbid_provider_network
from queue_order_cases import load_cases


@pytest.mark.asyncio
@pytest.mark.parametrize("supported", [True, False])
async def test_native_pair_spends_equal_slots_with_separate_outputs(monkeypatch, supported):
    case = next(c for c in load_cases()[0] if c["supported"] == supported)
    question = case["question"]
    original = json.dumps({**case["expected"], "served": "shared-draft"})
    requests, revision_inputs = [], []

    async def post(self, url, payload, headers, *, timeout_seconds):
        requests.append((payload, timeout_seconds))
        prompt = payload["messages"][-1]["content"]
        finish = "stop"
        if prompt == question:
            output = original
        elif prompt.startswith("User question:"):
            output = '{"verdict":"ok","issues":[],"fixes":[]}'
        elif bench.SELF_REFINE_NOTE in prompt:
            revision_inputs.append(prompt.split("Draft answer:\n")[1].split("\n\nInternal collaborator")[0])
            output = json.dumps({**case["expected"], "served": f"solo-{len(revision_inputs)}"})
            if len(revision_inputs) == 2:
                finish = "length"
        elif prompt.startswith("User message:"):
            output = json.dumps({**case["expected"], "served": "candidate-only"})
        else:
            output = "{}"  # No confirmed fields; the coordinated fallback regenerates.
        return {"model": bench.MODEL, "id": f"r{len(requests)}", "choices": [
            {"finish_reason": finish, "message": {"content": output}},
        ]}

    for key, value in {**bench.ENV, "DUALBRAIN_ANSWER_REASONING_EFFORT": bench.EFFORT,
                       "DUALBRAIN_ANSWER_TOKEN_BUDGET": str(bench.CAP),
                       "DUALBRAIN_COMPLETION_WORK_PRODUCTS": "0"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(LLMClient, "_post_json", post)
    config = LLMConfig("openai", bench.MODEL, "fake", max_output_tokens=bench.CAP,
                       timeout_seconds=bench.SECONDS, auto_continue=False, max_continuations=0)
    with forbid_provider_network():
        row = await bench.MatchedTrial(config, question).run_pair(case["id"])
    assert bench.row_stop_reason(row) is None
    assert len(requests) == (3 if supported else 7)
    assert all(p["max_completion_tokens"] == 4096 and p["reasoning_effort"] == "medium" and
               p["model"] == bench.MODEL and 0 < timeout <= 24 for p, timeout in requests)
    assert sum(p["messages"][-1]["content"] == question for p, _ in requests) == 1
    assert revision_inputs[0] == original
    if supported:
        assert json.loads(row["stages"]["candidate"]["output"]) == case["expected"]
        assert len(row["revisions"]) == 1
    else:
        assert "candidate-only" in row["stages"]["candidate"]["output"]
        assert len(row["revisions"]) == 3
        assert json.loads(revision_inputs[1])["served"] == "solo-1"
        assert revision_inputs[2] == revision_inputs[1]
        assert all("candidate-only" not in prompt for prompt in revision_inputs)


@pytest.mark.asyncio
async def test_fatal_critic_preserves_its_receipt_and_stops_solo(monkeypatch):
    case = load_cases()[0][0]
    requests = []

    async def post(self, url, payload, headers, *, timeout_seconds):
        requests.append(payload)
        if len(requests) > 1:
            raise RuntimeError("openai returned 401: scripted")
        return {"model": bench.MODEL, "id": "d", "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(case["expected"])}},
        ]}

    for key, value in {**bench.ENV, "DUALBRAIN_ANSWER_REASONING_EFFORT": bench.EFFORT,
                       "DUALBRAIN_ANSWER_TOKEN_BUDGET": str(bench.CAP)}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(LLMClient, "_post_json", post)
    config = LLMConfig("openai", bench.MODEL, "fake", max_output_tokens=bench.CAP,
                       timeout_seconds=bench.SECONDS, auto_continue=False, max_continuations=0)
    with forbid_provider_network():
        row = await bench.MatchedTrial(config, case["question"]).run_pair(case["id"])
    assert len(requests) == 2
    assert bench.row_stop_reason(row) == "http_401"
    assert row["stages"]["critic"]["admission"]["http_status"] == 401
    assert not row["revisions"]
