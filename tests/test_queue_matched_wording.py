"""Wording replay keeps the recorded draft and critique fixed."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_e2e import unavailable
from benchmark_critic_ok_check import INJECTED_OK
from benchmark_event_queue_check import FINAL
from queue_matched_cases import load_cases
from queue_matched_wording import compare_wording


def test_wording_replay_requires_valid_critic_and_identical_trace():
    cases, _ = load_cases()
    phrase = next(case for case in cases if case["group"] == "paraphrase")
    wrong = {**phrase["expected"], "pending": -1}
    draft = {**unavailable(), "output_status": "complete", "output": json.dumps(wrong)}
    stages = {"draft": draft, "critic": INJECTED_OK, "candidate": draft,
              "verifier": {"admission": {"transport": "returned"}}, FINAL: unavailable()}
    row = {"case_id": phrase["id"], "stages": stages}
    result, = compare_wording(cases, [row])
    assert result["draft_grade"] == result["observed_final_grade"] == "semantic_wrong"
    assert result["canonical_local_grade"] == "exact"
    assert result["omitted_if_local"] == ["verifier"]
    stages["critic"] = unavailable()
    result, = compare_wording(cases, [row])
    assert result["canonical_local_grade"] is None
    assert result["omitted_if_local"] == []
    phrase["question"] += " Changed output contract."
    with pytest.raises(ValueError, match="preserve the trace"):
        compare_wording(cases, [row])
