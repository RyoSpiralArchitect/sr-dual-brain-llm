"""Check the fresh trace split and the independent ordering oracle."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from event_queue_cases import load_cases as original_cases
from ok_check_cases import load_cases as ok_cases
from queue_order_cases import load_cases
from queue_post_expiry_cases import _oracle as previous_oracle, load_cases as post_cases
from queue_rule_cases import load_cases as rule_cases
from queue_source_cases import load_cases as source_cases


def test_order_split_uses_new_traces_and_prespecified_controls():
    cases, digest = load_cases()
    assert digest == "8538d7921388283be10dd6af24bac2bdbbf67f5f24a1e5db1cd2e8c7ff4515c0"
    assert len({case["id"] for case in cases}) == len(cases) == 10
    traces = {case["question"].split("\n\n")[1] for case in cases}
    assert len(traces) == 10
    for load_previous in (original_cases, ok_cases, source_cases, rule_cases, post_cases):
        previous, _ = load_previous()
        assert all(trace not in case["question"] for case in previous for trace in traces)
    assert {case["profile"] for case in cases if case["supported"]} == {
        "strict_fifo", "after_inclusive_fifo", "timestamp_strict_earliest",
        "timestamp_inclusive_latest", "timestamp_strict_fifo", "timestamp_inclusive_fifo",
        "inclusive_latest", "after_strict_earliest",
    }
    assert {case["variant"] for case in cases if not case["supported"]} == {
        "lifo_ties", "expiry_start_of_timestamp",
    }


def test_grouped_oracle_agrees_with_saved_evaluator_for_shared_rules():
    for case in load_cases()[0]:
        if not case["supported"]:
            continue
        profile = case["profile"].split("_")
        phase = {"after": "after", "timestamp": "end_of_time"}.get(profile[0], "before")
        trace = case["question"].split("\n\n")[1]
        result = previous_oracle(trace, phase=phase, inclusive=profile[-2] == "inclusive", tie=profile[-1])
        assert result == tuple(case["expected"][field] for field in
                               ("served", "successes", "expired", "ignored", "pending"))
