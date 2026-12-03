"""Freeze the fresh questions, pairing and coverage of the matched-budget probe."""

from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
import event_queue_cases
import ok_check_cases
import queue_order_cases
import queue_post_expiry_cases
import queue_rule_cases
import queue_source_cases
from event_queue_check import derive_queue
from queue_matched_cases import load_cases


def test_frozen_split_shares_only_the_two_planned_traces():
    cases, digest = load_cases()
    assert digest == "8a530d8c998cdb5e3bb050db3ac4a4de5cfa70498c7ec00a776a8538dfcebda7"
    assert len({c["id"] for c in cases}) == len({c["question"] for c in cases}) == len(cases) == 10
    assert Counter(c["group"] for c in cases) == {"canonical": 6, "paraphrase": 2, "unsupported": 2}
    traces = {c["question"].split("\n\n")[1] for c in cases}
    assert len(traces) == 8
    for old_fixture in (event_queue_cases, ok_check_cases, queue_source_cases, queue_rule_cases,
                        queue_post_expiry_cases, queue_order_cases):
        previous, _ = old_fixture.load_cases()
        assert all(trace not in c["question"] for c in previous for trace in traces)
    assert Counter(c["pair_id"] for c in cases) == {None: 6, "fifo_tie": 2, "timestamp_sweep": 2}
    for pair_id in ("fifo_tie", "timestamp_sweep"):
        canonical, wording = (c for c in cases if c["pair_id"] == pair_id)
        assert (canonical["group"], wording["group"]) == ("canonical", "paraphrase")
        old_rules, *old_data = canonical["question"].split("\n\n")
        new_rules, *new_data = wording["question"].split("\n\n")
        assert old_data == new_data
        assert sum(a != b for a, b in zip(old_rules.splitlines(), new_rules.splitlines(), strict=True)) == 1
        assert canonical["expected"] == wording["expected"]


def test_current_interpreter_recognizes_only_the_canonical_questions():
    for case in load_cases()[0]:
        result = derive_queue(case["question"], case["expected"], rule_variants=True,
                              post_event_expiry=True, insertion_order=True, timestamp_expiry=True)
        if case["group"] == "canonical":
            assert result.rule_profile == case["profile"]
            assert result.answer == case["expected"]
        else:
            assert case["profile"] is None
            assert result is None
