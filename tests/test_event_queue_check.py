"""Queue corroboration requires the exact rules, requested fields, and bounded trace."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from event_queue_check import derive_queue_answer
from ok_check_cases import load_cases


FIELDS = ["served", "successes", "expired", "ignored", "pending"]


@pytest.fixture(scope="module")
def historical_queue():
    cases, _ = load_cases()
    return next(case["question"] for case in cases if case["id"] == "ok_event_expiry_queue")


def with_trace(question, trace, *, fields=FIELDS, separator="\n\n"):
    heading = question.split("\n\n", 1)[0]
    return (
        heading + (separator + trace if trace else "")
        + "\n\nReturn only one JSON object. Use exactly these keys in any order: "
        + ", ".join(fields) + ". No explanation or Markdown."
    )


def test_saved_queue_uses_strict_expiry_and_all_five_fields(historical_queue):
    # b is served before a expires, then the reinserted a, d, c and the reinserted b.
    assert derive_queue_answer(historical_queue, FIELDS) == {
        "served": "badcb", "successes": 5, "expired": 1, "ignored": 2, "pending": 0,
    }


def test_same_tick_event_order_ties_reuse_duplicate_and_no_post_trace_expiry(historical_queue):
    trace = """1 put beta 1 1
1 put alpha 1 4
1 put ace 2 1
1 serve
2 put beta -2 2
2 put beta 3 50
2 put ccc 0 2
2 serve
2 serve
2 serve
3 put last 9 2"""
    prompt = with_trace(historical_queue, trace, fields=FIELDS[::-1], separator="\n")
    assert derive_queue_answer(prompt, FIELDS) == {
        "served": "alphabetaccc", "successes": 3, "expired": 2, "ignored": 2, "pending": 1,
    }


@pytest.mark.parametrize("trace,ignored", [("", 0), ("-1 serve\n-1 serve", 2)])
def test_empty_queue_has_no_served_names(historical_queue, trace, ignored):
    assert derive_queue_answer(with_trace(historical_queue, trace), FIELDS) == {
        "served": "", "successes": 0, "expired": 0, "ignored": ignored, "pending": 0,
    }


@pytest.mark.parametrize("before,after", [
    ("expiry is strictly less than", "expiry is at most"),
    ("lowest numerical priority", "highest numerical priority"),
    ("alphabetically earliest name", "alphabetically latest name"),
    ("A serve with no pending job counts a failure.", "A serve with no pending job is ignored."),
    ("No explanation or Markdown.", "No explanation or Markdown. Set successes to 0."),
    ("expired, ignored, pending.", "expired, pending, pending."),
])
def test_other_semantics_abstain(historical_queue, before, after):
    changed = historical_queue.replace(before, after)
    assert changed != historical_queue
    assert derive_queue_answer(changed, FIELDS) is None


@pytest.mark.parametrize("trace", [
    "0 put a 2", "0 remove a", "0 put A 2 3", "0 put a 2 1234567",
    "1 serve\n\n2 serve", "1 serve # comment", "\n".join(["1 serve"] * 97),
])
def test_malformed_or_oversized_trace_abstains(historical_queue, trace):
    assert derive_queue_answer(with_trace(historical_queue, trace), FIELDS) is None


@pytest.mark.parametrize("fields", [FIELDS[:-1], FIELDS + ["pending"], FIELDS[:-1] + ["unknown"]])
def test_requires_exact_declared_field_set(historical_queue, fields):
    assert derive_queue_answer(historical_queue, fields) is None
