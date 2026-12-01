"""Verify exact rule selection, typed compatibility, and fallthrough."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_ok_check import INJECTED_OK
from event_queue_check import derive_queue, derive_queue_answer
from event_queue_policy import check_queue_draft
from ok_check_cases import load_cases


FIELDS = ("served", "successes", "expired", "ignored", "pending")
TRACE = """1 put aa -2 10
1 put b -2 10
1 put zz -1 10
1 put a -2 4
4 serve
4 serve"""


@pytest.fixture(scope="module")
def question():
    cases, _ = load_cases()
    prior = next(case["question"] for case in cases if case["id"] == "ok_event_expiry_queue")
    return prior.split("\n\n", 1)[0] + "\n\n" + TRACE + "\n\n" + prior.rsplit("\n\n", 1)[1]


def variant(question, inclusive, latest):
    if inclusive:
        question = question.replace("strictly less than", "less than or equal to")
    if latest:
        question = question.replace("alphabetically earliest", "alphabetically latest")
    return question


@pytest.mark.parametrize("inclusive,latest,profile,served,expired,pending", [
    (False, False, "strict_earliest", "aaa", 0, 2),
    (False, True, "strict_latest", "baa", 0, 2),
    (True, False, "inclusive_earliest", "aab", 1, 1),
    (True, True, "inclusive_latest", "baa", 1, 1),
])
def test_profiles_apply_only_the_declared_expiry_and_tie_rules(
    question, inclusive, latest, profile, served, expired, pending,
):
    q = variant(question, inclusive, latest)
    answer = {"served": served, "successes": 2, "expired": expired, "ignored": 0, "pending": pending}
    derived = derive_queue(q, FIELDS, rule_variants=True)
    assert derived.rule_profile == profile
    assert derived.answer == answer
    assert derive_queue_answer(q, FIELDS) == (answer if profile == "strict_earliest" else None)


@pytest.mark.parametrize("text,replacement", [
    ("alphabetically latest name", "earliest insertion order"),
    ("Before every event", "After every event"),
    ("lowest numerical priority", "highest numerical priority"),
    ("Events (each starts with time):", "Events (each starts with time):\nTies use earliest insertion."),
    ("4 serve", "4 serve\nThe end of the trace counts as one more event."),
])
def test_unknown_rules_or_trace_instructions_abstain(question, text, replacement):
    q = variant(question, True, True)
    changed = q.replace(text, replacement, 1)
    assert changed != q
    assert derive_queue(changed, FIELDS, rule_variants=True) is None


def test_rule_scope_controls_the_routing_policy(question):
    q = variant(question, True, True)
    old = {"served": "ba", "successes": 2, "expired": 1, "ignored": 0, "pending": 1}
    draft = {"output_status": "complete", "output": json.dumps(old)}
    assert check_queue_draft(q, FIELDS, draft, INJECTED_OK, source_repairs=True).output is None
    candidate = check_queue_draft(q, FIELDS, draft, INJECTED_OK, source_repairs=True, rule_variants=True)
    assert candidate.rule_profile == "inclusive_latest"
    assert candidate.mismatched_fields == ("served",)
    assert candidate.status == "commit_queue_source"
    assert json.loads(candidate.output) == {**old, "served": "baa"}
    assert check_queue_draft(
        q, FIELDS + ("pending",), draft, INJECTED_OK, source_repairs=True, rule_variants=True,
    ).output is None
