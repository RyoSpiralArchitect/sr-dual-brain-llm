"""Exercise exact post-action expiry rules without changing earlier scopes."""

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
TIE_TRACE = """1 put aa -2 4
1 put b -2 4
1 put za -1 10
4 serve
4 serve"""
PHASE_TRACE = """0 put z 1 5
8 put z -2 20
3 put b 0 4
3 serve
9 put last 2 8"""


@pytest.fixture(scope="module")
def rule_text():
    cases, _ = load_cases()
    return next(case["question"] for case in cases if case["id"] == "ok_event_expiry_queue")


def question(rule_text, trace, *, inclusive=False, latest=False):
    before_rules = rule_text.split("\n\n", 1)[0]
    after_rules = before_rules.replace("Before every event", "After every event")
    if inclusive:
        after_rules = after_rules.replace("strictly less than", "less than or equal to")
    if latest:
        after_rules = after_rules.replace("alphabetically earliest", "alphabetically latest")
    return after_rules + "\n\n" + trace + "\n\n" + rule_text.rsplit("\n\n", 1)[1]


@pytest.mark.parametrize("inclusive,latest,profile,served,expired,pending", [
    (False, False, "after_strict_earliest", "aab", 0, 1),
    (False, True, "after_strict_latest", "baa", 0, 1),
    (True, False, "after_inclusive_earliest", "aaza", 1, 0),
    (True, True, "after_inclusive_latest", "bza", 1, 0),
])
def test_post_action_expiry_composes_with_priority_and_tie_rules(
    rule_text, inclusive, latest, profile, served, expired, pending,
):
    q = question(rule_text, TIE_TRACE, inclusive=inclusive, latest=latest)
    derived = derive_queue(q, FIELDS, rule_variants=True, post_event_expiry=True)
    answer = {"served": served, "successes": 2, "expired": expired, "ignored": 0, "pending": pending}
    assert derived.rule_profile == profile
    assert derived.answer == answer
    assert derive_queue_answer(q, FIELDS, rule_variants=True) is None
    assert derive_queue_answer(q, FIELDS, post_event_expiry=True) == (
        answer if not inclusive and not latest else None
    )


def test_post_action_expiry_counts_blocked_overwrite_and_final_insertion(rule_text):
    q = question(rule_text, PHASE_TRACE)
    assert derive_queue_answer(q, FIELDS, post_event_expiry=True) == {
        "served": "b", "successes": 1, "expired": 2, "ignored": 1, "pending": 0,
    }


@pytest.mark.parametrize("old,new", [
    ("After every event", "Before or after every event"),
    ("After every event", "After every timestamp"),
    ("After every event", "After every serve"),
    ("Events (each starts with time):", "Before a put remove old jobs.\nEvents (each starts with time):"),
])
def test_post_expiry_declines_mixed_or_unknown_event_phases(rule_text, old, new):
    q = question(rule_text, TIE_TRACE).replace(old, new)
    assert derive_queue(q, FIELDS, rule_variants=True, post_event_expiry=True) is None


def test_post_expiry_policy_keeps_native_review_contract(rule_text):
    q = question(rule_text, PHASE_TRACE)
    draft = {"output_status": "complete", "output": json.dumps(
        {"served": "b", "successes": 1, "expired": 2, "ignored": 1, "pending": 1},
    )}
    assert check_queue_draft(q, FIELDS, draft, INJECTED_OK, source_repairs=True).output is None
    decision = check_queue_draft(q, FIELDS, draft, INJECTED_OK, source_repairs=True, post_event_expiry=True)
    assert decision.rule_profile == "after_strict_earliest"
    assert decision.status == "commit_queue_source"
    assert decision.mismatched_fields == ("pending",)
    assert json.loads(decision.output)["pending"] == 0
    assert check_queue_draft(
        q, FIELDS, draft, {}, source_repairs=True, post_event_expiry=True,
    ).status == "critic_unavailable"
