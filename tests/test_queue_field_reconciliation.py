"""Exercise evidence recovery, typed field agreement and queue conservation."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from core.event_queue import QueueEvent
from queue_field_reconciliation import (
    _consistent,
    inspect_queue_verification,
    queue_reconciliation_values,
    reconcile_queue_answer,
)


QUESTION = "1 put ab 0 1\n1 serve\n2 put c 0 3\n2 put c 0 3"
EVENTS = (QueueEvent(1, "ab", 0, 1), QueueEvent(1), QueueEvent(2, "c", 0, 3), QueueEvent(2, "c", 0, 3))
DRAFT = {"served": "ab", "successes": 1, "expired": 0, "ignored": 1, "pending": 1}
DRAFT_STAGE = {"output": json.dumps(DRAFT, indent=2) + "\n", "output_status": "complete"}


def proof(field, value, *, quote="1 put ab 0 1"):
    return {"field": field, "value": value, "evidence": [{"line": 1, "quote": quote}], "derivation": "sample trace"}


def verification(*rows, suffix=""):
    return inspect_queue_verification(QUESTION, DRAFT, json.dumps({"fields": rows}) + suffix)


def stage(**updates):
    return {"output": json.dumps({**DRAFT, **updates}), "output_status": "complete"}


def test_recovers_positive_evidence_and_applies_only_agreed_fields():
    checks = verification(proof("expired", 1), proof("ignored", 0),
                          proof("pending", 9, quote="not in the question"), suffix="]}")
    assert queue_reconciliation_values(DRAFT, checks, event_count=4) == {"expired": 1, "ignored": 0}
    terminal, reason, text, status, fields = reconcile_queue_answer(
        DRAFT_STAGE, DRAFT, checks, stage(expired=1, ignored=0, pending=9, served="surprise"), events=EVENTS,
    )
    assert (terminal, reason, status, fields) == (
        "commit_queue_reconciled", "independent_field_agreement", "complete", ["expired", "ignored"],
    )
    assert json.loads(text) == {**DRAFT, "expired": 1, "ignored": 0}


@pytest.mark.parametrize("regenerated", [
    stage(expired=1),
    stage(ignored="0"),
    {"output": '{"served":"ab","successes":true,"expired":1,"ignored":0,"pending":1}', "output_status": "complete"},
    {"output": '{"served":"ab","successes":1,"expired":0,"ignored":1,"pending":1,"pending":1}', "output_status": "complete"},
    {"output": '{"served":"ab","successes":1,"expired":0,"ignored":1,"pending":1}', "output_status": "timeout"},
    None,
])
def test_preserves_draft_bytes_without_typed_agreement(regenerated):
    checks = verification(proof("ignored", 0), proof("expired", 0))
    assert reconcile_queue_answer(DRAFT_STAGE, DRAFT, checks, regenerated, events=EVENTS) == (
        "retain_queue_reconciled", "no_independent_field_agreement", DRAFT_STAGE["output"], "complete", [],
    )


@pytest.mark.parametrize(("field", "value"), [("pending", 3), ("served", "")])
def test_preserves_draft_when_patch_is_inconsistent(field, value):
    result = reconcile_queue_answer(
        DRAFT_STAGE, DRAFT, verification(proof(field, value)), stage(**{field: value}), events=EVENTS,
    )
    assert result == ("retain_queue_reconciled", "inconsistent_queue_projection", DRAFT_STAGE["output"],
                      "complete", [])


def test_no_patches_for_unadmitted_input_or_verifier_evidence():
    accepted = verification(proof("expired", 1))
    for original, checks, events in (
        (DRAFT, accepted, None),
        (DRAFT, accepted, True),
        ({**DRAFT, "successes": "1"}, accepted, EVENTS),
        ({**DRAFT, "successes": -1}, accepted, EVENTS),
        (DRAFT, verification(proof("expired", 1), suffix=" trailing prose"), EVENTS),
        (DRAFT, verification(proof("ignored", 1), proof("ignored", 0)), EVENTS),
        (DRAFT, verification(proof("successes", "1")), EVENTS),
    ):
        assert reconcile_queue_answer(DRAFT_STAGE, original, checks, stage(expired=1), events=events) is None

    assert reconcile_queue_answer(
        DRAFT_STAGE, DRAFT, accepted, {**stage(expired=1), "fatal": "provider_failure"}, events=EVENTS,
    ) is None


@pytest.mark.parametrize("invented", ["zz", "c", "abc"])
def test_agreement_cannot_invent_a_name_or_serve_a_future_job(invented):
    checks = verification(proof("served", invented))
    result = reconcile_queue_answer(DRAFT_STAGE, DRAFT, checks, stage(served=invented), events=EVENTS)
    assert result == ("retain_queue_reconciled", "inconsistent_queue_projection",
                      DRAFT_STAGE["output"], "complete", [])


@pytest.mark.parametrize("names,served,possible", [
    (("a", "b", "c", None), "ab", False),  # only one serve
    (("a", "b", None, None), "aa", False),  # no second put of a
    (("a", "a", None, None), "aa", False),  # no reentry after serving a
    (("a", None, "a", None), "aa", True),
    (("a", "aa", None, None), "aaa", True),  # concatenation is ambiguous
    (("aa", "a", None, None), "aaa", True),
    (("a", "b", None, None), "ba", True),  # precedence still depends on the rules
    ((None, "a", "b", None), "ab", False),
])
def test_projection_needs_a_possible_put_and_serve_order(names, served, possible):
    events = tuple(QueueEvent(i, name, 0, 9) if name else QueueEvent(i) for i, name in enumerate(names))
    answer = dict(served=served, successes=2, ignored=0, expired=0, pending=0)
    assert _consistent(answer, events) is possible


@pytest.mark.parametrize("names,served,successes,expired,pending,ignored,possible", [
    (("a", None, "a", "b", None), "aa", 2, 0, 0, 1, False),  # b must enter, too
    (("a", None, "a", "b", None), "aa", 2, 0, 1, 0, True),
    (("a", None, "b", None), "b", 1, 0, 1, 1, False),  # first serve cannot fail
    (("a", None, "b", None), "b", 1, 1, 0, 1, True),
    (("a", "b", None, "c", None), "c", 1, 1, 1, 1, False),  # need two expirations
    (("a", "b", None, "c", None), "c", 1, 2, 0, 1, True),
    (("a", None, "b", None, "c", None), "c", 1, 1, 1, 2, False),
    (("a", "a", None), "a", 1, 1, 0, 0, True),  # expiry then successful reentry
    (("a", "a", None), "a", 1, 0, 1, 0, False),
    (("a", None), "", 0, 0, 1, 1, False),
    (("a", None), "", 0, 1, 0, 1, True),
    ((), "", 0, 0, 0, 0, True),
])
def test_admissions_expirations_and_skipped_serves_share_one_ledger(
    names, served, successes, expired, pending, ignored, possible,
):
    events = tuple(QueueEvent(i, name, 0, i) if name else QueueEvent(i) for i, name in enumerate(names))
    answer = dict(served=served, successes=successes, ignored=ignored, expired=expired, pending=pending)
    assert _consistent(answer, events) is possible


def test_ambiguous_names_can_backtrack_and_budget_exhaustion_preserves_draft(monkeypatch):
    # "a" first would leave "bc" with no put until after the final serve.
    # The other split is "ab" and "c".
    events = (QueueEvent(0, "a", 0, 9), QueueEvent(0, "ab", 0, 9), QueueEvent(1),
              QueueEvent(2, "c", 0, 9), QueueEvent(3), QueueEvent(4, "bc", 0, 9))
    checks = verification(proof("served", "abc"), proof("successes", 2), proof("ignored", 0), proof("pending", 2))
    regenerated = stage(served="abc", successes=2, ignored=0, pending=2)
    result = reconcile_queue_answer(DRAFT_STAGE, DRAFT, checks, regenerated, events=events)
    assert result[:2] == ("commit_queue_reconciled", "independent_field_agreement")
    monkeypatch.setattr("queue_field_reconciliation._MAX_SERVICE_STATES", 1)
    assert reconcile_queue_answer(DRAFT_STAGE, DRAFT, checks, regenerated, events=events) == (
        "retain_queue_reconciled", "inconsistent_queue_projection", DRAFT_STAGE["output"], "complete", [],
    )
