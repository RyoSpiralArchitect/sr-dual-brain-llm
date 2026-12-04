"""Exercise evidence recovery, typed field agreement and queue conservation."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from queue_field_reconciliation import (
    inspect_queue_verification,
    queue_reconciliation_values,
    reconcile_queue_answer,
)


QUESTION = "1 put ab 0 1\n1 serve\n2 put c 0 3\n2 put c 0 3"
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
        DRAFT_STAGE, DRAFT, checks, stage(expired=1, ignored=0, pending=9, served="surprise"), event_count=4,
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
    assert reconcile_queue_answer(DRAFT_STAGE, DRAFT, checks, regenerated, event_count=4) == (
        "retain_queue_reconciled", "no_independent_field_agreement", DRAFT_STAGE["output"], "complete", [],
    )


@pytest.mark.parametrize(("field", "value"), [("pending", 3), ("served", "")])
def test_preserves_draft_when_patch_is_inconsistent(field, value):
    result = reconcile_queue_answer(
        DRAFT_STAGE, DRAFT, verification(proof(field, value)), stage(**{field: value}), event_count=4,
    )
    assert result == ("retain_queue_reconciled", "inconsistent_queue_projection", DRAFT_STAGE["output"],
                      "complete", [])


def test_no_patches_for_unadmitted_input_or_verifier_evidence():
    accepted = verification(proof("expired", 1))
    for original, checks, count in (
        (DRAFT, accepted, None),
        (DRAFT, accepted, True),
        ({**DRAFT, "successes": "1"}, accepted, 4),
        ({**DRAFT, "successes": -1}, accepted, 4),
        (DRAFT, verification(proof("expired", 1), suffix=" trailing prose"), 4),
        (DRAFT, verification(proof("ignored", 1), proof("ignored", 0)), 4),
        (DRAFT, verification(proof("successes", "1")), 4),
    ):
        assert reconcile_queue_answer(DRAFT_STAGE, original, checks, stage(expired=1), event_count=count) is None

    assert reconcile_queue_answer(
        DRAFT_STAGE, DRAFT, accepted, {**stage(expired=1), "fatal": "provider_failure"}, event_count=4,
    ) is None


def test_agreement_with_source_quotes_still_allows_a_semantically_wrong_value():
    checks = verification(proof("served", "zz"))
    result = reconcile_queue_answer(DRAFT_STAGE, DRAFT, checks, stage(served="zz"), event_count=4)
    assert result[:2] == ("commit_queue_reconciled", "independent_field_agreement")
    assert json.loads(result[2])["served"] == "zz"
