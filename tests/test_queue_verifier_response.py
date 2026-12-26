"""Check the opt-in verifier repair against strict JSON and source evidence."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from coordinated_policy import inspect_draft, select_route, supported_claims
from queue_verifier_response import normalize_verifier_response


QUESTION = "Set count to 4."
DRAFT = {"count": 2}
CLAIM = {"field": "count", "found": 2, "replacement": 4}


def report(*, value=4, quote="count to 4"):
    return json.dumps({"fields": [{
        "field": "count", "value": value, "evidence": [{"line": 1, "quote": quote}],
        "derivation": "Use the stated count.",
    }]})


@pytest.mark.parametrize("suffix", ["]}", " ]} \t\r\n"])
def test_redundant_close_is_removed_preserving_verifier_bytes(suffix):
    expected = " \r\n" + report()
    actual = normalize_verifier_response(expected + suffix)
    assert actual == expected + (" " if suffix.startswith(" ") else "")
    assert normalize_verifier_response(actual) == actual


@pytest.mark.parametrize("suffix", [
    "", " ", "]", "}", " ] }", "]}]}", "]} note", "]}\u00a0", "\n{}", "\n```",
])
def test_other_tails_are_unchanged(suffix):
    original = report() + suffix
    assert normalize_verifier_response(original) == original


@pytest.mark.parametrize("prefix", [
    None,
    {"fields": []},
    ' ```json\n{"fields":[]}',
    '{"fields":{}}',
    '{"fields":[],"fields":[]}',
    '{"fields":[], "notes":""}',
    '{"fields":[0]}',
    '{"fields":[{"field":"count","value":4}]}',
    '{"fields":[{"field":"count","value":NaN,"evidence":[],"derivation":"claim"}]}',
    '{"fields":[{"field":"count","value":4,"evidence":[],"derivation":"claim","value":0}]}',
])
def test_prefix_must_be_one_strict_verifier_envelope(prefix):
    original = prefix + "]}" if isinstance(prefix, str) else prefix
    assert normalize_verifier_response(original) == original


def test_recovery_exposes_existing_corroboration_and_evidence_checks():
    recovered = normalize_verifier_response(report() + "]}")
    checks = inspect_draft(QUESTION, DRAFT, recovered)
    approved = supported_claims([CLAIM], checks)
    assert approved == [CLAIM]
    assert select_route(DRAFT, checks, approved).changes == {"count": 4}

    bad_evidence = normalize_verifier_response(report(quote="missing quote") + "]}")
    checks = inspect_draft(QUESTION, DRAFT, bad_evidence)
    assert checks[0]["status"] == "invalid_evidence"
    assert not supported_claims([CLAIM], checks)

    incorrect_value = normalize_verifier_response(report(value=2) + "]}")
    checks = inspect_draft(QUESTION, DRAFT, incorrect_value)
    assert not supported_claims([CLAIM], checks)
    assert select_route(DRAFT, checks, []).changes == {}
