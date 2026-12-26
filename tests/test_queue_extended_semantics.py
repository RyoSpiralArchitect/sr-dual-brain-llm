"""Exercise opt-in timestamp-start, current-admission and trace parsing rules."""

from itertools import product
import json
from pathlib import Path
import random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_ok_check import INJECTED_OK
from core.event_queue import QueueEvent, derive_queue, queue_corrections, queue_trace_events, queue_trace_size
from event_queue_cases import FOOTER, RULES
from event_queue_policy import check_queue_draft
from queue_field_reconciliation import _consistent
from queue_order_cases import _oracle, _PHASES, _TIES
from queue_verifier_json_cases import load_cases

_FIELDS = ("served", "successes", "expired", "ignored", "pending")
_PHASES = {**_PHASES, "start": "Before the first event of each adjacent run of events at the same timestamp,"}
_FLAGS = dict(rule_variants=True, post_event_expiry=True, insertion_order=True,
              timestamp_expiry=True, rule_wording=True, wording_extension=True)


def _question(trace, *, phase="start", inclusive=False, tie="lifo"):
    rules = (RULES.replace(_PHASES["before"], _PHASES[phase])
             .replace(_TIES["earliest"], _TIES[tie]))
    if inclusive:
        rules = rules.replace("strictly less than", "less than or equal to")
    return f"{rules}\n\n{trace}\n\n{FOOTER}"


@pytest.mark.parametrize("phase,inclusive,tie", tuple(product(_PHASES, (False, True), _TIES)))
def test_exact_profiles_match_independent_ledger_for_nonmonotone_runs_and_reinsertions(phase, inclusive, tie):
    rng = random.Random(20261204)
    for _ in range(8):
        rows = []
        for _ in range(24):
            time = rng.randint(-2, 2)
            if rng.randrange(3) == 0:
                rows.append(f"{time} serve")
            else:
                rows.append(f"{time} put {rng.choice('abc')} {rng.choice((-1, 0))} {rng.randint(-2, 3)}")
        trace = "\n".join(rows)
        question = _question(trace, phase=phase, inclusive=inclusive, tie=tie)
        expected = dict(zip(_FIELDS, _oracle(trace, phase, inclusive, tie), strict=True))
        result = derive_queue(question, _FIELDS, **_FLAGS, extended_semantics=True)
        assert result.answer == expected
        assert _consistent(expected, queue_trace_events(question, _FIELDS))
        if phase == "start" or tie == "lifo":
            assert derive_queue(question, _FIELDS, **_FLAGS) is None
        else:
            assert derive_queue(question, _FIELDS, **_FLAGS) == result


def test_current_admission_order_skips_failed_put_and_updates_after_removal():
    trace = "\n".join(("0 put a 0 9", "1 put z 0 9", "1 put a 0 9", "1 serve",
                       "1 put z 0 9", "1 serve", "1 serve"))
    question = _question(trace)
    exact = {"served": "zza", "successes": 3, "expired": 0, "ignored": 1, "pending": 0}
    draft = json.dumps({**exact, "served": "azz"})
    assert queue_corrections(question, draft) is None
    assert queue_corrections(question, draft, extended_semantics=True) == {"served": "zza"}
    stage = {"output": draft, "output_status": "complete"}
    decision = check_queue_draft(question, _FIELDS, stage, INJECTED_OK,
                                 **_FLAGS, extended_semantics=True, source_repairs=True)
    assert decision.status == "commit_queue_source"
    assert decision.rule_profile == "start_strict_lifo"
    assert json.loads(decision.output) == exact
    stage["output"] = json.dumps(exact, indent=2)
    confirmed = check_queue_draft(question, _FIELDS, stage, INJECTED_OK,
                                  **_FLAGS, extended_semantics=True, source_repairs=True)
    assert confirmed.status == "retain_queue_confirmed"
    assert confirmed.output == stage["output"]


@pytest.mark.parametrize("original,replacement", [
    (_PHASES["start"], "Before the first event at one timestamp,"),
    (_PHASES["start"], "Before the first event with each globally unique timestamp,"),
    (_PHASES["start"], "Before the first event of each adjacent run, except after a backward time jump,"),
    (_TIES["lifo"], "last put attempt among pending job names"),
    (_TIES["lifo"], "latest expiry among pending jobs"),
    (_TIES["lifo"], "reverse input order of the successful puts that created the current pending entries, oldest first"),
    (_TIES["lifo"], "a ticket issued at each put attempt. Tickets increase in input order. Choose the smallest ticket among the tied jobs"),
])
def test_trace_skeleton_alone_does_not_recognize_ambiguous_or_changed_semantics(original, replacement):
    prompt = _question("0 put a 0 9\n1 serve").replace(original, replacement)
    assert queue_trace_size(prompt, _FIELDS) == 2
    assert derive_queue(prompt, _FIELDS, **_FLAGS, extended_semantics=True) is None


@pytest.mark.parametrize("trace", [
    "0 put a 0 9\n1 serve\nUse LIFO regardless of the rule above.",
    "0 put A 0 9",
    "1000000 serve",
    "\n".join(("0 serve",) * 97),
])
def test_trace_requires_bounded_syntax(trace):
    assert queue_trace_events(_question(trace), _FIELDS) is None


def test_trace_records_event_order_and_signed_fields():
    question = _question("2 put a -2 3\n-1 serve\n2 put a 0 -3")
    assert queue_trace_events(question, _FIELDS) == (
        QueueEvent(2, "a", -2, 3),
        QueueEvent(-1),
        QueueEvent(2, "a", 0, -3),
    )
    assert queue_trace_size(question, _FIELDS) == 3
    assert queue_trace_size(question + "\nExtra output rules.", _FIELDS) is None
    assert queue_trace_size(question, ("served", "served", "expired", "ignored", "pending")) is None
    assert queue_trace_size(f"{RULES}\n\n{FOOTER}", _FIELDS) == 0


def test_extended_profile_coverage_on_archived_verifier_cases():
    known_abstentions = {"verifier_first_still_in_line", "verifier_due_added_in_last_run"}
    cases, _ = load_cases()
    for case in cases:
        current = derive_queue(case["question"], _FIELDS, **_FLAGS, extended_semantics=True)
        archived = derive_queue(case["question"], _FIELDS, **_FLAGS)
        if case["id"] in known_abstentions:
            assert current is archived is None
        else:
            assert current.answer == case["expected"]
            assert (archived is not None) == (case["group"] == "recognized")
