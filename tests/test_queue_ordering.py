"""Check insertion identities and expiry at written-order timestamp boundaries."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_ok_check import INJECTED_OK
from event_queue_cases import FOOTER, RULES
from event_queue_check import derive_queue, derive_queue_answer
from event_queue_policy import check_queue_draft


FIELDS = ("served", "successes", "expired", "ignored", "pending")
AT_TIMESTAMP = "After all events at one timestamp, before advancing to another timestamp or finishing,"
FIFO = "first insertion among pending jobs"


def question(trace, *, phase="Before every event", tie="alphabetically earliest name", inclusive=False):
    rules = RULES.replace("Before every event", phase).replace("alphabetically earliest name", tie)
    if inclusive:
        rules = rules.replace("strictly less than", "less than or equal to")
    return f"{rules}\n\n{trace}\n\n{FOOTER}"


def test_fifo_uses_current_successful_insertion_after_numeric_priority():
    q = question("""0 put mid 2 9
0 put alpha 2 9
0 put zen 2 9
0 put urgent -1 9
1 put mid -5 1
1 serve
1 serve
1 put mid 2 9
1 serve
1 serve
1 serve""", tie=FIFO)
    got = derive_queue(q, FIELDS, insertion_order=True)
    assert got.rule_profile == "strict_fifo"
    assert got.answer == {"served": "urgentmidalphazenmid", "successes": 5, "expired": 0,
                          "ignored": 1, "pending": 0}
    assert derive_queue(q, FIELDS, rule_variants=True, post_event_expiry=True, timestamp_expiry=True) is None


def test_fifo_expired_job_is_reinserted_behind_surviving_peer():
    q = question("""0 put alpha 0 1
0 put zen 0 8
2 put alpha 0 8
2 serve""", tie=FIFO)
    assert derive_queue_answer(q, FIELDS, insertion_order=True) == {
        "served": "zen", "successes": 1, "expired": 1, "ignored": 0, "pending": 1,
    }


def test_timestamp_groups_use_consecutive_numeric_times_and_sweep_after_last_action():
    q = question("""-0 put mid 0 -1
00 serve
1 put beta 2 0
0 serve
1 put lost 2 0
1 put lost 1 3""", phase=AT_TIMESTAMP)
    got = derive_queue(q, FIELDS, timestamp_expiry=True)
    assert got.rule_profile == "timestamp_strict_earliest"
    assert got.answer == {"served": "mid", "successes": 1, "expired": 2, "ignored": 2, "pending": 0}
    assert derive_queue(q, FIELDS, rule_variants=True, post_event_expiry=True, insertion_order=True) is None


@pytest.mark.parametrize("phase,inclusive,required,profile", [
    ("Before every event", True, ("rule_variants", "insertion_order"), "inclusive_fifo"),
    ("After every event", False, ("post_event_expiry", "insertion_order"), "after_strict_fifo"),
    (AT_TIMESTAMP, False, ("timestamp_expiry", "insertion_order"), "timestamp_strict_fifo"),
    (AT_TIMESTAMP, True, ("rule_variants", "timestamp_expiry", "insertion_order"), "timestamp_inclusive_fifo"),
])
def test_independently_enabled_phases_compose_with_fifo(phase, inclusive, required, profile):
    q = question("0 put mid -1 9\n0 put a -1 9\n0 serve", phase=phase, tie=FIFO, inclusive=inclusive)
    flags = dict.fromkeys(required, True)
    got = derive_queue(q, FIELDS, **flags)
    assert got.rule_profile == profile
    assert got.answer == {"served": "mid", "successes": 1, "expired": 0, "ignored": 0, "pending": 1}
    for flag in required:
        assert derive_queue(q, FIELDS, **{**flags, flag: False}) is None


def test_timestamp_rule_checks_boundary_at_group_end():
    trace = "1 put z 1 1\n1 put a 1 8\n2 serve"
    args = {"phase": AT_TIMESTAMP, "tie": "alphabetically latest name"}
    flags = {"timestamp_expiry": True, "rule_variants": True}
    assert derive_queue_answer(question(trace, **args), FIELDS, **flags) == {
        "served": "z", "successes": 1, "expired": 0, "ignored": 0, "pending": 1,
    }
    q = question(trace, **args, inclusive=True)
    got = derive_queue(q, FIELDS, **flags)
    assert got.rule_profile == "timestamp_inclusive_latest"
    assert got.answer == {"served": "a", "successes": 1, "expired": 1, "ignored": 0, "pending": 0}
    assert derive_queue(q, FIELDS, timestamp_expiry=True) is None


@pytest.mark.parametrize("old,new", [
    (FIFO, "most recent insertion among pending jobs"),
    (FIFO, FIFO + " or alphabetically earliest name"),
    (AT_TIMESTAMP, "After the final occurrence of each timestamp,"),
    ("0 serve", "0 serve\n0 serve and expire immediately"),
])
def test_unrecognized_timing_ties_or_actions_still_fall_through(old, new):
    q = question("0 serve", phase=AT_TIMESTAMP, tie=FIFO).replace(old, new)
    assert derive_queue(q, FIELDS, rule_variants=True, post_event_expiry=True,
                        timestamp_expiry=True, insertion_order=True) is None


def test_ordering_policy_retains_correct_bytes_and_requires_native_review_for_repair():
    q = question("1 put mid 2 0\n1 put a 2 0\n1 serve", phase=AT_TIMESTAMP, tie=FIFO)
    truth = {"ignored": 0, "pending": 0, "served": "mid", "successes": 1, "expired": 1}
    flags = dict(insertion_order=True, timestamp_expiry=True, source_repairs=True)
    correct = {"output": json.dumps(truth, indent=2), "output_status": "complete"}
    retained = check_queue_draft(q, FIELDS, correct, INJECTED_OK, **flags)
    assert retained.status == "retain_queue_confirmed"
    assert retained.output == correct["output"]
    wrong = {**correct, "output": json.dumps({**truth, "served": "a"})}
    repaired = check_queue_draft(q, FIELDS, wrong, INJECTED_OK, **flags)
    assert repaired.rule_profile == "timestamp_strict_fifo"
    assert repaired.mismatched_fields == ("served",)
    assert repaired.status == "commit_queue_source"
    assert json.loads(repaired.output) == truth
    assert check_queue_draft(q, FIELDS, wrong, {}, **flags).status == "critic_unavailable"
