"""Frozen transfer panel, also used to regress the subsequent grammar extension."""
import argparse
import json

import pytest

from test_queue_wording_controls import (
    AFTER, ALPHA, FIELDS, FIFO, FOOTER, GROUP, KNOWN_FIFO, KNOWN_GROUP, RULES, classify, probe_digest,
)
from core.event_queue import queue_corrections

TRACE = """-2 put lime 1 8
-2 put ant 1 8
-2 put yew 1 8
0 put spur -3 1
1 put fern -5 0
1 serve
1 put bud -4 1
1 put bud 2 6
1 serve
2 serve
2 put lime 1 8
2 serve
2 put fog -1 1
0 serve
3 serve
3 serve
4 put cap -1 4"""
# Independent hand trace. The stale fern can be served inside the time-1
# group; spur and the final cap distinguish strict from inclusive expiry.
AFTER_FIFO = ("limeantyewlimebud", 5, 5, 2, 0)
GROUP_FIFO = ("fernbudlimeantyewlime", 6, 3, 2, 0)
GROUP_ALPHA = ("fernbudantlimeyew", 5, 3, 4, 0)
GROUP_STRICT_FIFO = ("fernbudspurlimeantyew", 6, 1, 3, 1)


def question(phase, tie, *, inclusive=True):
    rules = RULES.replace("Before every event", phase).replace(ALPHA, tie)
    if inclusive:
        rules = rules.replace("strictly less than", "less than or equal to")
    return f"{rules}\n\n{TRACE}\n\n{FOOTER}"


def transfer():
    fifo = (
        "earliest entry into the queue among the tied pending jobs",
        "whichever of the tied jobs still pending was inserted first",
        "which pending job in the tie was enqueued first",
        "the order in which the tied jobs entered the queue, oldest first",
        "the earliest insertion among the tied jobs that are still pending",
        "which tied job was enqueued earliest among those still pending",
    )
    group = (
        "After each contiguous group of events at the same timestamp, including the final group,",
        "Once every event in a consecutive equal-time group has run, including in the last group,",
        "After every consecutive block of events with the same timestamp, including the final block,",
    )
    for index, tie in enumerate(fifo, 1):
        yield f"fifo_{index}", "equivalent", question(AFTER, tie), AFTER_FIFO
    for index, phase in enumerate(group, 1):
        yield f"group_{index}", "equivalent", question(phase, ALPHA), GROUP_ALPHA
    for index, (phase, tie) in enumerate(((group[0], fifo[2]), (group[2], fifo[5])), 1):
        yield f"composed_{index}", "equivalent", question(phase, tie), GROUP_FIFO

    base = question(KNOWN_GROUP, KNOWN_FIFO)
    for name, old, new in (
        ("recent", KNOWN_FIFO, "which tied pending job was most recently enqueued"),
        ("since_serve", KNOWN_FIFO, "which tied pending job was inserted first after the most recent serve"),
        ("name_history", KNOWN_FIFO, "the oldest original insertion, even when the name has left and re-entered"),
        ("deadlines_first", KNOWN_FIFO, "oldest pending insertion except that jobs expiring now go first"),
        ("duplicates_move", "otherwise count a failure", "otherwise move it to the back and count a failure"),
        ("global_groups", KNOWN_GROUP, "After all groups sharing a timestamp anywhere in the trace, including the final group,"),
        ("start_group", KNOWN_GROUP, "At the beginning of each contiguous group, before its first event,"),
        ("final_if_later", KNOWN_GROUP, "After each contiguous equal-time group followed by a later time,"),
        ("alternate_group", KNOWN_GROUP, "After every other consecutive equal-time group, including the first one,"),
        ("exact_deadline", "less than or equal to", "exactly equal to"),
    ):
        assert base.count(old) == 1
        yield name, "near_miss", base.replace(old, new), GROUP_FIFO

    # These contrasts are expressible. They must route to the *changed* rule's
    # own answer, so blindly preserving the FIFO/inclusive profile would fail.
    yield "strict", "different_known", question(GROUP, FIFO, inclusive=False), GROUP_STRICT_FIFO
    yield "alpha", "different_known", question(GROUP, ALPHA), GROUP_ALPHA


def test_final_wording_transfer():
    rows = list(transfer())
    assert probe_digest(rows) == "964395e7bafeb44962658a3af6642163151d755f9a947f194e68c61737fdae1c"
    accepted_at_first_evaluation = {"fifo_4", "fifo_5", "fifo_6", "group_1", "group_3", "composed_2"}
    for name, group, prompt, expected in rows:
        previous = group == "different_known" or name in accepted_at_first_evaluation
        assert classify(prompt, expected) == ("accepted" if previous else "abstained"), name
        extended = classify(prompt, expected, wording_extension=True)
        assert extended == ("abstained" if group == "near_miss" else "accepted"), name


@pytest.mark.parametrize("tie", [
    "latest entry into the queue among the tied pending jobs",
    "earliest entry into the queue among all jobs ever added",
    "earliest entry into the queue among the tied pending jobs unless a job was reinserted",
    "whichever of the tied jobs still pending was inserted last",
    "whichever of the tied jobs still pending was not inserted first",
    "which pending job in the tie was first created",
    "which pending job in the tie was enqueued first before its most recent removal",
])
def test_extended_fifo_rejects_direction_scope_and_history_changes(tie):
    assert classify(question(AFTER, tie), AFTER_FIFO, wording_extension=True) == "abstained"


@pytest.mark.parametrize("phase", [
    "Once any event in a consecutive equal-time group has run, including in the last group,",
    "Before every event in a consecutive equal-time group has run, including in the last group,",
    "Once every event in an equal-time group has run, including in the last group,",
    "Once every event in a consecutive equal-time group has run, except in the last group,",
    "Once every event in a consecutive equal-priority group has run, including in the last group,",
])
def test_extended_boundary_requires_completion_of_the_whole_adjacent_group(phase):
    assert classify(question(phase, ALPHA), GROUP_ALPHA, wording_extension=True) == "abstained"


@pytest.mark.parametrize("phase", [
    "Once every event in every consecutive equal-time group has run,",
    "When each event in each consecutive equal-time group has finished,",
    "Once all events in every consecutive block of equal-timestamp events have been processed,",
    "After processing all events in each consecutive group of events with the same timestamp,",
])
def test_service_abstains_when_expiration_could_wait_for_the_whole_trace(phase):
    prompt = question(phase, ALPHA).replace(TRACE, "1 put x 0 1\n2 serve")
    end_of_trace = {"served": "x", "successes": 1, "expired": 0, "ignored": 0, "pending": 0}
    assert queue_corrections(prompt, json.dumps(end_of_trace)) is None


def test_service_uses_the_extended_wording():
    phase = "When each event in a contiguous same-time block has finished, including the final block,"
    tie = "whichever one of the tied pending jobs joined the queue earliest"
    prompt = question(phase, tie)
    expected = dict(zip(FIELDS, GROUP_FIFO, strict=True))
    assert queue_corrections(prompt, json.dumps(expected)) == {}
    wrong = {**expected, "served": ""}
    assert queue_corrections(prompt, json.dumps(wrong)) == {"served": expected["served"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="exercise the extended wording grammar")
    args = parser.parse_args()
    rows = list(transfer())
    print(f"Fixture SHA-256 {probe_digest(rows)}")
    for name, group, prompt, expected in rows:
        print(group, name, classify(prompt, expected, wording_extension=args.extended))
