"""Independent wording probes for the queue decoder; run directly to print coverage."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_ok_check import INJECTED_OK
from event_queue_cases import FOOTER, RULES

TRACE = """0 put reed 1 8
0 put apex 1 8
0 put zima 1 8
0 put due -2 1
1 put gone -4 0
1 serve
1 put gone -4 4
2 serve
2 serve
2 put end -3 1
1 serve
3 serve
3 serve
4 put tail 0 4"""
FIFO = "first insertion among pending jobs"
AFTER = "After every event"
GROUP = "After all events at one timestamp, before advancing to another timestamp or finishing,"
ALPHA = "alphabetically earliest name"
KNOWN_FIFO = "which tied job was inserted first among those still pending"
KNOWN_GROUP = "After each consecutive run of events with the same time, including the final run,"
FIELDS = ("served", "successes", "expired", "ignored", "pending")

# Hand-traced. In group mode the stale first 'gone' survives to be served;
# expiry on equality determines whether 'due' or a tied peer is served.
AFTER_FIFO = ("reedgoneapexzima", 4, 4, 2, 0)
GROUP_ALPHA = ("gonegoneapexreedzima", 5, 3, 1, 0)
GROUP_FIFO = ("gonegonereedapexzima", 5, 3, 1, 0)
GROUP_STRICT_FIFO = ("gonegoneduereedapexzima", 6, 1, 0, 1)


def prompt(phase, tie, strict=False):
    rules = RULES.replace("Before every event", phase).replace(ALPHA, tie)
    if not strict:
        rules = rules.replace("strictly less than", "less than or equal to")
    return f"{rules}\n\n{TRACE}\n\n{FOOTER}"


def probes():
    fifo = [
        "which tied job was added first among those still pending",
        "which tied job was inserted earliest among those still pending",
        "earliest insertion among pending jobs",
        "the order in which the tied pending jobs were inserted",
    ]
    group = [
        "After each consecutive run of events at the same timestamp, including the final run,",
        "After each consecutive group of events with the same timestamp, including the final group,",
        "After each run of consecutive events with the same time, including the final run,",
        "When the last event of each contiguous block with equal timestamps has been processed, including at end of input,",
    ]
    yield "canonical_fifo", "known", prompt(AFTER, FIFO), AFTER_FIFO
    yield "canonical_group", "known", prompt(GROUP, ALPHA), GROUP_ALPHA
    yield "observed_fifo", "known", prompt(AFTER, KNOWN_FIFO), AFTER_FIFO
    yield "observed_group", "known", prompt(KNOWN_GROUP, ALPHA), GROUP_ALPHA
    yield "combined_inclusive", "known", prompt(KNOWN_GROUP, KNOWN_FIFO), GROUP_FIFO
    yield "combined_strict", "known", prompt(KNOWN_GROUP, KNOWN_FIFO, strict=True), GROUP_STRICT_FIFO
    for i, clause in enumerate(fifo, 1):
        yield f"fifo_{i}", "novel", prompt(AFTER, clause), AFTER_FIFO
    for i, clause in enumerate(group, 1):
        yield f"group_{i}", "novel", prompt(clause, ALPHA), GROUP_ALPHA
    for i in (0, 2):
        yield f"combined_{i+1}", "novel", prompt(group[i], fifo[i]), GROUP_FIFO

    base = prompt(KNOWN_GROUP, KNOWN_FIFO)
    for name, old, new in (
        ("last", "inserted first", "inserted last"),
        ("negation", "was inserted first", "was not inserted first"),
        ("newest", KNOWN_FIFO, "most recent insertion among pending jobs"),
        ("unless", KNOWN_FIFO, KNOWN_FIFO + " unless a name starts with z"),
        ("removed", "those still pending", "those already removed"),
        ("initial_not_current", KNOWN_FIFO, "which job was first inserted across its entire history"),
        ("before_group", "After each consecutive run", "Before each consecutive run"),
        ("global_time", KNOWN_GROUP, "After the last occurrence anywhere in the input of each timestamp,"),
        ("except_end", "including the final run", "excluding the final run"),
        ("next_time", "the event time.", "the next event time."),
        ("opposite_expiry", "less than or equal to", "greater than or equal to"),
        ("reverse_order", "in written order", "in reverse written order"),
        ("unknown_action", "1 serve\n1 put gone", "1 cancel gone\n1 put gone"),
        ("footer", "exactly these keys", "at least these keys"),
    ):
        assert base.count(old) == 1
        yield name, "near_miss", base.replace(old, new), GROUP_FIFO


def classify(question, expected_values):
    from event_queue_policy import check_queue_draft

    expected = dict(zip(FIELDS, expected_values, strict=True))
    wrong = {**expected, "successes": expected["successes"] + 1}
    statuses = []
    for answer in (expected, wrong):
        text = json.dumps(answer, indent=1)
        draft = {"fatal": None, "output_status": "complete", "output": text}
        decision = check_queue_draft(question, FIELDS, draft, INJECTED_OK, source_repairs=True,
                                     rule_variants=True, post_event_expiry=True, insertion_order=True,
                                     timestamp_expiry=True, rule_wording=True)
        statuses.append(decision.status)
        if decision.output is not None:
            assert json.loads(decision.output) == expected
            if answer is expected:
                assert decision.output == text
    if statuses == ["unsupported_question", "unsupported_question"]:
        return "abstained"
    assert statuses == ["retain_queue_confirmed", "commit_queue_source"]
    return "accepted"


def probe_digest(rows):
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def test_wording_controls():
    rows = list(probes())
    assert probe_digest(rows) == "e5e441eb50a7b95caa7ca03d8c7e8961198affe097668993644ee63067364d03"
    for name, group, question, expected in rows:
        decision = classify(question, expected)
        # These two held-out spellings were accepted in the frozen evaluation.
        if group == "known" or name in {"group_1", "group_2"}:
            assert decision == "accepted", name
        elif group == "near_miss":
            assert decision == "abstained", name


if __name__ == "__main__":
    rows = list(probes())
    print(f"Fixture SHA-256 {probe_digest(rows)}")
    for name, group, question, expected in rows:
        print(group, name, classify(question, expected))
