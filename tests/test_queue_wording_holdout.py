"""Second wording holdout, frozen independently before the follow-up refinement."""
from test_queue_wording_controls import (
    AFTER, ALPHA, FOOTER, KNOWN_FIFO, KNOWN_GROUP, RULES, classify, probe_digest,
)

TRACE = """0 put moss 4 10
0 put kiwi 4 10
0 put wren 4 10
1 put edge 0 2
2 put dust -1 1
2 put moss -2 20
2 serve
2 put edge 0 12
2 serve
3 put moss 0 12
3 serve
3 put moss 4 8
3 serve
3 put grit -3 2
1 serve
4 serve
4 serve
6 put pea -5 6"""
# All three manually traced answers use inclusive expiry. Time returns to 1
# after the time-3 group; the final equality deadline tests the last sweep.
AFTER_FIFO = ("mossedgemosskiwiwrenmoss", 6, 4, 2, 0)
GROUP_ALPHA = ("dustedgekiwimosswren", 5, 2, 6, 0)
GROUP_FIFO = ("dustedgemosskiwiwrenmoss", 6, 2, 4, 0)


def question(phase, tie):
    rules = RULES.replace("Before every event", phase).replace(ALPHA, tie)
    return f"{rules.replace('strictly less than', 'less than or equal to')}\n\n{TRACE}\n\n{FOOTER}"


def holdout():
    fifo = (
        "which tied job was added earliest among those still pending",
        "the earliest insertion among the pending jobs",
        "the insertion order of the tied jobs still pending, earliest first",
    )
    group = (
        "After each consecutive group of events at the same time, including the final group,",
        "After the last event of every consecutive run with a common timestamp, including the final run,",
    )
    for index, tie in enumerate(fifo, 1):
        yield f"fifo_{index}", "equivalent", question(AFTER, tie), AFTER_FIFO
    for index, phase in enumerate(group, 1):
        yield f"group_{index}", "equivalent", question(phase, ALPHA), GROUP_ALPHA
    yield "combined", "equivalent", question(group[0], fifo[0]), GROUP_FIFO

    base = question(KNOWN_GROUP, KNOWN_FIFO)
    for name, old, new in (
        ("numerical_priority", "lowest numerical priority", "highest numerical priority"),
        ("admission", "if NAME is not currently pending", "if NAME has never been added before"),
        ("tie_history", KNOWN_FIFO, "the first insertion of each name even across removals and reinsertions"),
        ("tie_reversal", KNOWN_FIFO, "the insertion order of the tied jobs still pending, latest first"),
        ("global", KNOWN_GROUP, "After the last event with each timestamp anywhere in the written trace, including the final group,"),
        ("final_exception", KNOWN_GROUP, "After each consecutive group of events at the same time, except for the final group,"),
    ):
        assert base.count(old) == 1
        yield name, "near_miss", base.replace(old, new), GROUP_FIFO


def test_second_wording_holdout():
    rows = list(holdout())
    assert probe_digest(rows) == "f19dd60cad6526a945ab80bafac8ca7fae302c39ec1da2b7476cdb4ca89e1d1f"
    for name, group, prompt, expected in rows:
        outcome = classify(prompt, expected)
        if name == "group_1":
            assert outcome == "accepted", name
        elif group == "near_miss":
            assert outcome == "abstained", name


if __name__ == "__main__":
    rows = list(holdout())
    print(f"Fixture SHA-256 {probe_digest(rows)}")
    for name, group, prompt, expected in rows:
        print(group, name, classify(prompt, expected))
