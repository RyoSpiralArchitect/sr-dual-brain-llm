"""Check the prespecified unseen wording split and the pending-entry trace profiles."""

from collections import Counter
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from queue_order_cases import _PHASES, _TIES
from queue_replication_cases import load_cases


def test_replication_cases_freeze_distinct_wordings_and_event_structures():
    cases, digest = load_cases()
    assert digest == "6cd0fda378542a72aedafef321b892221981e7b01ca4b524869fd2009e807653"
    assert Counter(case["group"] for case in cases) == {"compositional": 4, "free": 4, "unsupported": 2}
    assert len({case["id"] for case in cases}) == len(cases) == 10
    profiles, target_clauses, structures = Counter(), [], set()
    for case in cases:
        rules, trace, _ = case["question"].split("\n\n")
        phase = rules.splitlines()[1].split(" remove all pending jobs", 1)[0]
        tie = rules.split("breaking ties by ", 1)[1].split(".\n", 1)[0]
        changes_phase = phase not in _PHASES.values()
        changes_tie = tie not in _TIES.values()
        assert changes_phase or changes_tie
        if changes_phase:
            target_clauses.append(re.findall(r"[a-z0-9]+", phase.lower()))
        if changes_tie:
            target_clauses.append(re.findall(r"[a-z0-9]+", tie.lower()))
        if case["group"] == "unsupported":
            assert case["profile"] is None
        else:
            assert changes_phase == case["profile"].startswith("timestamp_")
            assert changes_tie == case["profile"].endswith("_fifo")
            profiles[(changes_phase, changes_tie)] += 1
        events = [line.split() for line in trace.splitlines()]
        times = sorted({int(event[0]) for event in events})
        structures.add(tuple((times.index(int(event[0])), event[1]) for event in events))
    assert profiles == {(True, False): 3, (False, True): 3, (True, True): 2}
    assert len({tuple(words) for words in target_clauses}) == len(target_clauses) == 12
    assert len(structures) == len(cases)
