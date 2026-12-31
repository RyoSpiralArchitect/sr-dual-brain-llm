"""The punctuation ablation must keep all roles and both delivery orders aligned."""
from collections import Counter
from copy import deepcopy
import json

import pytest

from scripts import benchmark_question_boundary as run
from scripts import reproduce_dialogue_flow as replay
from scripts import score_question_boundary as score
from test_question_owner_benchmark import perfect


def test_new_inventory_changes_only_pauses_and_relevant_resident_count():
    marked, stripped, sparse = (run.scheduled(p) for p in ("courtesy", "unmarked", "sparse"))
    older = {s[3] for p in ("flow", "transfer", "possession") for s in run.scheduled(p)}
    assert len(marked) == len(stripped) == 576 and len(sparse) == 320
    assert not {s[3] for s in marked} & older
    for a, b in zip(marked, stripped, strict=True):
        assert a[:5] == b[:5] and a[6] == b[6]
        pause = "," if a[0].startswith("en") else "、"
        assert [x.replace(pause, "") for x in a[5]] == [x.replace(pause, "") for x in b[5]]
        if a[1].startswith(("bare_", "split_")):
            assert a[5][0].count(pause) == b[5][0].count(pause) + 1
            assert a[5][1] == b[5][1]
    assert all(row[1].split("_")[0] in run.cases.FAMILIES for row in sparse)


def test_same_number_of_errors_does_not_make_two_conditions_equivalent():
    rows = list(perfect("swaps"))[:5]
    paired = deepcopy(rows)
    rows[0]["orders"][1]["turns"][0]["delivered"] = ["other"]
    paired[1]["orders"][1]["turns"][0]["delivered"] = ["other"]
    paired[2]["orders"] = [{"refused": True}, {"refused": True}]
    paired[3]["orders"][1]["turns"][0]["planned"] = ["other"]
    assert score.compare_pause(rows, paired) == dict(
        observed=4, identical_delivery=2, identical_observation=1, restored=1, lost=1)
    with pytest.raises(ValueError, match="Unpaired"):
        score.compare_pause(rows, paired[::-1])


def test_reproduction_reuses_identical_workers_and_keeps_the_failed_gates():
    planned = replay.plans(True)
    assert len(planned) == len(set(planned)) == 63
    assert set(replay.plans(False)) == {("corrected", arm) for arm in ("voice", "clause")}
    receipt = json.loads(replay.RECEIPT.read_bytes())
    assert receipt["schedules"] == {p: run.fixture(p) for p in (*score.prior.PANELS, *run.EXTRA)}
    assert receipt["runtimes"] == run.ENGINES
    assert {k: v["passed"] for k, v in receipt["reports"].items()} == {
        "first": False, "second": False, "third": True}
    for panel, arm, *_ in receipt["observations"]:
        assert (panel, arm) in planned


def test_quoted_owner_changes_position_without_changing_words_or_evidence():
    rows = replay.quoted.scheduled("quote")
    assert len(rows) == 384
    for personal, other in zip(rows[::2], rows[1::2], strict=True):
        assert personal[2:5] == other[2:5]
        assert personal[5][0] != other[5][0]
        assert Counter(personal[5][0]) == Counter(other[5][0])
        assert personal[5][1] == other[5][1]
        assert set(personal[6]) == {2} and not other[6]
