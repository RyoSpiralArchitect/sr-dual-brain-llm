"""Worker scoring keeps negative releases and post-consumption state separate."""
from copy import deepcopy

import pytest

from scripts import benchmark_role_workers as study
from scripts import score_role_workers as score


@pytest.mark.parametrize("panel,count", [("worker", 160), ("direct", 256), ("extra", 56), ("speech", 256), ("boundaries", 256)])
def test_worker_inventories(panel, count):
    schedules = list(study.schedules(panel))
    assert len(schedules) == len({(s, k) for s, k, *_ in schedules}) == count
    for _, _, a, b, _, qs, targets in schedules:
        assert a != b and qs
        assert set(targets) <= set(range(1, len(qs)+1))
        assert not study.gold_steps(qs, targets)[-1]


def sample():
    a = dict(planned=["target"], delivered=[], emerged=[], markers=[])
    b = dict(planned=[], delivered=[], emerged=[], markers=[])
    return dict(gold=[["target"], []], orders=deepcopy([
        dict(refused=False, turns=[deepcopy(a), deepcopy(b)]) for _ in range(2)]))


def test_changed_plans_count_separately_after_a_new_delivery():
    old, new = sample(), sample()
    for o in new["orders"]:
        o["turns"][0].update(delivered=["target"], emerged=["target"], markers=["target"])
        o["turns"][1]["planned"] = ["foil"]
    delta = score.compare([old], [new])
    assert delta["gains"] == 1 and delta["after_divergence"] == 2 and delta["changed_plans"] == 0
    new["orders"][0]["turns"][0]["planned"] = ["foil"]
    new["orders"][0]["turns"][1]["markers"] = ["target"]
    delta = score.compare([old], [new])
    assert delta["changed_plans"] == delta["new_exposures"] == 1


def test_unavailable_path_is_never_counted_as_a_silent_control():
    old, new = sample(), sample()
    for item in new["orders"]:
        item["refused"] = True
    assert score.compare([old], [new])["dropped"] == 1
