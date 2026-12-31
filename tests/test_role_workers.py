"""Worker scoring keeps negative releases and post-consumption state separate."""
import asyncio
from copy import deepcopy
import json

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


def test_worker_capture_cannot_be_relabelled_or_smuggle_different_metadata(tmp_path):
    path = tmp_path / "directcompact0.json"
    for metadata in (
        {"hash_seed": "818", "panel": "direct", "parallel_paths": 1},
        {"hash_seed": "0", "panel": "extra", "parallel_paths": 1},
        {"hash_seed": "0", "panel": "direct", "parallel_paths": True},
        {"hash_seed": "0", "panel": "direct", "parallel_paths": 99},
    ):
        path.write_text(json.dumps({"run": metadata}))
        with pytest.raises(ValueError, match="Worker run"):
            score.read(tmp_path, "direct", "compact", "0")


@pytest.mark.asyncio
async def test_bound_the_number_of_simultaneous_paths_and_emit_canonical_order(tmp_path, monkeypatch):
    cases = list(study.schedules("extra"))[:8]
    monkeypatch.setattr(study, "schedules", lambda *_: cases)
    waiting = asyncio.Event()
    workspaces = set()
    live = peak = 0

    async def path(study, es, work, qs, a, b, warm, reverse, compact):
        nonlocal live, peak
        assert work.is_dir() and work not in workspaces
        workspaces.add(work)
        live += 1
        peak = max(live, peak)
        if live == 2:
            waiting.set()
        try:
            await asyncio.wait_for(waiting.wait(), timeout=1)
            return reverse
        finally:
            live -= 1

    monkeypatch.setattr(study, "path", path)
    rows = []
    await study.collect(None, None, tmp_path, rows, "extra", 2)
    assert live == 0 and peak == 2 and len(workspaces) == len(cases) * 2
    assert [(r["scene"], r["probe"]) for r in rows] == [(s, k) for s, k, *_ in cases]
    assert all(r["orders"] == [False, True] for r in rows)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_a_failed_path_drains_its_siblings_before_the_guard_exits(tmp_path, monkeypatch):
    active = asyncio.Event()
    closed = asyncio.Event()

    async def path(*args):
        if not active.is_set():
            active.set()
            try:
                await asyncio.wait_for(asyncio.Event().wait(), timeout=1)
            finally:
                closed.set()
        raise ValueError("Simulated path failure")

    monkeypatch.setattr(study, "path", path)
    with pytest.raises(ValueError, match="Simulated path"):
        await study.collect(None, None, tmp_path, [], "extra", 2)
    assert closed.is_set() and not list(tmp_path.iterdir())
