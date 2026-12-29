from collections import Counter
import copy
from dataclasses import replace
import json

import pytest

from scripts import audit_cue_histories as audit
from test_score_cue_dynamics import turn
from test_unconscious_cue_order import simulated


def test_identical_endings_have_distinct_histories_and_conflicting_labels():
    data = audit.order.load(context=True)
    groups = audit.contrasts(data)
    assert Counter(map(len, groups.values())) == {4: 32, 5: 32}
    for (scene, question), cases in groups.items():
        assert {c.question for c in cases} == {question}
        assert len({c.history for c in cases}) == len(cases)
        assert Counter(c.expected for c in cases) == {"target": 2, None: len(cases) - 2}
    assert len({scene for scene, _ in groups}) == 32


def test_no_cross_scene_or_duplicate_credit(monkeypatch):
    data = audit.order.load(context=True)
    sample = next(iter(audit.contrasts(data).values()))[:2]
    data["scenes"] = data["scenes"][:2]
    first = data["scenes"][0]["id"]
    monkeypatch.setattr(audit.order, "cases", lambda s, _: [
        replace(sample[0], expected="target" if s["id"] == first else None)])
    assert not audit.contrasts(data)
    monkeypatch.setattr(audit.order, "cases", lambda s, _: [sample[0], replace(sample[0], expected=None)])
    with pytest.raises(ValueError, match="Duplicated history"):
        audit.contrasts(data)


def test_matching_requires_both_orders_and_keeps_repeated_qa_separate():
    data = audit.order.load(context=True)
    data["scenes"] = data["scenes"][:1]
    sid = data["scenes"][0]["id"]
    groups = audit.contrasts(data)
    left = list(simulated(data))
    pairs = {(a["scene"], a["probe"]): (a, copy.deepcopy(a)) for a in left}
    result = audit.summarize(groups, pairs)
    assert result == dict(groups=2, all_correct=2, all_clean=2, exact=9, decisions=9,
                          final_text_only_ceiling=5, failures=[])
    pairs[sid, "reported"][1]["first"] = turn()
    pairs[sid, "reinforced"][0]["repeat"] = turn(["target"])
    assert audit.summarize(groups, pairs) == dict(
        result, all_correct=1, all_clean=0, exact=8,
        failures=[dict(scene=sid, missed_probes=["reported"])])


def test_modified_or_inconsistent_seed_capture_fails(tmp_path, monkeypatch):
    data = audit.order.load(context=True)
    data["scenes"] = data["scenes"][:1]
    sid = data["scenes"][0]["id"]
    order = audit.order
    monkeypatch.setitem(order.CONTEXT_ARMS, "baseline", order.digest({}))
    record = dict(runtime={}, fixture=order.CONTEXT_SHA, blocked_requests=0, complete=True, orders={
        k: dict(rows=list(simulated(data)), warmup={sid: 0}, failures=[]) for k in order.ORDERS})
    expected = {}
    for seed in order.prior.SEEDS:
        path = tmp_path / f"baseline.{seed}.json"
        path.write_text(json.dumps(dict(record, hash_seed=seed)))
        expected[seed] = order.digest(record["orders"])
    assert len(audit.archived_pairs(tmp_path, "baseline", data, expected)) == 32
    record["orders"]["foil_first"]["rows"][0]["first"] = turn()
    path.write_text(json.dumps(dict(record, hash_seed=seed)))
    with pytest.raises(ValueError, match="retained"):
        audit.archived_pairs(tmp_path, "baseline", data, expected)
    expected[seed] = order.digest(record["orders"])
    with pytest.raises(ValueError, match="seeds disagree"):
        audit.archived_pairs(tmp_path, "baseline", data, expected)
