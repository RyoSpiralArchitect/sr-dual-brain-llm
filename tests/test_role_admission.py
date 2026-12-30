"""A restored observation is distinct from a better decision on shared paths."""
from collections import Counter
from copy import deepcopy

import pytest

from core.associative_echo import _terms
from core.memory_scope import normalize_name
from scripts import benchmark_role_admission as bench
from scripts import score_role_admission as score
from test_cue_roles import sample


def test_new_collisions_and_same_token_reversals():
    data = bench.load()
    old = bench.cases.load()
    words = {s[k] for s in old["scenes"] for k in ("anchor", "word")}
    previous = {q for s in old["scenes"] for _, qs, _ in bench.cases.probes(s, old) for q in qs}
    current = {q for s in data["scenes"] for _, qs, _ in bench.cases.probes(s, data) for q in qs}
    current.update(p[k] for p in data["pairs"] for k in ("description", "control"))
    assert len(current) == 318 and current.isdisjoint(previous)
    for s in data["scenes"]:
        assert not {s["anchor"], s["word"]}.intersection(words)
        paths = list(bench.cases.probes(s, data))
        assert Counter(w for _, _, g in paths for w in g.values()) == {"target": 7, "foil": 1, "detour": 4}
        for key in ("question", "reverse", "authored"):
            focus = _terms(normalize_name(s[key]))
            assert focus & _terms(normalize_name(s["target"])) == {s["anchor"]}
            for other in ("aside", "related"):
                assert focus & _terms(normalize_name(s[other])) == {s["word"]}


def test_storage_and_disposition_are_checked_independently():
    plan = [{"id": "p", "disposition": "withdraw"}]
    rows = [dict(id="p", description=dict(disposition="neutral", stored=True),
                 control=dict(disposition="withdraw", stored=False))]
    assert score.admissions(plan, rows)[1] == {"p"}
    rows[0]["control"]["stored"] = True
    stats, keys = score.admissions(plan, rows)
    assert not keys and stats["false_storage"] == ["p"] and not stats["wrong_disposition"]
    rows[0]["control"].update(stored=False, disposition="ambiguous")
    stats, keys = score.admissions(plan, rows)
    assert not keys and not stats["false_storage"] and stats["wrong_disposition"] == [["p", "control", "ambiguous"]]
    with pytest.raises(ValueError):
        score.admissions(plan, [])


def test_refused_path_is_neither_a_miss_nor_a_correct_silence(monkeypatch):
    record, args = sample(monkeypatch)
    after = score.first.validate(record, *args)
    before = deepcopy(after[1:])
    before[0][0]["turns"][5]["delivered"] = []
    changes = score.compare(before, after)
    assert changes["new_paths"] == changes["new_clean"] == 1
    assert changes["common"] == 19 and changes["gained"] == 1
    assert changes["lost"] == changes["dropped"] == 0
    assert score.compare(after, before)["dropped"] == 1
