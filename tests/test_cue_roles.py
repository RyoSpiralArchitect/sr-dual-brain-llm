"""Check the frozen study independently of the direction of its result."""
from collections import Counter
from copy import deepcopy

import pytest

from core.associative_echo import _terms
from core.memory_scope import normalize_name
from scripts import benchmark_cue_retention as old
from scripts import benchmark_cue_roles as bench
from scripts import cue_role_cases as cases
from scripts import score_cue_roles as score
from scripts import cue_competition_cases as fresh
from scripts import cue_dynamics_cases as earlier
from scripts import cue_order_cases as previous
from scripts import intent_echo_cases as original
from test_cue_competition import observation


def test_reversals_change_roles_without_changing_the_words():
    data = cases.load()
    questions, topics = set(), set()
    for scene in data["scenes"]:
        paths = {k: (q, g) for k, q, g in cases.probes(scene, data)}
        questions.update(q for turns, _ in paths.values() for q in turns)
        topics.update([scene["target"], scene["foil"]])
        assert Counter(w for _, g in paths.values() for w in g.values()) == {
            "target": 7, "foil": 1, "detour": 4}
        assert sum(len(q) + 1 for q, _ in paths.values()) == 155
        for direct, inverse in (("category", "reversed"), ("referent", "reversed_referent")):
            q, g = paths[direct]
            x, y = paths[inverse]
            assert q[:-1] == x[:-1] and q[-1] != x[-1] and g == {6: "target"} and y == {}
            assert cases.tokens(q[-1]) == cases.tokens(x[-1])
            for tail in (q[-1], x[-1], scene["authored"]):
                common = _terms(normalize_name(tail))
                assert common & _terms(normalize_name(q[4])) == {scene["word"]}
                assert common & _terms(normalize_name(scene["target"])) == {scene["anchor"]}
        for k in ("category", "referent", "neutral", "displaced", "missing_second"):
            assert paths[k][0][-1] == scene["question"]
        for pair in ("both", "both_referent", "aside"):
            assert paths[pair][0][4] == paths[pair][0][-1]
    assert len(questions) == 430 and len(topics) == 64
    for other, expand in ((fresh.load(), fresh.cases), (previous.load(context=True), previous.cases),
                          (previous.load(), previous.cases), (earlier.load(), earlier.cases),
                          (original.load(), original.probes), (original.load(transfer=True), original.probes)):
        for s in other["scenes"]:
            assert not topics.intersection([s["target"], s["foil"]])
            assert not questions.intersection(q for p in expand(s, other) for q in (*p.history, p.question))
    prior = old.load("retention")[1]
    for s in prior["scenes"]:
        assert not topics.intersection([s["target"], s["foil"]])
        assert not questions.intersection(q for _, turns, _ in old.probes(s, prior, "retention") for q in turns)


def sample(monkeypatch):
    data = cases.load()
    s = data["scenes"][0]
    plan = [old.metadata(s, *probe) for probe in cases.probes(s, data)]
    rows = []
    for fields in plan:
        turns = []
        for role in [*fields["expected"], None]:
            detour = role == "detour"
            turn = dict(observation(["new"] if detour else [role] if role else []), fifth=detour)
            if detour:
                turn["consult"] = []
            turns.append(turn)
        turns[4]["cue"].update(level=5, peak=5, event="faded")
        seen = dict(pending=True, distinct=True, isolated=True, fresh=True)
        rows.append(dict(fields, turns=turns, sixth=seen, warmup=0, qa=True, latent=True))
    files = {"core/fake": "fixture"}
    monkeypatch.setitem(score.PINS, "bound", bench.digest(files))
    record = dict(arm="bound", shortcut=False, complete=True, runtime=files, hash_seed="0",
                  blocked_requests=0, fixture=cases.SHA256, refused={k: [] for k in old.ORDERS},
                  orders={k: deepcopy(rows) for k in old.ORDERS})
    return record, ("bound", "0", plan)


def test_second_return_does_not_hide_a_miss_and_a_reversal_requires_both_orders(monkeypatch):
    r, args = sample(monkeypatch)
    before = score.validate(deepcopy(r), *args)
    ix = {p["probe"]: p for p in r["orders"]["foil_first"]}
    ix["category"]["turns"][5]["delivered"] = ["foil"]
    ix["both"]["turns"][5]["delivered"] = []
    ix["both_referent"]["turns"][7]["fifth"] = False
    ix["reversed_referent"]["turns"][5]["delivered"] = ["target"]
    ix["neutral"]["turns"][-1]["delivered"] = ["target"]
    changed = score.validate(r, *args)
    summary = score.summarize(changed)
    assert (summary["clean"], summary["missing"], summary["wrong_source"]) == (15, 1, 2)
    assert summary["unwanted"] == summary["repeat"] == 1
    assert summary["correct"] == {"target": 5, "foil": 1, "detour": 3}
    assert score.contrast(changed)["both_clean"] == 0
    assert score.compare(before, changed)["lost"] == 5
    assert len(score.unexpected(changed) - score.unexpected(before)) == 4


@pytest.mark.parametrize("tamper", [
    lambda a: a["refused"]["target_first"].append("en301"),
    lambda a: a.update(arm="shortcut"),
    lambda a: a.update(shortcut=True),
    lambda a: a.update(blocked_requests=False),
    lambda a: a["runtime"].clear(),
    lambda a: a["orders"].pop("target_first"),
    lambda a: a["orders"]["target_first"].pop(),
    lambda a: a["orders"]["target_first"][0]["turns"][4].update(fifth=True),
    lambda a: a["orders"]["target_first"][0]["sixth"].update(distinct=False),
    lambda a: a["orders"]["target_first"][0]["sixth"].update(pending=False),
    lambda a: a["orders"]["target_first"][0].update(latent=False),
])
def test_unpaired_or_inconsistent_runs_are_rejected(monkeypatch, tamper):
    r, args = sample(monkeypatch)
    tamper(r)
    with pytest.raises(ValueError):
        score.validate(r, *args)
