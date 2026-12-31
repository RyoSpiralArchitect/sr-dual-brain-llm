from collections import Counter
import copy
from types import SimpleNamespace

import pytest

from scripts import benchmark_unconscious_cue_order as engine
from scripts import cue_dynamics_cases as previous
from scripts import cue_order_cases as suite
from scripts import intent_echo_cases as earlier
from scripts import score_cue_order as scorer
from test_score_cue_dynamics import turn


@pytest.mark.parametrize("context", [False, True])
def test_new_order_study_has_independent_text_and_matched_interventions(context):
    data = suite.load(context=context)
    scenes = data["scenes"]
    assert Counter((s["language"], s["register"]) for s in scenes) == {
        (lang, r): 4 for lang in ("en", "ja") for r in range(4)}
    assert len({s["id"] for s in scenes}) == 32
    assert len({s[k] for s in scenes for k in ("focus", "rival")}) == 64
    assert len({s[k] for s in scenes for k in ("target", "foil")}) == 64
    assert len({s[k] for s in scenes for k in ("story_a", "story_b", "aside", "refusal")}) == 128
    new = set(data["warmup"].values())
    endings = set()
    for scene in scenes:
        assert scene["focus"] in scene["target"] and scene["rival"] in scene["foil"]
        assert all(scene["shared"] in scene[k] for k in ("target", "foil"))
        new.update(scene[k] for k in ("focus", "rival", "target", "foil"))
        rows = suite.cases(scene, data)
        assert Counter((r.family, bool(r.expected)) for r in rows) == {
            (family, positive): n for family, n in {"speech": 6, "time": 6, "ordinary": 2, "authored": 2}.items()
            for positive in (True, False)}
        assert sum(len(r.history) for r in rows) == 45
        index = {r.name: r for r in rows}
        assert set(scorer.CONTROLS) == {r.name for r in rows if r.family == "time"}
        assert index["reported"].question == index["cancelled"].question == index["too_far"].question
        assert index["reported"].history[0] == index["cancelled"].history[0]
        base = index["reinforced"]
        for k, offset in (("interrupt", 4), ("omit_first", 0), ("omit_second", 3)):
            assert base.question == index[k].question
            assert [i for i, (a, b) in enumerate(zip(base.history, index[k].history, strict=True))
                    if a != b] == [offset]
        assert index["reverse"].question == base.question
        assert len(index["reverse"].history) == len(base.history) + 1
        for p in rows:
            endings.add(p.question)
            new.update(p.history)
    assert len(endings) == 800
    new.update(endings)
    older = [(previous.load(), previous.cases), (earlier.load(), earlier.probes),
             (earlier.load(transfer=True), earlier.probes)]
    if context:
        older.append((suite.load(), suite.cases))
        assert not any("?" in s[k] or "？" in s[k] for s in scenes for k in ("target", "foil"))
    for old, expand in older:
        assert new.isdisjoint(old["detours"] if expand == earlier.probes else old["warmup"].values())
        for s in old["scenes"]:
            assert new.isdisjoint({s[k] for k in ("target", "foil", "focus", "rival")})
            for q in expand(s, old):
                assert q.question not in new and new.isdisjoint(q.history)


def test_setup_varies_only_source_order_and_cannot_accept_a_broken_harness():
    scene = dict(id="en48", target="one", foil="two", expected="not-for-the-controller")
    inputs = []

    def deposit(arm, s, single, detours, *, native):
        inputs.append(s)
        roles = ("target", "foil")
        return None, dict.fromkeys(roles if int(s["id"][2:]) % 2 else roles[::-1]), 0

    study = SimpleNamespace(setup=deposit)
    for order in suite.ORDERS:
        engine.setup_order(study, order)("intent", scene, False, [], native=True)
    assert inputs == [dict(id="zz1", target="one", foil="two"), dict(id="zz2", target="one", foil="two")]
    study.setup = lambda *a, **k: (None, dict(target=1, foil=2), 0)
    with pytest.raises(RuntimeError, match="counterbalance"):
        engine.setup_order(study, "foil_first")("intent", scene, False, [], native=True)


def simulated(data):
    for s in data["scenes"]:
        for p in suite.cases(s, data):
            fields = scorer.label(s, p)
            yield dict(fields, first=turn(fields["expected"]), repeat=turn(), history=[turn() for _ in p.history])


def test_an_error_in_either_order_counts_once_and_repeat_is_separate():
    data = suite.load()
    data["scenes"] = data["scenes"][:1]
    a = list(simulated(data))
    b = copy.deepcopy(a)
    good = scorer.paired(a, b)
    b = copy.deepcopy(b)
    cases = {r["probe"]: r for r in b}
    cases["nested_keep"]["first"] = turn()
    cases["nested_drop"]["first"] = turn(["target"])
    cases["adjacent"]["repeat"] = turn(["target"])
    changed = scorer.paired(a, b)
    result = scorer.grade(changed)
    assert result["robust"] == dict(decisions=32, wanted=16, unwanted=16, exact=30, hits=15,
                                     omitted=1, wrong_source=0, false_activation=1,
                                     order_disagreement=2, clean=29)
    assert result["all_timing"] == 0 and result["paired_speech"]["both_correct"] == 2
    assert scorer.compare(good, changed)["lost"] == scorer.compare(changed, good)["improved"] == 2
    assert scorer.robust(scorer.paired(b, b))["false_activation"] == 1
    with pytest.raises(ValueError):
        scorer.paired(a, b[::-1])


def test_failure_cannot_be_hidden_by_a_shorter_ledger(monkeypatch):
    data = suite.load()
    data["scenes"] = data["scenes"][:1]
    monkeypatch.setitem(scorer.FINGERPRINTS, "baseline", scorer.digest({}))
    sid = data["scenes"][0]["id"]
    record = dict(runtime={}, fixture=suite.SHA256, hash_seed="0", blocked_requests=0,
                  complete=True, orders={k: dict(rows=list(simulated(data)), warmup={sid: 0}, failures=[])
                                         for k in suite.ORDERS})
    scorer.verify(record, "baseline", "0", data)
    with pytest.raises(ValueError, match="Mixed"):
        scorer.verify(record, "baseline", "0", data, common_deposits=True)
    with pytest.raises(ValueError, match="Mixed"):
        scorer.verify(record | {"deposits": "common"}, "baseline", "0", data)
    with pytest.raises(ValueError, match="Unpaired"):
        monkeypatch.setitem(scorer.CONTEXT_ARMS, "baseline", scorer.digest({}))
        scorer.verify(record, "baseline", "0", data, context=True)
    with pytest.raises(ValueError, match="native"):
        scorer.score(None, None, context=True, common_deposits=True)
    block = record["orders"]["foil_first"]
    block["rows"].pop()
    with pytest.raises(ValueError):
        scorer.verify(record, "baseline", "0", data)
    block.update(rows=[], warmup={}, failures=[[sid, "deposit", "unavailable"]])
    with pytest.raises(ValueError, match="completion"):
        scorer.verify(record, "baseline", "0", data)
    record["complete"] = False
    scorer.verify(record, "baseline", "0", data)
