from collections import Counter
from copy import deepcopy

import pytest

from scripts import benchmark_cue_competition as bench
from scripts import cue_competition_cases as fresh
from scripts import cue_dynamics_cases as older
from scripts import cue_order_cases as previous
from scripts import intent_echo_cases as original
from scripts import score_cue_competition as score
from test_score_cue_dynamics import turn


def test_new_topics_and_complete_utterances_have_no_literal_overlap():
    data = fresh.load()
    scenes = data["scenes"]
    assert Counter((s["language"], s["register"]) for s in scenes) == {
        (lang, r): 2 for lang in ("en", "ja") for r in range(8)}
    cases = [p for s in scenes for p in fresh.cases(s, data)]
    assert len({p.question for p in cases if p.family == "authored"}) == 128
    assert len({p.question for p in cases}) == 640
    queries = {q for p in cases for q in (*p.history, p.question)} | set(data["warmup"].values())
    topics = {s[k] for s in scenes for k in ("focus", "rival", "target", "foil")}
    for old, expand in ((previous.load(context=True), previous.cases), (previous.load(), previous.cases),
                        (older.load(), older.cases), (original.load(), original.probes),
                        (original.load(transfer=True), original.probes)):
        for s in old["scenes"]:
            assert not topics.intersection(v for v in s.values() if isinstance(v, str))
            assert not queries.intersection(t for c in expand(s, old) for t in (c.question, *c.history))


def test_histories_change_one_turn_and_hold_the_endpoint_fixed():
    data = fresh.load()
    for scene in data["scenes"]:
        index = {p.name: p for p in fresh.cases(scene, data)}
        base = index["setting"]
        for p, step in (("interrupt", 5), ("rival", 5), ("bare", 5), ("neutral", 5),
                        ("polysemy", 5), ("missing_a", 1), ("missing_b", 4)):
            case = index[p]
            assert case.question == base.question
            assert [i for i, t in enumerate(zip(base.history, case.history, strict=True), 1)
                    if t[0] != t[1]] == [step]
        assert index["switch"].history == index["rival"].history
        assert index["switch"].expected == "foil" and index["rival"].expected is None
        assert len(index["expired"].history) == 8
        assert sum(len(c.history) + 2 for c in index.values()) == 133


def test_pinned_crossed_design_has_all_one_component_edges():
    assert len(set(bench.ENGINES.values())) == 8
    for module, pairs in score.EDGES.items():
        assert Counter(k for pair in pairs for k in pair) == Counter(bench.ENGINES.keys())

        def features(arm):
            return {"context": set(), "combined": set(score.EDGES)}.get(arm, set(arm.split("_")))

        for off, on in pairs:
            assert module not in features(off)
            assert features(off) | {module} == features(on)


def observation(roles=()):
    return dict(turn(roles), disposition="neutral", cue=dict(event="idle", level=0, peak=0, threshold=7))


def sample(monkeypatch):
    fixture, plan = score.plan_for("fresh")
    plan = plan[:32]
    rows = [dict(fields, history=[observation() for _ in c.history], first=observation(fields["expected"]),
                 repeat=observation()) for fields, c in plan]
    block = dict(warmup={rows[0]["scene"]: 0}, failures=[], rows=rows)
    resident = [[[] for _ in range(len(c.history)+2)] for _, c in plan]
    files = {"core/fake": "observed"}
    monkeypatch.setitem(score.ENGINES, "sample", bench.digest(files))
    record = dict(runtime=files, complete=True, blocked_requests=0, hash_seed="0", fixture=fixture,
                  orders={k: deepcopy(block) for k in previous.ORDERS},
                  resident={k: deepcopy(resident) for k in previous.ORDERS})
    return record, ("sample", "0", fixture, plan)


def test_paired_metric_distinguishes_endpoint_errors_from_early_or_repeat_exposure(monkeypatch):
    record, args = sample(monkeypatch)
    score.validate(record, *args)
    old = score.aligned(record)
    assert score.histories_by_ending(args[-1], old)["all_clean"] == 2
    new = deepcopy(record)
    rows = {r["probe"]: r for r in new["orders"]["foil_first"]["rows"]}
    rows["near"]["history"][0] = observation(["target"])
    rows["plain_x"]["first"] = observation(["foil"])
    rows["close"]["first"] = observation(["target"])
    rows["reported"]["repeat"] = observation(["foil"])
    rows["switch"]["first"]["routed"] = []
    rows["transfer"]["first"]["left"] = ["target"]
    score.validate(new, *args)
    pairs = score.aligned(new)
    report = score.order.robust(pairs)
    assert (report["exact"], report["clean"], report["order_disagreement"]) == (30, 28, 2)
    assert report["false_activation"] == report["wrong_source"] == 1
    assert score.compare(old, pairs)["lost"] == 2 and score.compare(old, pairs)["clean_losses"] == 4
    audit = score.audit(new)
    assert audit["history"]["delivered"] == audit["repeat"]["delivered"] == 1
    assert audit["unexpected_left"] == audit["layer_disagreement"] == 1
    assert audit["unexpected_consult"] == 4
    assert score.histories_by_ending(args[-1], pairs)["all_clean"] == 1


@pytest.mark.parametrize("mutate", [
    lambda r: r["runtime"].clear(),
    lambda r: r.update(hash_seed="1"),
    lambda r: r.update(blocked_requests=1),
    lambda r: r.update(complete=False),
    lambda r: r["orders"].pop("target_first"),
    lambda r: r["orders"]["foil_first"]["rows"].reverse(),
    lambda r: r["orders"]["foil_first"]["rows"][0]["expected"].clear(),
    lambda r: r["orders"]["target_first"]["rows"][-1]["history"].pop(),
    lambda r: r["orders"]["target_first"]["rows"][0]["first"]["cue"].update(level=7),
    lambda r: r["resident"]["target_first"][1][0].append(2),
    lambda r: r["resident"]["target_first"][0].pop(),
])
def test_scores_refuse_unpaired_incomplete_or_impossible_captures(monkeypatch, mutate):
    record, args = sample(monkeypatch)
    mutate(record)
    with pytest.raises(ValueError):
        score.validate(record, *args)


def test_intervention_is_limited_to_one_requested_turn_on_a_fork():
    from types import SimpleNamespace
    from scripts.probe_cue_interference import intervene

    cache = [SimpleNamespace(source_qid=q) for q in ["origin", "turn-1", "turn-2", "turn-5"]]
    state = SimpleNamespace(_seed_cache=cache, pending="held")
    other = deepcopy(state)
    assert not intervene(other, None) and not intervene(other, 3)
    assert other == state
    assert intervene(other, 5)
    assert other._seed_cache == cache[:-1] and state._seed_cache == cache
    assert other.pending == state.pending
    other._seed_cache.append(other._seed_cache[-1])
    with pytest.raises(ValueError):
        intervene(other, 2)
