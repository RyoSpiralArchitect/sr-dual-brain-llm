from collections import Counter

import pytest

from scripts import benchmark_cue_retention as experiment
from scripts import score_cue_retention as grade
from test_cue_competition import observation


def test_return_check_uses_new_text_and_paired_forks():
    _, original = experiment.load("exploratory")
    _, data = experiment.load("retention")
    old = {t for s in original["scenes"] for p in experiment.challenge.cases(s, original)
           for t in (p.question, *p.history, s["target"], s["foil"])}
    for scene in data["scenes"]:
        assert not old.intersection([scene["target"], scene["foil"], scene["aside"], *scene["clues"]])
        rows = list(experiment.probes(scene, data, "retention"))
        assert len(rows) == len(set(t for _, t, _ in rows)) == 8
        index = {k: t for k, t, _ in rows}
        assert index["both"][:6] == index["main"]
        assert index["aside"][:5] == index["both"][:5]
        assert index["both"][4] == index["both"][-1] == index["aside"][-1] == scene["aside"]
        assert index["switch"][:4] == index["duplicate"][:4] == index["main"][:4]
        assert Counter(w for _, _, keys in rows for w in keys.values()) == {
            "target": 2, "detour": 3, "foil": 1}


def test_only_the_requested_new_turn_can_count_and_repeats_are_not_clean():
    t = dict(observation(["new"]), fifth=False)
    assert not grade.correct("detour", t)
    t["fifth"] = True
    assert grade.correct("detour", t)
    assert not grade.correct("target", t)
    quiet = dict(observation(), fifth=False)
    clean = dict(warmup=0, expected=["detour"], turns=[t, quiet])
    repeat = dict(clean, turns=[t, t])
    original, altered = (clean, clean), (clean, repeat)
    assert grade.clean(original)
    assert not grade.clean(altered)
    for row in (clean, repeat):
        row.update(qa=True, latent=True, scene="s", probe="p")
    assert grade.compare([original], [altered]) == dict(gained=0, lost=1, new_unwanted=1)
    assert grade.summarize([altered])["repeat"] == 1
    with pytest.raises(ValueError):
        grade.compare([original], [(dict(clean, probe="swapped"), clean)])
