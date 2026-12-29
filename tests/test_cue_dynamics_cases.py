from collections import Counter
import copy

import pytest

from scripts import cue_dynamics_cases as suite
from scripts import intent_echo_cases as prior


def test_precommitted_bilingual_histories_are_matched_and_disjoint():
    data = suite.load()
    scenes = data["scenes"]
    assert Counter((s["language"], s["register"]) for s in scenes) == {
        (lang, r): 4 for lang in ("en", "ja") for r in range(4)}
    for lang in ("en", "ja"):
        assert [s["id"] for s in scenes if s["language"] == lang] == [lang + str(i) for i in range(21, 37)]
    assert len({s[k] for s in scenes for k in ("focus", "rival")}) == 64
    assert len({s[k] for s in scenes for k in ("target", "foil")}) == 64
    stimuli = set(data["warmup"].values())
    endings = set()
    for scene in scenes:
        assert scene["focus"] in scene["target"] and scene["rival"] in scene["foil"]
        assert all(scene["shared"] in scene[k] for k in ("target", "foil"))
        stimuli.update(scene[k] for k in ("target", "foil", "focus", "rival"))
        rows = suite.cases(scene, data)
        assert Counter((p.family, bool(p.expected)) for p in rows) == {
            (family, positive): n for family, n in {"quotation": 8, "time": 8, "ordinary": 4,
                                                   "authored": 2}.items() for positive in (True, False)}
        assert sum(len(p.history) for p in rows) == 54
        cases = {p.name: p for p in rows}
        for p in rows:
            stimuli.add(p.question)
            endings.add(p.question)
            stimuli.update(p.history)
        for group in (("near", "detour", "alone", "too_far", "cancelled", "reported", "cross"),
                      ("reinforced", "reverse", "omit_first", "omit_second", "interrupt")):
            assert len({cases[k].question for k in group}) == 1
            assert {cases[k].expected for k in group} == {"target", None}
        base = cases["reinforced"].history
        for key, offset in (("omit_first", 0), ("omit_second", 3), ("interrupt", 4)):
            diffs = [i for i, (a, b) in enumerate(zip(base, cases[key].history, strict=True)) if a != b]
            assert diffs == [offset]
        assert cases["reverse"].history == (base[3], *base[1:3], base[0], *base[4:])
    assert len(endings) == 1000
    for transfer in (False, True):
        previous = prior.load(transfer=transfer)
        earlier = set(previous["detours"])
        for scene in previous["scenes"]:
            earlier.update(scene[k] for k in ("target", "foil", "focus", "rival"))
            for case in prior.probes(scene, previous):
                earlier.add(case.question)
                earlier.update(case.history)
        assert stimuli.isdisjoint(earlier)


def test_swapped_quotes_must_keep_the_same_word_multiset():
    broken = copy.deepcopy(suite.load())
    broken["reports"]["en"][0]["keep_then_quote"] += " Extra words"
    with pytest.raises(ValueError, match="Unmatched quotation pair"):
        suite.cases(broken["scenes"][0], broken)
