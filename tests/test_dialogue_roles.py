"""Cross speaker and direction without changing the words or answering twice."""
from collections import Counter

import pytest

from scripts import benchmark_role_workers as study


@pytest.mark.parametrize("panel", study.DIALOGUE)
def test_complete_crossed_dialogues(panel):
    cases = list(study.schedules(panel))
    assert len(cases) == len({(sid, probe) for sid, probe, *_ in cases}) == 128
    assert sum(len(gold) for *_, gold in cases) == 88
    assert sum(not gold for *_, gold in cases) == 56
    assert {lang: len({s for s, *_ in cases if s.startswith(lang)}) for lang in ("en", "ja")} == {"en": 4, "ja": 4}
    for sid in {s for s, *_ in cases}:
        group = {probe: (a, b, qs, gold) for s, probe, a, b, _, qs, gold in cases if s == sid}
        for prefix in ("plain", "first_report", "last_report"):
            a, b, (x,), g = group[prefix + "_a"]
            c, d, (y,), h = group[prefix + "_b"]
            assert (a, b) == (c, d) and a != b and x != y and Counter(x) == Counter(y)
            assert g == {1: "target"} and h == {1: "foil"}
        assert group["absent_a"][0] != a and group["absent_a"][1] == b
        assert group["absent_b"][1] != b and group["absent_b"][0] == a
        for _, _, qs, gold in group.values():
            assert not study.gold_steps(qs, gold)[-1]
