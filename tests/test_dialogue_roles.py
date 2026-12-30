"""Cross speaker and direction without changing the words or answering twice."""
from collections import Counter
from copy import deepcopy

import pytest

from scripts import benchmark_role_workers as study
from scripts import score_dialogue_roles as score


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


def test_identical_questions_cannot_receive_conflicting_labels_after_correction():
    for panel in study.DIALOGUE:
        seen, duplicates = {}, []
        for sid, probe, a, b, warm, qs, gold in study.schedules(panel):
            key = a, b, warm, qs
            if key in seen:
                duplicates.append((sid, seen[key], probe))
            seen[key] = probe
        assert duplicates == ([("ja1201", "first_report_a", "broken")] if panel == "voices" else [])
    original, corrected = (list(study.schedules(k)) for k in ("voices", "corrected"))
    (before, after), = [(x, y) for x, y in zip(original, corrected, strict=True) if x != y]
    assert before[:2] == ("ja1201", "broken")
    assert (*before[:5], (before[5][0].replace("』", ""),), before[6]) == after
    assert len(before[5][0]) - len(after[5][0]) == 1


def test_assignment_pairs_require_both_questions_orders_and_repeats():
    yes = dict(delivered=["target"])
    quiet = dict(delivered=[])
    rows = [dict(scene="en0", probe=f"{order}_report_{suffix}", gold=[["target"], []],
                 orders=deepcopy([dict(refused=False, turns=[yes, quiet]), dict(refused=False, turns=[yes, quiet])]))
            for order in ("first", "last") for suffix in ("a", "b")]
    assert score.assignment_pairs(rows) == {"en": 2, "ja": 0}
    rows[0]["orders"][1]["turns"][1] = yes
    assert score.assignment_pairs(rows)["en"] == 1
    rows[-1]["orders"][0]["refused"] = True
    assert score.assignment_pairs(rows)["en"] == 0


def test_a_changed_control_elsewhere_invalidates_the_correction(monkeypatch, tmp_path):
    quiet = dict(delivered=[], emerged=[], markers=[])
    clean = dict(gold=[[]], orders=[dict(refused=False, turns=[quiet]), dict(refused=False, turns=[quiet])])
    monkeypatch.setattr(score, "panel_score", lambda *args: {"passed": True})

    def read(folder, panel, arm, seed):
        rows = [clean] * 128
        if (panel, arm, seed) == ("corrected", "repeat", "818"):
            rows[0] = dict(clean, unexpected="changed")
        return rows

    monkeypatch.setattr(score.workers, "read", read)
    result = score.correction(tmp_path)
    assert not result["correction_pass"]
    assert [k for k, v in result["unchanged_elsewhere"].items() if not v] == ["repeat_818"]
