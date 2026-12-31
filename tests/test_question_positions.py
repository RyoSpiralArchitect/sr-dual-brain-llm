"""Matched position controls change only the prescribed part of the frozen history."""

from collections import Counter
import json

import pytest

from scripts import reproduce_question_positions as replay


def test_the_new_intervals_complete_the_grid_and_only_shorten_the_original_prefix():
    study = replay.study
    original = study.cases.scheduled("distance")
    extra, pin = study.inventory("interval")
    assert pin == study.EXTRA["interval"]
    assert not {r[2:6] for r in original}.intersection({r[2:6] for r in extra})
    index = {(s, p): (a, b, warm, qs, gold) for s, p, a, b, warm, qs, gold in original}
    steps = Counter()
    for scene, probe, a, b, warm, qs, gold in extra:
        n, suffix = probe.split("_", 1)
        previous = index[scene, "16_" + suffix]
        assert previous[:3] == (a, b, warm)
        assert qs == (*previous[3][: int(n) + 1], previous[3][-1])
        assert gold == ({int(n) + 2: previous[4][18]} if previous[4] else {})
        steps[scene[:2], int(n)] += 1
    assert steps == {(lang, n): 96 for lang in ("en", "ja") for n in (3, 5, 6, 7, 9, 10, 11, 13)}


def test_permutation_cannot_change_any_words_speakers_events_or_labels():
    inputs, _ = replay.study.inventory("returning")
    paired, _ = replay.study.inventory("permuted")
    earlier = [r for r in inputs if int(r[1].split("_")[0]) in (2, 4, 8, 12)]
    assert len(earlier) == len(paired) == 288
    for a, b in zip(earlier, paired, strict=True):
        assert a[:5] == b[:5] and a[6] == b[6]
        assert a[5][0] == b[5][0] and a[5][-1] == b[5][-1]
        assert a[5][1] == b[5][-2] and a[5][2:-1] == b[5][1:-2]
        assert a[5] != b[5] and Counter(a[5]) == Counter(b[5])


def test_a_mismatched_comparison_cannot_change_the_archive_or_partially_verify(tmp_path, monkeypatch):
    s = replay.study
    tasks = set(replay.work(False))
    full = set(replay.work(True))
    assert len(tasks) == 12 and len(full) == 68 and tasks < full
    assert {s.location(p, a) for p, a, n in tasks} == {"intervals", "order", "recovery"}
    assert {s.location(p, a) for p, a, n in full - tasks} == {"compatibility", "study"}
    with pytest.raises(ValueError):
        s.location("interval", "number")
    with pytest.raises(ValueError):
        s.location("permuted", "adjacent")
    mock = tmp_path / "receipt.json"
    frozen = dict(panels={name: {} for name in (*s.ORIGINAL, *s.HISTORY)}, chronology={})
    mock.write_text(json.dumps(frozen))
    monkeypatch.setattr(replay, "RECEIPT", mock)
    small = dict(panels={name: {} for name in s.ORIGINAL}, chronology={})
    replay.verify(small, False)
    with pytest.raises(ValueError):
        replay.verify(small, True)
    with pytest.raises(ValueError):
        replay.verify(dict(small, chronology={"dormant": {}}), False)
    replay.verify(frozen, True)
    assert json.loads(mock.read_bytes()) == frozen


def test_a_different_closing_question_does_not_count_as_an_order_contrast():
    first = {"scene": "en2301", "probe": "2_bare_self_a", "gold": [["target"]]}
    second = dict(first, probe="2_bare_other_a")
    with pytest.raises(ValueError, match="Unmatched order controls"):
        replay.chronology(([first], [first]), ([second], [first]))
