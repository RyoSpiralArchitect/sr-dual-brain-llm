"""Check the word-matched split without invoking the controller."""
from collections import Counter
import re

import pytest

from core.associative_echo import _terms
from core.memory_scope import normalize_name
from scripts import benchmark_speech_roles as speech


def test_speaker_split_subjects_are_separate():
    def names(panel):
        return {s[k] for s in speech.load(panel)["scenes"] for k in ("x", "y")}
    assert not names("speech") & names("boundaries")


@pytest.mark.parametrize("panel", speech.INVENTORIES)
def test_speaker_role_pairs_change_only_the_source_of_the_decision(panel):
    data = speech.load(panel)
    for scene in data["scenes"]:
        cases = {p.name: p for p in speech.cases(scene, data)}
        assert len(cases) == len({(p.history, p.question) for p in cases.values()}) == 16
        assert sum(p.expected is None for p in cases.values()) == 8
        a, b = cases["speaker_keeps"], cases["speaker_defers"]
        assert Counter(re.findall(r"\w+", a.question.casefold())) == Counter(re.findall(r"\w+", b.question.casefold()))
        assert a.expected == "target" and b.expected is None
        a, b = cases["reported"], cases["withdrawn"]
        assert a.history[0] == b.history[0] and a.question == b.question
        assert a.expected == "target" and b.expected is None
        target, foil = (_terms(normalize_name(scene[k])) for k in ("target", "foil"))
        clues = [_terms(normalize_name(scene[k])) for k in ("first", "last")]
        assert all(len(q & target) == 1 and not (q & foil) for q in clues)
        assert not target & clues[0] & clues[1]
