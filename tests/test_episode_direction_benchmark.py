"""Direct-episode controls must vary roles without changing the words."""
from collections import Counter

from core.associative_echo import _terms
from core.memory_scope import normalize_name
from scripts import benchmark_episode_direction as experiment


def terms(q):
    return _terms(normalize_name(q))


def test_opposite_episodes_share_words_and_switches_are_independent():
    data = experiment.load()
    for s in data["scenes"]:
        a, b = s["target"], s["foil"]
        shared = terms(a)
        assert len(shared) >= 2
        assert all(terms(s[k]) == shared for k in ("foil", "forward", "inverse"))
        assert all(len(terms(s[k]) & shared) >= 2 for k in ("variant", "flipped", "fragment"))
        lang = s["language"]
        for q in (data["neutral"][lang], data["warmup"][lang], *data["detours"][lang]):
            assert not shared & terms(q)
        probes = {name: (x, y, qs, gold) for name, x, y, qs, gold in experiment.schedules(s, data)}
        assert len(probes) == len({(x, y, qs) for x, y, qs, _ in probes.values()}) == 16
        assert Counter(w for *_, g in probes.values() for w in g.values()) == {"target": 7, "foil": 7}
        for source, missing, joint in (("only_a", "absent_a", "forward"), ("only_b", "absent_b", "inverse")):
            assert probes[source][2] == probes[missing][2] == probes[joint][2]
            assert probes[source][3] == probes[joint][3] and not probes[missing][3]
        assert probes["both_ab"][2][-2:] == probes["both_ba"][2][-2:][::-1]
        assert all((x, y) == (a, b) for name, (x, y, qs, _) in probes.items()
                   if not name.startswith(("absent_", "only_")))
