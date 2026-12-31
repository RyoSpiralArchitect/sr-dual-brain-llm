"""Inventory and observation controls for true same-token collisions."""
from collections import Counter
import pytest

from core.associative_echo import _terms
from core.memory_scope import normalize_name
from scripts import benchmark_same_word as bench
from scripts import score_same_word as score
from test_cue_roles import sample


@pytest.mark.parametrize("panel", bench.INVENTORIES)
def test_all_declared_owners_really_do_share_exactly_one_word(panel):
    data = bench.load(panel)
    endings = set()
    for scene in data["scenes"]:
        keys = {k: _terms(normalize_name(scene[k])) for k in ("noun", "verb", "target", "action", "peer")}
        for source in ("target", "action", "peer"):
            for question in ("noun", "verb"):
                assert keys[source] & keys[question] == {scene["word"]}
        assert keys["target"] & keys["action"] == keys["target"] & keys["peer"] == {scene["word"]}
        rows = list(bench.probes(scene, data))
        assert len(rows) == len({(peer, qs) for _, peer, qs, _ in rows}) == 12
        assert sum(bool(g) for _, _, _, g in rows) == 6
        assert Counter(w for _, _, _, g in rows for w in g.values()) == {"target": 4, "foil": 1, "detour": 2}
        index = {k: (peer, qs) for k, peer, qs, _ in rows}
        assert index["arrives"][1] == index["both"][1][:6]
        assert index["resident"][1] == index["absent"][1] == index["noun_tie"][1]
        assert index["verb_resident"][1] == index["verb_absent"][1]
        assert index["arrives"][1][4] == index["resident"][0] == index["aside"][1][-1]
        endings.update((scene["noun"], scene["verb"]))
    assert len(endings) == len(data["scenes"]) * 2


def test_owner_observations_do_not_impute_a_missing_detour(monkeypatch):
    record, (_, seed, plan) = sample(monkeypatch)
    monkeypatch.setitem(score.PINS, "sample", bench.digest(record["runtime"]))
    record["fixture"] = bench.SHA256
    for rows in record["orders"].values():
        for row in rows:
            row["sixth"] = dict(ready=True, shared=1, owners=["fifth", "target"])
    assert score.summarize(score.validate(record, "sample", seed, plan))["two_clean"] == 20
    record["orders"]["target_first"][0].update(latent=False)
    with pytest.raises(ValueError):
        score.validate(record, "sample", seed, plan)
