import json
import socket

import pytest

from scripts import benchmark_unconscious_selective_echo as bench


def test_duplicate_half_identity_and_extra_sources_are_not_one_hit():
    traces = {
        role: bench.MemoryTrace("query", "answer", qid=role, seed_id=f"seed-{role}")
        for role in ("target", "foil")
    }
    target = {"seed_id": "seed-target", "source_qid": "target"}
    assert bench.pairs([target], traces) == ["target"]
    assert bench.pairs([target, target], traces) == ["target", "target"]
    assert bench.pairs([dict(target, source_qid="foil")], traces) == ["unknown"]
    assert bench.pairs([dict(target, seed_id="seed-foil")], traces) == ["unknown"]
    for marker in ("[PSYCHOID SIGNIFIERS]", "seed-target", "foil", bench.QA, bench.DRAFT):
        assert bench.leaks(marker, traces)
    assert not bench.leaks("Public reply", traces)


def test_refuse_mutated_scene_even_if_label_is_unchanged(tmp_path, monkeypatch):
    path = tmp_path / "scenes.json"
    path.write_bytes(bench.CASES.read_bytes() + b"\n")
    monkeypatch.setitem(bench.FIXTURE_DIGESTS, path, bench.FIXTURE_DIGESTS[bench.CASES])
    with pytest.raises(ValueError, match="fixture changed"):
        bench.fixture(path)


@pytest.mark.asyncio
async def test_scripted_controller_positive_control_stays_local(monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("No network access permitted")

    monkeypatch.setattr(socket.socket, "connect", offline)
    field = bench.UnconsciousField(selective_echo=True, config=bench.PipelineConfig(seed=17))
    question = "Draw a purple sailboat for a science class."
    traces = {"target": bench.deposit(field, question, "target", bench.DRAFT)}
    assert not bench.release(field, "How are clouds formed?", traces)
    scores = await bench.controller_probe(field, "Revisit the purple sailboat.", traces, ["target"])
    assert scores["positive_emerged"] == scores["positive_attempted"] == scores["positive_delivered"] == 1
    assert scores["leaks"] == scores["unresolved_in_request"] == 0
    assert all(value not in json.dumps(scores) for value in (question, bench.DRAFT, bench.QA, traces["target"].seed_id))


def test_transfer_questions_sources_and_detours_are_disjoint():
    corpora = [bench.fixture(path) for path in (bench.CASES, bench.TRANSFER)]
    questions = []
    for corpus in corpora:
        assert len(corpus["detours"]) == 6
        assert len({scene["id"] for scene in corpus["scenes"]}) == 8
        assert sum(scene["language"] == "ja" for scene in corpus["scenes"]) == 4
        texts = set(corpus["detours"])
        for scene in corpus["scenes"]:
            assert set(scene) == (set(bench.PROBES) - {"exact"}) | {"id", "language", "target", "foil"}
            texts.update(text for key, text in scene.items() if key not in {"id", "language"})
        questions.append(texts)
    assert questions[0].isdisjoint(questions[1])
