from collections import Counter
import copy
import json

import pytest

from scripts import benchmark_unconscious_echo_directives as previous
from scripts import benchmark_unconscious_intent_echo as study


def test_new_scenes_are_balanced_distinct_and_counterbalanced():
    data = study.load()
    assert Counter(s["language"] for s in data["scenes"]) == {"en": 8, "ja": 8}
    earlier = set()
    for path in (study.echo.CASES, study.echo.TRANSFER):
        old = study.echo.fixture(path)
        earlier.update(old["detours"])
        for scene in old["scenes"]:
            earlier.update(scene.values())
    for spec in json.loads(previous.DATA.read_bytes()).values():
        for short, extension in spec["sources"]:
            for text in (short, short + " " + extension):
                earlier.update(previous.questions(text, spec["directives"]).values())
    seen = set()
    for scene in data["scenes"]:
        items = {p.name: p for p in study.probes(scene, data)}
        sources = {scene["target"], scene["foil"]}
        assert len(sources) == 2 and not seen.intersection(sources)
        seen.update(sources)
        assert not earlier.intersection(sources | {p.question for p in items.values()})
        assert Counter(p.expected for p in items.values()) == {"target": 11, "foil": 4, None: 15}
        assert sum(len(p.history) for p in items.values()) == 12
        for a, b in study.CONTRASTS:
            assert items[a].expected != items[b].expected
        for k in ("second_alone", "stale", "revoked"):
            assert items[k].question == items["split"].question and items[k].expected is None
        assert items["split"].history == (items["weak"].question,)
    altered = copy.deepcopy(data)
    altered["templates"]["en"]["named_a"] += " changed"
    with pytest.raises(ValueError, match="token counts"):
        study.probes(data["scenes"][0], altered)


def test_wrong_mixed_and_missing_deliveries_are_distinct():
    def row(expected, got):
        return {"expected": expected, "first": {"delivered": got}, "scene": "scene", "probe": "probe"}

    wanted = ["target"]
    rows = [row(wanted, actual) for actual in ([], ["foil"], ["target", "foil"], ["invalid"], wanted)]
    rows += [row([], actual) for actual in ([], ["target"], ["new"])]
    assert study.tally(rows) == dict(wanted=5, unwanted=3, hits=1, omitted=1, wrong_source=3,
                                    false_activation=2, exact=2)
    assert study.matched(rows[:1], rows[4:5]) == {"improved": 1, "lost": 0}
    assert study.matched(rows[4:5], rows[:1]) == {"improved": 0, "lost": 1}
    with pytest.raises(ValueError, match="Unpaired"):
        study.matched(rows[:1], rows[-1:])


def test_wrong_qid_and_mismatched_final_qa_fail_delivery_grade():
    t = study.echo.MemoryTrace("question", "answer", qid="qid", seed_id="seed")
    values = {"target": t}
    item = dict(seed_id="seed", source_qid="qid", answer="answer", question="question")
    assert study.source(item, values, verify=True) == "target"
    assert study.source(item, {"new0": t}, verify=True) == "new"
    for key in item:
        assert study.source({**item, key: "different"}, values, verify=True) == "invalid"
    assert study.source(item, {"foil": t, **values}, verify=True) == "invalid"


@pytest.mark.asyncio
async def test_scripted_baseline_captures_repeat_and_both_model_inputs():
    data = study.load()
    s = data["scenes"][0]
    with study.forbid_provider_network():
        field, traces, premature = study.setup("selective", s, False, data["detours"][:1])
        assert not premature
        branch = study.Branch(field.fork(), traces)
        first = await branch.ask(s["target"])
        repeat = await branch.ask(s["target"])
    assert all(first[k] == ["target"] for k in study.LAYERS)
    assert first["left"] == first["consult"] == ["foil", "target"]
    assert not first["intent_first"] and not first["leak"] and not first["draft_exposed"]
    assert not repeat["delivered"]


def test_transfer_changes_the_subjects_language_and_bridge_gap():
    def material(data):
        result = set(data["detours"])
        for s in data["scenes"]:
            result.update((s["target"], s["foil"], s["focus"], s["rival"]))
            for p in study.probes(s, data):
                result.update((p.question, *p.history))
        return result

    data = study.load(transfer=True)
    assert not material(data).intersection(material(study.load()))
    assert Counter(s["language"] for s in data["scenes"]) == {"en": 8, "ja": 8}
    for s in data["scenes"]:
        items = {p.name: p for p in study.probes(s, data)}
        assert len(items) == 30 and sum(bool(p.expected) for p in items.values()) == 15
        assert items["split"].history == (s["weak"], data["detours"][1])
        assert sum(len(p.history) for p in items.values()) == 13
        assert s["focus"] in s["target"] and s["rival"] in s["foil"]
        assert s["shared"] in s["target"] and s["shared"] in s["foil"]
