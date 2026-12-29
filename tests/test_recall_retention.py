"""Incidental overlap restricts retrieval but need not prevent incubation."""
import pytest

from scripts import benchmark_unconscious_intent_echo as study
from test_cue_dynamics import ask
from test_intent_echo import sources


TARGET = "A marble statue holds a goblet in the cloister."
OTHER = "A bronze plaque is mounted in the cloister."
PREFIX = ("Is marble heavy?", "Who invented ping pong?", "Is rhubarb edible?", "Who carved the statue?")
ASIDE = "Is the cloister open for weddings?"


def test_binding_and_deposit_are_independent_only_for_incidental_material():
    field, _ = sources(TARGET, OTHER)
    for question in PREFIX:
        assert not ask(field, question)[0]
    state = field.memory_state()
    plan = field.plan_intent(ASIDE)
    assert plan.related and plan.incidental_overlap and not plan.selected
    assert plan.pending and plan.pending.strength == 5
    for q in ["Cloister?", "A bronze?", "Statue?", "Statue or bronze?", "Stop the marble statue.",
              "Resume the marble statue.", "Another sunny day?"]:
        assert not field.plan_intent(q).incidental_overlap
    assert field.memory_state() == state


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_exact_detour_can_return_after_the_original_was_used_once(reverse):
    scene = dict(id="zz2" if reverse else "zz1", target=TARGET, foil=OTHER)
    with study.forbid_provider_network():
        field, records, _ = study.setup("intent", scene, False, ["What do bees eat?"], native=True)
        branch = study.Branch(field.fork(), records)
        for q in (*PREFIX, ASIDE):
            result = await branch.ask(q)
            assert not result["delivered"] and not result["left"] and not result["consult"]
        active = branch.controller.unconscious_field
        stored = {s.source_qid for s in active._seed_cache}
        assert "turn-5" in stored and not stored.intersection({"turn-1", "turn-4"})
        assert active.cue_activity()["level"] == 5
        assert (await branch.ask("Is the goblet fragile?"))["delivered"] == ["target"]
        assert not (await branch.ask("Why do oceans have tides?"))["delivered"]
        assert (await branch.ask(ASIDE))["delivered"] == ["new"]
        assert [x["source_qid"] for x in branch.consult.payloads[0]["memory_evidence"]] == ["turn-5"]
        assert not (await branch.ask(ASIDE))["delivered"]


@pytest.mark.asyncio
async def test_duplicate_and_switch_are_not_deposited_as_new_independent_evidence():
    scene = dict(id="zz1", target=TARGET, foil=OTHER)
    with study.forbid_provider_network():
        field, records, _ = study.setup("intent", scene, False, ["How fast is lightning?"], native=True)
        for last in ("Any more statue news?", "Can bronze bend?", "Cancel the marble statue."):
            branch = study.Branch(field.fork(), records)
            for q in (*PREFIX, last):
                assert not (await branch.ask(q))["delivered"]
            assert all(s.source_qid != "turn-5" for s in branch.controller.unconscious_field._seed_cache)
