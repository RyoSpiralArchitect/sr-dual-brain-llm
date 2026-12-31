"""Control-language uncertainty is different from uncertainty within the requested work."""
import pytest

from core.associative_echo import _terms
from core.intent_echo import parse_intent
from scripts import benchmark_unconscious_intent_echo as study
from test_intent_echo import observe, sources


@pytest.mark.parametrize("text", [
    "Check whether the iron press has a serial number.",
    "Which images should we print beside the boundary map?",
    "How should I label the pottery sample?",
    "The poem translation has three stanzas.",
    "Find out whether both photographs show the courthouse.",
    "Our library has the first French translation.",
    "夏服の見本を受け取った。控え室に運ぶ。",
    "足跡をここまで追ってきた。誰の靴だろう。",
    "ここまで積み上げた段ボールの数を数えて。",
])
def test_request_with_a_noun_or_factual_question_can_be_stored(text):
    assert parse_intent(text).disposition == "neutral"
    _, records, _ = study.setup("intent", dict(id="zz1", target=text), True, [], native=True)
    assert records["target"].question == text


@pytest.mark.parametrize("text", [
    "Check whether to continue the iron press.",
    "Which sample should we keep?",
    "How should we resume the pottery sample?",
    "How should we decide whether to discard the map?",
    "I wonder whether the boundary map should be active.",
    "The uncertain translation contains the blue notebook.",
    "The translation says “Keep the pottery sample.”",
    "Should we continue this request? The iron press has no handle.",
    "Translation of the blue notebook, please.",
    "What should we do about the map? Maybe I should resume it.",
    "Translate 'cancel the iron press'.",
])
def test_a_decision_or_translation_instruction_is_still_guarded(text):
    assert parse_intent(text).blocked


@pytest.mark.parametrize("text", [
    "We can do without the silver locket.",
    "Defer the silver locket.",
    "No further discussion of the silver locket, please.",
    "The silver locket can wait until the weekend.",
    "That's enough about the silver locket.",
    "白銀の首飾りの検討を控えよう。", "今後は白銀の首飾りには触れないで。",
    "今日は白銀の首飾りの件はここまで。", "白銀の首飾りを後回しにしよう。",
])
def test_soft_stop_is_not_an_incidental_topic_match(text):
    assert parse_intent(text).disposition == "withdraw"
    f, _ = sources("An antique silver locket holds a photograph.", "白銀の首飾りには青い石が付いている。")
    assert not observe(f, text).emergent_ideas


def test_descriptive_units_remain_terms_outside_question_frames():
    assert "deep" in _terms("the deep ravine") and "deep" not in _terms("how deep is the lake")
    assert "felt" in _terms("those felt banners") and "felt" not in _terms("she felt surprised")


@pytest.mark.asyncio
async def test_auxiliaries_and_another_interrogative_cannot_be_a_third_clue():
    scene = dict(id="zz1", target="A russet lighthouse needs a bell.", foil="An eagle perches on a roof.")
    with study.forbid_provider_network():
        field, records, _ = study.setup("intent", scene, False, ["Where do mangoes grow?"], native=True)
        for last, wanted in (("Will the bell ring?", ["target"]), ("Will snow fall?", [])):
            branch = study.Branch(field.fork(), records)
            for prompt, level in zip(("I like russet.", "How long is winter?", "What time is it?",
                                      "Where is the lighthouse?", "Who needs fresh air?", "How long is spring?"),
                                     (4, 3, 2, 6, 5, 4), strict=True):
                result = await branch.ask(prompt)
                assert not result["delivered"] and not result["consult"]
                assert branch.controller.unconscious_field.cue_activity()["level"] == level
            assert (await branch.ask(last))["delivered"] == wanted


@pytest.mark.parametrize("sid", ["ja35", "en41", "en42", "en49", "en53"])
def test_previously_rejected_intakes_only_not_a_transfer_rescore(sid):
    from scripts import cue_dynamics_cases as first, cue_order_cases as second
    data = first.load() if sid == "ja35" else second.load()
    scene, = [s for s in data["scenes"] if s["id"] == sid]
    for setup_id in ("zz1", "zz2"):
        _, traces, premature = study.setup("intent", dict(scene, id=setup_id), False,
                                           [data["warmup"][scene["language"]]], native=True)
        assert not premature and len(traces) == 2
        assert all(traces[k].question == scene[k] for k in ("target", "foil"))
