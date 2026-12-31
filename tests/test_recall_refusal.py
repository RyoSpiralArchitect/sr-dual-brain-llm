"""Indirect disposition is an action on a local subject, not a bag of negative words."""
import pytest

from core.intent_echo import parse_intent
from core.shared_memory import SharedMemory
from test_intent_echo import observe, process, sources


@pytest.mark.parametrize("text", [
    "I have no further interest in the velvet seal.",
    "I'd prefer to put the velvet seal on hold.",
    "Let's save the velvet seal for some other time.",
    "Leave “the velvet seal” for another time.",
    "I'd rather set the velvet seal aside.",
    "I'll leave the velvet seal until next week.",
    "I've had enough of the velvet seal.",
    "We're finished with the velvet seal for now.",
    "We would rather not discuss the velvet seal.",
    "い草の敷物の相談はそろそろ切り上げましょう。",
    "い草の敷物の検討はまた今度でいい。",
    "い草の敷物は今日の議題から外して。",
    "い草の敷物についてはこれ以上話さずにおこう。",
    "い草の敷物を今は取り上げなくていいです。",
    "い草の敷物については後日に回そう。",
    "「い草の敷物」は今回は候補から外してください。",
])
def test_implicit_stop_has_an_object_and_does_not_consume_evidence(text):
    intent = parse_intent(text)
    assert intent.disposition == "withdraw"
    assert intent.excluded == (("い草の敷物",) if "敷物" in text else ("the velvet seal",))
    field, _ = sources("The velvet seal holds a stamp.", "い草の敷物は畳の隣にある。")
    assert not observe(field, text).emergent_ideas
    assert len(field._seed_cache) == 2


@pytest.mark.parametrize("text", [
    "The manager said they were done with the velvet seal.",
    "He says I'm done with the velvet seal.",
    "She wrote that I would prefer to set the velvet seal aside.",
    "They said to leave the velvet seal for another day.",
    "The manager asked us to put the velvet seal on hold.",
    "They've had enough of the velvet seal.",
    "He says he's done with the velvet seal.",
    "She said she has no interest in the velvet seal.",
    "彼女の希望ではい草の敷物は次回に回そう。",
    "The manager wrote “We are finished with the velvet seal.”",
    "『い草の敷物はまた今度』と手紙にあった。",
    "先輩はい草の敷物を今は取り上げなくていいと言っていた。",
])
def test_speech_alone_does_not_retract_and_the_person_can_override(text):
    result = parse_intent(text)
    assert result.reported_only and result.blocked
    assert parse_intent(text + " Resume the velvet seal.").content == "the velvet seal"


@pytest.mark.parametrize("text", [
    "We have enough ink for the velvet seal.",
    "Leave the velvet seal on the bookshelf.",
    "Set the velvet seal beside the door.",
    "I have an interest in the velvet seal.",
    "We will save the velvet seal from water damage.",
    "I'm not done with the velvet seal.",
    "Do not leave the velvet seal for another day.",
    "い草の敷物は今日の話から外さないで。",
    "い草の敷物を取り上げていいよ。", "作業を切り上げた理由は何ですか。",
    "い草の敷物は次回の展示に向けて梱包する。",
])
def test_similar_description_or_opposite_polarity_cannot_cancel(text):
    assert parse_intent(text).disposition != "withdraw"


def test_competing_decision_and_identical_subject_are_distinguished():
    f, rows = sources("The velvet seal holds a stamp.", "The porcelain key fits in the box.")
    for q in ["Keep the porcelain key but I'm done with the velvet seal.",
              "We've had enough of the velvet seal. Pick up the porcelain key."]:
        assert [x.seed_id for x in observe(f.fork(), q).emergent_ideas] == [rows[1].seed_id]
    assert parse_intent("Keep the velvet seal but I'm done with the velvet seal.").blocked
    assert parse_intent("い草の敷物を続けよう。い草の敷物はまた今度。").blocked


@pytest.mark.asyncio
async def test_failure_after_an_indirect_stop_does_not_restore_the_cue():
    f, (record,) = sources("The velvet seal holds a stamp.")
    memory = SharedMemory()
    memory.store(record)
    observe(f, "How is velvet dyed?")
    assert f.cue_activity()["level"] == 4

    def fail():
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        await process(f, memory, "I am done with the velvet seal.", change=fail)
    assert f.cue_activity()["level"] == 0
    assert not (await process(f, memory, "Any seal?"))[-1].get("memory_evidence")
    assert (await process(f, memory, "Resume the velvet seal."))[-1]["memory_evidence"]
