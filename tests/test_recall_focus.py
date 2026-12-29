"""Speaker focus operates on an explicit object before source competition."""
import pytest

from core.intent_echo import parse_intent
from core.prefrontal_cortex import PrefrontalCortex
from test_intent_echo import observe, sources


@pytest.mark.parametrize("query,subject", [
    ("Carry on with the umber parasol after all.", "the umber parasol"),
    ("Please pick up those umber parasols for a moment, please.", "those umber parasols"),
    ("Revisit the copper dial from last night.", "the copper dial"),
    ("Keep the copper dial in the running despite that earlier “drop” note.", "the copper dial"),
    ("それでも、私としては砂浜の階段を続けたい。", "砂浜の階段"),
    ("前の『不採用』とは別に、こちらは砂浜の階段を進めよう。", "砂浜の階段"),
    ("今夜も砂浜の階段は引き続きお願い。", "砂浜の階段"),
    ("砂浜の階段の話を引き続き聞きたい。", "砂浜の階段"),
    ("砂浜の階段については僕の意向で再開しよう。", "砂浜の階段"),
    ("本日は僕としては砂浜の階段を維持したい。", "砂浜の階段"),
    ("引き続き風車の塗装を続けよう。", "風車の塗装"),
    ("本日は『風車の塗装』を引き続きお願い。", "風車の塗装"),
    ("本日は『今日も雨』については私の判断で採用しよう。", "今日も雨"),
    ("「僕は小舟」を続けて。", "僕は小舟"),
])
def test_directive_frame_does_not_expand_a_name(query, subject):
    intent = parse_intent(query)
    assert intent.disposition == "continue" and intent.named and intent.content == subject
    assert subject not in str(intent.summary())


@pytest.mark.parametrize("text", [
    "a minute hand on a clock", "the parcel from egypt", "the exhibit before all visitors",
    "after all", "the report from last night and the cyan flag", "新年の判断で",
    "今日は", "今日も明日も", "本日の献立", "僕の古い鞄",
])
def test_lexical_content_and_coordinated_objects_are_not_filtered(text):
    assert PrefrontalCortex.focus_recall_object(text) == text


def test_literal_title_and_extra_subject_are_not_lost():
    assert parse_intent('Keep “The Portrait After All”.').content == "the portrait after all"
    assert parse_intent("「今日は夕方の鐘」を続けて。").content == "今日は夕方の鐘"
    assert parse_intent("The portrait after all.").content == "the portrait after all"
    f, _ = sources("The umber parasol needs silk.", "The umber parasol requires cotton.")
    assert not observe(f, "Resume the umber parasol for a minute.").emergent_ideas
    f, _ = sources("The umber parasol needs silk.", "The cherry wheel is in the yard.")
    assert not observe(f.fork(), "Resume the umber parasol and cherry wheel for today.").emergent_ideas
    assert not observe(f, "Keep the umber parasol after all. Withdraw the umber parasol.").emergent_ideas


def test_focus_cannot_fill_in_or_select_an_unmentioned_subject():
    assert parse_intent("引き続き、風車の塗装を見送ろう。").blocked
    assert parse_intent("Discard the other idea after all.").blocked
    f, rec = sources("An umber parasol for the exhibition.", "A cherry wheel for the exhibition.")

    def ask(query):
        return [v.seed_id for v in observe(f.fork(), query).emergent_ideas]
    assert ask("Drop the umber parasol for now but keep the cherry wheel for a second.") == [rec[1].seed_id]
    assert ask("Resume the exhibition for today.") == []
    assert ask("Resume the umber wheel after all.") == []
