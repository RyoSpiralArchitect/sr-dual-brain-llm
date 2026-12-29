"""Independent language controls for the order study. No evaluation scenes."""
import pytest

from core.associative_echo import _terms
from core.intent_echo import parse_intent
from test_intent_echo import observe, sources


@pytest.mark.parametrize("record,decision,subject", [
    ("Our mustard gondola floats above the fjord.",
     "My own decision is to keep the mustard gondola.", "the mustard gondola"),
    ("Our mustard gondola floats above the fjord.",
     "I've decided to continue the mustard gondola.", "the mustard gondola"),
    ("青銅の風鈴を飾りたい。", "今の私の意向は、青銅の風鈴を再開。", "青銅の風鈴"),
    ("青銅の風鈴を飾りたい。", "次は、『青銅の風鈴』に戻ろう。", "青銅の風鈴"),
    ("青銅の風鈴を飾りたい。", "私は'青銅の風鈴'の件を進めたい。", "青銅の風鈴"),
    ("青銅の風鈴を飾りたい。", "僕としては、青銅の風鈴の話を続けよう。", "青銅の風鈴"),
])
def test_speaker_and_quoted_speaker_are_distinct(record, decision, subject):
    report = ("She wrote “he said ‘retire the gondola.’”" if subject.isascii()
              else "記録に『係員が「その案は中止」と言った』とある。")
    f, rows = sources(record)
    for query in (report + " " + decision, decision + " " + report):
        intent = parse_intent(query)
        assert intent.disposition == "continue" and intent.named and intent.content == subject
        assert [x.seed_id for x in observe(f.fork(), query).emergent_ideas] == [rows[0].seed_id]
    assert parse_intent(report).reported_only and not observe(f, report).emergent_ideas


@pytest.mark.parametrize("text", [
    "The host wants us to continue the mango sculpture.",
    "They told me to resume the mango sculpture.",
    "She asked me to keep the mango sculpture.",
    "The instruction was “she said ‘bring it back.’”",
    "母が山桜の手紙を続けたいと言っていた。",
    "弟に山桜の手紙を再開してと頼まれた。",
])
def test_report_cannot_vote_or_cancel_an_unscoped_cue(text):
    intent = parse_intent(text)
    assert intent.blocked and intent.reported_only
    assert parse_intent(text + " I have decided to keep the mango sculpture.").content == "the mango sculpture"
    assert parse_intent(text + " I have decided to drop the mango sculpture.").disposition == "withdraw"


@pytest.mark.parametrize("text", [
    "Let's leave the amber monocle out of tomorrow's show.",
    "No more discussion of the amber monocle.",
    "Hold off on the amber monocle.",
    "Suspend the amber monocle for now.",
    "I no longer wish to resume the amber monocle.",
    "I don't want to keep the amber monocle.",
    "昔採用された役者の日記を忘れて。",
    "忘れられていた古い恋文は中止して。",
    "山桜の手紙に戻すのはなしで。",
    "山桜の手紙を続けるつもりはありません。",
    "山桜の手紙を再開する気はもうない。",
    "山桜の手紙を白紙に戻そう。",
    "山桜の手紙を今度は見合わせて。",
    "山桜の手紙を忘れてください。",
])
def test_real_withdrawal_has_precedence_over_a_report(text):
    outside = parse_intent("The page said “Continue.” " + text)
    assert outside.disposition == "withdraw" and not outside.reported_only


@pytest.mark.parametrize("text", [
    "We haven't decided. Keep the amber monocle.",
    "山桜の手紙を再開するかどうかは、判断がつかない。",
    "『採用』という話だったけど山桜の手紙はまだ決められない。",
    "『やめて』は撤回する。",
    "Please continue ‘drop the amber monocle’.",
])
def test_doubt_and_cancelling_a_quotation_without_fresh_direction_are_insufficient(text):
    assert parse_intent(text).blocked


def test_retracting_a_quoted_command_may_be_followed_by_a_new_direction():
    result = parse_intent("『香水をやめる』は取り消し。檸檬の香水を進めよう。")
    assert result.content == "檸檬の香水" and result.disposition == "continue"


@pytest.mark.parametrize("text", [
    "忘れられた青い切符がある。", "山小屋で忘れられていた赤い上着を描く。",
    "昔採用された役者の日記を探す。", "帰りに拾った忘れ物を調べる。"
])
def test_passive_past_description_survives_native_deposit(text):
    assert parse_intent(text).disposition == "neutral"
    from scripts import benchmark_unconscious_intent_echo as study
    _, rows, _ = study.setup("intent", dict(id="zz1", target=text), True, [], native=True)
    assert rows["target"].question == text


@pytest.mark.parametrize("word", ["felt", "saw", "notice", "look"])
def test_a_perception_word_needs_a_noun_context(word):
    assert word in _terms("the " + word + " under glass")
    assert word not in _terms("i " + word + " under glass")
    assert word not in _terms("i " + word + " the glass")


def test_a_function_word_or_unlinked_single_character_cannot_break_a_tie():
    f, _ = sources("Inside the yellow workshop, a jade sail.", "Outside the yellow workshop, a steel drum.")
    assert not observe(f, "Inside the yellow workshop?").emergent_ideas
    f, _ = sources("南側の屋台に木彫りの竜がいる。布を使おう。", "南側の屋台には真紅の凧がある。")
    assert not observe(f.fork(), "南側の屋台に布はある？").emergent_ideas
    assert observe(f, "南側の屋台に真紅の凧はある？").emergent_ideas
