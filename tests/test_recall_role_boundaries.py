"""Exercise contextual boundaries without naming any benchmark topic."""
import pytest

from core.associative_echo import _terms
from core.intent_echo import parse_intent
from test_cue_dynamics import ask
from test_intent_echo import sources


@pytest.mark.parametrize("line", [
    "Let's call it a day on the winter orchard.",
    "I wouldn't spend more time on the winter orchard.",
    "We will not spend any further time on the winter orchard.",
    "I think we can put the winter orchard to one side.",
    "果樹園の調査はまた次の機会に。",
    "果樹園の調査の話は当面はいいや。",
    "果樹園の調査はまた時間がある時にしましょう。",
])
def test_a_decline_clears_the_specific_subject(line):
    intent = parse_intent(line)
    assert intent.disposition == "withdraw"
    assert intent.excluded == (("果樹園の調査",) if "調査" in line else ("the winter orchard",))
    field, _ = sources("The winter orchard has a red gate.", "果樹園の調査は晩秋です。")
    assert ask(field, "Is winter cold?" if "調査" not in line else "果樹園は遠い？")[1]["level"] == 4
    results, state = ask(field, line)
    assert not results and state["level"] == 0


@pytest.mark.parametrize("line", [
    "The tailor said that we were through with the winter orchard.",
    "She wrote that I was all done with the winter orchard.",
    "彼の判断では果樹園の調査はもういいそうです。",
    "果樹園の調査はここらで結構だそうだ。",
])
def test_reported_perfective_does_not_consume_a_live_cue(line):
    assert parse_intent(line).reported_only
    assert parse_intent(line + " Continue the winter orchard.").content == "the winter orchard"
    assert parse_intent(line + " 果樹園の調査はもういいよ。").disposition == "withdraw"


@pytest.mark.parametrize("line", [
    "I was finished with the winter orchard.",
    "How much time will we spend on the winter orchard?",
    "Can a gardener put the winter orchard to one side of the house?",
    "果樹園の調査は他の地域でもできそうだ。",
    "果樹園の調査に時間がある時はいつ？",
])
def test_a_fact_or_open_question_is_not_a_verdict(line):
    assert parse_intent(line).disposition == "neutral"


@pytest.mark.parametrize("line,subject", [
    ("Resume the winter orchard from our last session.", "the winter orchard"),
    ("Keep “News From Our Last Chat”.", "news from our last chat"),
    ("次の年からは果樹園の調査を再開しよう。", "果樹園の調査"),
    ("「次の年からは果樹園」を再開しよう。", "次の年からは果樹園"),
])
def test_a_timing_frame_can_itself_be_a_literal_name(line, subject):
    assert parse_intent(line).content == subject


def test_a_bounded_reminder_and_a_direction_to_forget_are_different_acts():
    for line in ("果樹園の調査を忘れた。もう一度教えて。", "あの果樹園の調査を忘れました。もう一回教えてください。"):
        intent = parse_intent(line)
        assert intent.disposition == "neutral" and intent.content == "果樹園の調査"
        field, _ = sources("果樹園の調査は晩秋です。")
        assert ask(field, line)[0]
    for line in ("果樹園の調査を忘れて。もう一度教えて。", "果樹園の調査を忘れてください。",
                 "「果樹園の調査を忘れた。もう一度教えて。」", "果樹園の調査を忘れた。"):
        assert parse_intent(line).blocked


def test_temporal_adverbs_cannot_hide_a_second_owner():
    assert _terms("もう一度牛乳の値段") == {"牛乳", "値段"}
    assert "中央駅" in _terms("生徒は毎月中央駅からではなく毎週中央駅に集まる")
    assert "毎週末会議" in _terms("毎週末会議には出られない")
    assert "毎年恒例" in _terms("毎年恒例の行事です")
    assert "毎週会議" in _terms("毎週会議")
    field, _ = sources("果樹園の広場に噴水がある。", "子供は毎月果樹園の広場へ集まる。")
    assert not ask(field, "果樹園の広場には何がある？")[0]


def test_noun_and_verb_are_distinguished_before_accumulation():
    for q in ("a travel plan", "a new travel plan helps", "what is the travel plan", "do i need a plan"):
        assert "plan" in _terms(q)
    for q in ("plan a visit", "we plan visits", "can a robot plan", "does the robot plan",
              "the pilots plan flights", "does the clerk plan meals"):
        assert "plan" not in _terms(q)
    field, _ = sources("A revised travel plan includes a ferry.")
    assert not ask(field, "How expensive is travel?")[0]
    assert not ask(field.fork(), "Can the children plan a meal?")[0]
    assert ask(field, "What is a plan?")[0]
