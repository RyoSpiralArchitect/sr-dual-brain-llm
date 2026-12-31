"""Identify the possessor of a question without elevating the person who reads it."""
import pytest

from core.intent_echo import parse_intent
from test_intent_echo import observe, sources
from test_question_ownership import A, X, J, Z, REPORT, JA


@pytest.mark.parametrize("line", [
    "Do they ask for a pass for this ticket?",
    "The mayor asks the police to visit the district.",
    "She asks the baker for tea every day.",
    "Who asks them to deliver the milk?",
    "Do they have a question?",
    "彼は毎朝職員に道を聞いている。",
    "同僚の質問は長かった。",
    "友人の疑問を図にした。",
])
def test_an_event_about_asking_is_not_a_prospective_handoff(line):
    parsed = parse_intent(line)
    assert parsed.next_question is None
    assert parsed.disposition == "neutral"


@pytest.mark.parametrize("lead,expected", [
    ("もう少し私の疑問に付き合ってください。", True),
    ("もう少し彼の疑問に付き合ってください。", False),
    ("もう少し私の仲間の疑問に付き合ってください。", False),
    ("少し私たちの問いに耳を傾けてください。", True),
    ("少し僕の同僚の問いに耳を傾けてください。", False),
    ("僕の質問にお答えいただけますか？", True),
    ("僕の部長の質問にお答えいただけますか？", False),
    ("Here is a question of my own.", True),
    ("Here is a question of his own.", False),
    ("Please consider my own question.", True),
    ("Please consider my partner’s question.", False),
    ("One question of ours remains.", True),
    ("One question of theirs remains.", False),
    ("I was wondering.", True),
    ("A visitor was wondering.", False),
])
def test_last_possessor_wins_in_a_bounded_attention_request(lead, expected):
    japanese = "。" in lead or "？" in lead
    a, q, report, continuation = ((J, Z, JA, "その質問です。") if japanese else (A, X, REPORT, "Here it is: "))
    field, (trace,) = sources(a)
    for turns in ((report + " " + lead + " " + q,), (lead, q), (lead, continuation + q)):
        copy = field.fork()
        for step in turns[:-1]:
            assert not observe(copy, step).emergent_ideas
        result = observe(copy, turns[-1])
        assert [x.seed_id for x in result.emergent_ideas] == ([trace.seed_id] if expected else [])
        assert not observe(copy, turns[-1]).emergent_ideas


@pytest.mark.parametrize("lead", [
    "She told me to consider my question.", "My colleague wrote down my question.",
    "Please translate my question.", "I am not asking my own question.",
    "私の質問を代読したそうです。", "彼が私の質問を紹介した。", "私の疑問を翻訳してください。",
    "私の疑問についてはまだ迷っています。", "私の質問を取り下げます。", "One thing of mine.",
])
def test_possessive_without_consent_does_not_authorize_a_dependent_question(lead):
    f, _ = sources(A, J)
    assert not observe(f, lead).emergent_ideas
    assert not observe(f, "Here it is: " + X if lead.isascii() else "その質問です。" + Z).emergent_ideas


def test_a_factual_question_exception_must_still_respect_the_speaker():
    train = "Can the train stop?"
    f, (t,) = sources(train)
    assert not observe(f, "One question from her.").emergent_ideas
    for _ in range(2):
        assert not observe(f, train).emergent_ideas
    assert not observe(f, "Let's change the subject.").emergent_ideas
    assert [i.seed_id for i in observe(f, train).emergent_ideas] == [t.seed_id]


@pytest.mark.parametrize("lead", [
    "I have a question from my mother.", "My grandmother wonders.",
    "I'm reading my friend's question.", "My friend's question for you.",
    "She asked me to read this out.", "Let me ask on his behalf.",
    "彼の質問を預かっています。", "同僚が質問したいそうです。", "友人からの伝言です。",
    "先輩に代わって質問します。", "私の同僚から質問を預かりました。",
])
def test_forwarding_a_question_does_not_make_it_mine(lead):
    a, q, mine = (A, X, "One question from me.") if lead.isascii() else (J, Z, "私から一つ。")
    f, (t,) = sources(a)
    for step in (mine, lead, q, q):
        assert not observe(f, step).emergent_ideas
    assert [i.seed_id for i in observe(f, mine + " " + q).emergent_ideas] == [t.seed_id]


@pytest.mark.parametrize("lead", [
    "I have a question about my mother.", "She asked me to read a book.",
    "She asks me to pay the bill.", "彼は毎朝駅で道を聞いています。", "友人は質問を無視した。",
])
def test_a_person_mentioned_in_an_event_does_not_own_the_next_turn(lead):
    assert parse_intent(lead).next_question is None
