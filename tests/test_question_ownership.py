"""Directional questions can change speaker without modifying the quoted report."""
import pytest

from core.intent_echo import parse_intent
from core.question_ownership import question_frame
from test_intent_echo import observe, sources

A = "Can the groom lead the pony?"
B = "Can the pony lead the groom?"
X = "Could the groom lead the pony?"
Y = "Could the pony lead the groom?"
J = "記者が弁護士を取材する？"
K = "弁護士が記者を取材する？"
Z = "弁護士を記者が取材できますか？"
REPORT = f"The record states “{Y}”"
JA = "彼女が「記者を弁護士が取材できますか？」と質問した。"


@pytest.mark.parametrize("a,b,report,self_intro,other_intro,q", [
    (A, B, REPORT, "What I want to know is this.", "What they want to know is this.", X),
    (A, B, REPORT, "One last thing from us.", "One last thing from our editor.", X),
    (A, B, REPORT, "This leaves me with a question:", "This leaves the teacher with a question:", X),
    (A, B, REPORT, "Here is what we are wondering.", "Here is what you are wondering.", X),
    (J, K, JA, "私からも一点。", "彼からも一点。", Z),
    (J, K, JA, "では、こちらの方からもう一点。", "では、先方の方からもう一点。", Z),
    (J, K, JA, "私が気になっているのは次の点です。", "私の同僚が気になっているのは次の点です。", Z),
])
def test_owner_is_a_role_in_the_unquoted_clause(a, b, report, self_intro, other_intro, q):
    field, records = sources(b, a)
    for prefix, suffix in (("", ""), (report, ""), ("", report)):
        branch = field.fork()
        mine = " ".join((prefix, self_intro, q, suffix)).strip()
        theirs = " ".join((prefix, other_intro, q, suffix)).strip()
        assert parse_intent(mine).question_only
        assert parse_intent(theirs).blocked
        assert not observe(branch, theirs, mine).emergent_ideas
        assert [x.seed_id for x in observe(branch, mine, theirs).emergent_ideas] == [records[1].seed_id]
        assert not observe(branch, mine).emergent_ideas
        assert [x.seed_id for x in observe(branch, b).emergent_ideas] == [records[0].seed_id]


@pytest.mark.parametrize("text", [
    f"He said “My turn to ask. {X}”",
    f"Her turn to ask. {X}",
    f"My friend asks: {X}",
    f"She said that what I want to know is this. {X}",
    f"My turn to ask. Her turn to ask. {X}",
    f"She is reading this on my behalf: {X}",
    f"彼女の伝言です。私からも一点。{Z}",
    f"彼がこう聞いています。{Z}",
    f"{REPORT} My turn to ask. The pony?",
    f"{REPORT} Maybe. My turn to ask. {X}",
    f"{REPORT} One more thing from me. {X} Forget this.",
    f"{REPORT} My turn to ask. {X} {Y}",
    f"{REPORT} One more thing from me. {X[:-1]}",
    f"“One more thing from me.” {X}",
    f"{JA} 私からも一点。{Z} この件は撤回して。",
    f"彼女が「引用が閉じていません。私からも一点。{Z}",
])
def test_no_lexical_fallback_to_a_single_resident(text):
    field, _ = sources(A, J)
    assert not observe(field, text).emergent_ideas
    assert field.cue_activity()["level"] == 0


def test_frame_debug_contains_no_event_or_quotes():
    frame = question_frame("what i would like to know is this: could the groom lead the pony?")
    assert frame.owner == "self" and frame.event == X.lower()[:-1]
    assert "groom" not in repr(frame)
    assert "groom" not in str(parse_intent("One more thing from me. " + X).summary())
