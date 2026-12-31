"""A marked pause in a complete permission question does not introduce an event."""
import pytest

from core.intent_echo import parse_intent
from test_intent_echo import observe, sources
from test_question_ownership import A, X, J, Z, REPORT, JA


@pytest.mark.parametrize("mine,theirs", [
    ("最後に、私からの質問を聞いていただけますか？", "最後に、私の同僚からの質問を聞いていただけますか？"),
    ("僕の疑問にもう少し、付き合ってくれますか？", "僕の姉の疑問にもう少し、付き合ってくれますか？"),
    ("Would you consider my question, please?", "Would you consider my editor’s question, please?"),
    ("Can we take a question of ours, please?", "Can we take a question of his, please?"),
])
def test_pause_in_the_lead_cannot_supply_a_question_or_lose_the_owner(mine, theirs):
    ja = "？" in mine
    a, q, report, bridge = (J, Z, JA, "それはですね、") if ja else (A, X, REPORT, "Here it is: ")
    model, (trace,) = sources(a)
    for count, lead in enumerate((theirs, mine)):
        expected = [trace.seed_id] * count
        variants = (lead, lead.replace("、", "").replace(",", ""))
        for intro in variants:
            for first in (intro, report + " " + intro):
                link = parse_intent(first).next_question
                assert link and link.personal == bool(count)
                for follow in (q, bridge + q):
                    branch = model.fork()
                    assert not observe(branch, first).emergent_ideas
                    assert [i.seed_id for i in observe(branch, follow).emergent_ideas] == expected
                    assert not observe(branch, follow).emergent_ideas
            branch = model.fork()
            assert [i.seed_id for i in observe(branch, intro + " " + q).emergent_ideas] == expected
            assert not observe(branch, bridge + q).emergent_ideas


@pytest.mark.parametrize("line", [
    "Would you consider my question, please? " + X,
    "May I ask my question, please? " + REPORT,
    REPORT + " Could you translate my question, please?",
    "Can you, she asked, answer my question?",
    "Can you answer my question, please? Cancel it.",
    "最後に、私の質問にお答えいただけますか？" + Z,
    "私の質問を、翻訳していただけますか？",
    "最後に、私の質問を聞いてくれますか？" + JA,
    "最後に、私の質問を聞いてくれますか？やっぱり撤回して。",
    "最後に、私が彼の質問を代読していいですか？",
])
def test_no_personal_carry_over_after_a_complete_event_interruption_or_ambiguous_lead(line):
    link = parse_intent(line).next_question
    assert link is None or not link.personal
