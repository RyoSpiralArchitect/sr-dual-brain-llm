"""Change one surface feature and keep the source assignment explicit."""
import pytest

from core.intent_echo import parse_intent
from test_cue_dynamics import ask
from test_recall_roles import primed


@pytest.mark.parametrize("predicate,decision", [
    ("resume the linen scarf", "continue"),
    ("bring back the linen scarf", "continue"),
    ("not drop the linen scarf", "continue"),
    ("not resume the linen scarf", "withdraw"),
    ("shelve the linen scarf", "withdraw"),
    ("put the linen scarf to one side for today", "withdraw"),
    ("set the linen scarf aside", "withdraw"),
    ("leave the linen scarf for later", "withdraw"),
    ("draw a line under the linen scarf", "withdraw"),
])
def test_one_proposal_grammar_in_direct_and_reported_speech(predicate, decision):
    controls = []
    for prefix in ("Let's", "Let’s", "Let us"):
        line = f"{prefix} {predicate}."
        control = parse_intent(line)
        controls.append(control)
        assert control.disposition == decision
        assert (control.content if decision == "continue" else control.excluded[0]) == "the linen scarf"
        for report in (f"She wrote “{line}”", f"The host said {line}"):
            assert parse_intent(report).reported_only
            override = parse_intent(report + " Continue the wool coat.")
            assert override.disposition == "continue" and override.content == "the wool coat"
    assert len(set(controls)) == 1


def test_a_title_or_permission_request_is_not_a_proposal():
    assert parse_intent("Resume “Let Us Sing”.").content == "let us sing"
    for line in ("Let us know about the linen scarf.", "Would they let us keep the linen scarf?"):
        assert parse_intent(line).disposition == "neutral"


@pytest.mark.parametrize("anchor,action", [
    ("原稿", "校正"), ("風景", "撮影"), ("経路", "確認"), ("荷物", "発送"),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_the_follow_up_never_supplies_a_vote_or_hides_a_second_subject(anchor, action, reverse):
    case = (f"旅行の記録には{anchor}が必要です。", "旅行は楽しい？", "記録は長い？",
            f"海外の{action}には費用がかかりますか？", "")
    field, (intended, rival) = primed(case, reverse)
    for text in (f"これは{anchor}を{action}する？", f"それはこの{anchor}を{action}できる？",
                 f"この{anchor}を{action}したいんだけど時間はある？",
                 f"{anchor}を{action}したいんですけど時間がありますか？"):
        branch = field.fork()
        plan = branch.plan_intent(text)
        assert plan.selected == (intended.seed_id, intended.qid) and plan.peak == 9
        assert ask(branch, text)[0]
        repeated, state = ask(branch, text)
        assert not repeated and state["level"] == 0
        assert not ask(branch, "海外は遠い？")[0]
        assert branch.plan_intent(case[3]).selected == (rival.seed_id, rival.qid)
        assert ask(branch, case[3])[0] and not ask(branch, case[3])[0]
    for text in (f"これは{action}を{anchor}する？", f"それは{anchor}と{action}の話？",
                 f"{anchor}を{action}したいんだけど海外の時間はある？",
                 f"{anchor}を{action}したいんだけど別の手段はある？",
                 f"{anchor}を{action}したいんだけど{action}はある？",
                 f"{anchor}を{action}したいんだけど時間はある？手段は？",
                 f"「これは{anchor}を{action}する？」"):
        assert field.plan_intent(text).selected is None
