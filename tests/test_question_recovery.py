"""An opening has an owner before any later social turn or retrieval decision."""

from dataclasses import replace
from itertools import product

import pytest
from core.intent_echo import parse_intent
from core.question_ownership import MAX_PAUSE_TURNS
from test_intent_echo import sources
from test_question_detours import GUEST, JRETURN, PERSONAL, RETURN
from test_question_handoff import FOLLOW, OTHER, OWN, recalled
from test_question_ownership import A, B, J, K, X, Z


def test_a_number_is_optional_only_inside_a_complete_personal_or_reported_question():
    for intro, verb, count in product(
        (
            "私にも",
            "わたしは",
            "僕たちも",
            "こちらとしては",
            "先生にも",
            "彼女も",
            "向こうは",
            "親戚としては",
        ),
        ("確認し", "伺い", "尋ね", "確かめ", "聞き"),
        ("", "一つ", "あと一点"),
    ):
        statement = intro + count + verb + "たいことがあります。"
        link = parse_intent(statement).next_question
        assert link and link.personal == intro.startswith(("私", "わたし", "僕たち", "こちら")), statement
        assert not parse_intent("「" + statement + "」").next_question
        assert not parse_intent(statement + "取り下げて。").next_question


def test_no_count_does_not_remove_the_subject_or_finite_predicate():
    for part in (
        "確認したいことがあります。",
        "僕にも尋ねたいことが。",
        "彼の報告を聞きたい。",
        "彼女にも質問かな？",
        "確認したいことがあるらしい。",
        "私も今日の天気が気になる。",
    ):
        assert not parse_intent(part).next_question


@pytest.mark.parametrize(
    "a,b,lead,guest,note,chat,bridge,back,bare",
    [
        (A, B, OWN, OTHER, "A robin flew across the lawn.", "Nice! 😊", FOLLOW, RETURN, X),
        (J, K, PERSONAL, GUEST, "庭の鳥が飛んでいったよ。", "どうも！", "内容はこれです。" + Z, JRETURN, Z),
    ],
)
def test_a_comment_needs_two_more_distinct_acts(a, b, lead, guest, note, chat, bridge, back, bare):
    f, (trace, _) = sources(a, b)
    for step in (lead, note):
        assert not recalled(f, step)
    link = f._question_link
    assert link.stage == "dormant" and link.gap == 1
    assert not link.permits_reference
    assert not parse_intent(bare, previous=link).question_only
    assert note not in repr(link)
    for ref in (bridge, back):
        assert not recalled(f.fork(), ref)
    before = f.fork()
    assert not recalled(f, chat)
    assert f._question_link.stage == "signalled" and f._question_link.gap == 2
    assert not parse_intent(bare, previous=f._question_link).question_only
    for ref in (bridge, back):
        g = f.fork()
        assert g.plan_intent(ref).selected
        assert recalled(g, ref) == [trace.seed_id]
        assert not recalled(g, ref)
        assert not recalled(g, ref)
    for step in (note, back):
        assert not recalled(f, step)
    assert not recalled(before, guest)
    for step in (note, chat, bridge):
        assert not recalled(before, step)


def test_tentative_cue_never_refreshes_and_a_reference_alone_cannot_confirm_it():
    link = parse_intent(OWN).next_question
    note = "Our cat curled up on the chair."
    dormant = parse_intent(note, previous=link).next_question
    repeat = parse_intent("Back to that question.", previous=dormant).next_question
    assert repeat.stage == "dormant" and repeat.gap == 2
    assert parse_intent(RETURN, previous=repeat).blocked
    for i in range(1, MAX_PAUSE_TURNS + 1):
        after = parse_intent("Thanks!", previous=replace(dormant, gap=i)).next_question
        result = parse_intent(FOLLOW, previous=after)
        assert result.question_only == (i < MAX_PAUSE_TURNS)
        if after:
            assert after.gap == i + 1
