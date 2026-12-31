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


@pytest.mark.parametrize("cut", ["quote", "withdraw", "new", "scope", "skipped", "failed", "guest"])
def test_a_dormant_turn_cannot_survive_a_boundary(cut):
    f, _ = sources(A, B)
    assert not recalled(f, OWN)
    assert not recalled(f, "A robin flew across the lawn.")
    assert f._question_link.stage == "dormant"
    if cut == "failed":
        with pytest.raises(RuntimeError):
            with f.question_turn(scoped=False):
                assert not recalled(f, "Thanks!")
                raise RuntimeError("no response")
    elif cut in ("scope", "skipped"):
        with f.question_turn(scoped=cut == "scope"):
            if cut == "scope":
                assert not recalled(f, "Thanks!")
    else:
        text = dict(quote="She said “Hi.”", withdraw="Never mind.", new="Is this a new topic?", guest=OTHER)
        assert not recalled(f, text[cut])
    for q in ("Thanks!", RETURN, RETURN):
        assert not recalled(f, q)


def test_an_emerged_memory_clears_a_tentative_speaker_even_after_a_normal_plan(monkeypatch):
    f, _ = sources(A, B)
    assert not recalled(f, OWN)
    note = "Our cat curled up on the chair."
    assert f.resolve_intent(note).next_question.stage == "dormant"
    # A successful competing lookup at the harvest boundary is decisive.
    monkeypatch.setattr(f, "_harvest_emergent", lambda *a, **k: [object()])
    f.analyse(question=note)
    assert f._question_link is None


@pytest.mark.parametrize(
    "line",
    [
        "The manager wants to hear from you.",
        "My colleague sent a request.",
        "Her turn to ask.",
        "The project has changed topic.",
        "A guest asked for assistance.",
        "I’m still deciding.",
        "My colleague said “How about this?”",
        "Forget the request.",
        "Another topic please.",
        "同僚が確認したいことがある。",
        "話を変えよう。",
        "彼女が伝言を頼んできた。",
        "彼が「どうも」と言った。",
    ],
)
def test_a_report_change_or_transfer_cannot_be_a_dormant_personal_cue(line):
    lead, back = (PERSONAL, JRETURN) if "。" in line else (OWN, RETURN)
    link = parse_intent(lead).next_question
    for text in (line, "🙂"):
        link = parse_intent(text, previous=link).next_question
    assert parse_intent(back, previous=link).blocked


def test_a_guest_cannot_supply_a_bare_question_through_unfamiliar_fragments():
    f, _ = sources(A, B)
    for q in (OTHER, "Oh wow!", "Rain again.", "👍", X, X):
        assert not recalled(f, q)
    assert not recalled(f, OWN)
    assert recalled(f, X)


@pytest.mark.parametrize(
    "intro,guest,comment,social,reference,direct,first,second",
    [
        (OWN, OTHER, "A radio started playing.", "Nice!", RETURN, X, A, B),
        (PERSONAL, GUEST, "隣で音楽が流れている。", "いいね！", JRETURN, Z, J, K),
    ],
)
def test_order_of_identical_asides_only_changes_the_dependent_personal_return(
    intro, guest, comment, social, reference, direct, first, second
):
    base, (trace, _) = sources(first, second)
    for who, messages in product((intro, guest), ((comment, social), (social, comment))):
        trial = base.fork()
        for line in (who, *messages):
            assert not recalled(trial, line)
        # A free-standing event still goes through ordinary source checks.
        assert recalled(trial.fork(), direct) == ([trace.seed_id] if who == intro else [])
        allowed = who == intro and messages[-1] == social
        assert trial.resolve_intent(reference).question_only == allowed
        assert recalled(trial, reference) == ([trace.seed_id] if allowed else [])
        assert not recalled(trial, reference)


def test_a_comment_at_every_position_in_the_window_never_resets_the_clock():
    social = "Okay."
    for gap in range(1, MAX_PAUSE_TURNS + 2):
        for position in range(gap):
            for lead in (OWN, OTHER):
                link = parse_intent(lead).next_question
                for i in range(gap):
                    message = "A radio started playing." if i == position else social
                    link = parse_intent(message, previous=link).next_question
                    if link and link.personal is not None:
                        assert link.gap == i + 1
                can_use = lead == OWN and gap <= MAX_PAUSE_TURNS and position + 1 < gap
                for question in (FOLLOW, RETURN):
                    decision = parse_intent(question, previous=link)
                    assert decision.question_only == can_use
                    assert decision.blocked != can_use
                    if link and not link.personal and link.repeat is None:
                        spent = decision.next_question
                        assert spent and spent.personal is False and spent.repeat is not None
                        assert parse_intent(X, previous=spent).blocked
                        assert parse_intent("Are comets bright?", previous=spent).next_question is None
                    else:
                        assert decision.next_question is None
