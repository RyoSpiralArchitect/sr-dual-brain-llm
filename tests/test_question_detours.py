"""An aside can preserve a pending speaker. It cannot supply or approve a source."""
import asyncio
from itertools import product
import json

import pytest

from core.intent_echo import parse_intent
from core.memory_answerability import AnswerabilityGate
from core.prefrontal_cortex import PrefrontalCortex
from core.shared_memory import SharedMemory
from test_intent_echo import observe, process, sources
from test_memory_answerability import RecordingChecks
from test_question_handoff import FOLLOW, OTHER, OWN, recalled
from test_question_ownership import A, B, J, K, X, Y, Z

PERSONAL = "僕からも一点。"
GUEST = "僕の姉からの質問です。"
RETURN = "Back to the earlier question: " + X
JRETURN = "さっきの問いに戻ると、" + Z


@pytest.mark.parametrize("mine,guest,aside,question,main,rival", [
    (OWN, OTHER, "Oh, thanks!", X, A, B),
    (OWN, OTHER, "I’ll grab some water.", FOLLOW, A, B),
    (OWN, OTHER, "Hold on a moment.", RETURN, A, B),
    (OWN, OTHER, "How are you doing?", "About that question, " + Y, B, A),
    (OWN, OTHER, "👍", FOLLOW, A, B),
    (PERSONAL, GUEST, "ありがとう！", Z, J, K),
    (PERSONAL, GUEST, "お茶を取ってくるね。", JRETURN, J, K),
    (PERSONAL, GUEST, "元気？", "内容はこれです。" + Z, J, K),
    (PERSONAL, GUEST, "☕️", JRETURN, J, K),
])
def test_one_turn_and_multi_turn_asides(mine, guest, aside, question, main, rival):
    f, (_, trace) = sources(rival, main)
    for lead, other, expected in ((mine, guest, [trace.seed_id]), (guest, mine, [])):
        g = f.fork()
        for text in (lead, aside, aside, aside):
            assert not recalled(g, text, other)
            assert g.cue_activity()["level"] == 0
        for _ in range(3):
            assert bool(g.plan_intent(question).selected) == bool(expected)
        assert recalled(g, question) == expected
        assert not recalled(g, question)


@pytest.mark.parametrize("pause", [
    "Thanks! Withdraw this request.", "Actually, forget it.", "Goodbye.", "Maybe.", "Tea?", "Stop.",
    "Take a different topic.", "No.", "No thanks.", "My turn? Or hers?", "Hello, her question is next.",
    "How do birds fly?", "He said “Thanks!”", "“Thanks!”, she said.", "“Nice day.”", "How are you? Ask him.",
    "ありがと、やっぱりやめて。", "ごめん、もういい。", "取り消し", "いや。", "さようなら。", "ちょっと違う。",
    "明日の天気は？", "彼が「どうも」と言った。", "待って、別の話にしよう。", "？", "??",
])
def test_a_short_or_social_looking_boundary_cannot_extend_a_personal_handoff(pause):
    f, _ = sources(A, J)
    lead, q = (PERSONAL, JRETURN) if any("ぁ" <= c <= "鿿" for c in pause) else (OWN, FOLLOW)
    for text in (lead, "😊", pause, "👍", q):
        assert not recalled(f, text)
    assert not PrefrontalCortex.is_social_pause(pause)


@pytest.mark.parametrize("lead", [OWN, OTHER])
def test_an_expired_or_third_party_question_cannot_fall_back_to_the_only_resident(lead):
    from core.question_ownership import MAX_PAUSE_TURNS

    f, (trace,) = sources(A)
    # Isolate ownership expiry. This fixture's ordinary seed falls below
    # the salience threshold before the longer cap (tested separately).
    f._seed_cache[0].intensity = 0.6
    assert not recalled(f, lead)
    for _ in range(MAX_PAUSE_TURNS):
        assert not recalled(f, "Thanks!")
    assert f._question_link.gap == MAX_PAUSE_TURNS
    snapshot = f.fork()
    assert recalled(snapshot, X) == ([trace.seed_id] if lead == OWN else [])
    for _ in range(3):
        assert not recalled(f, "Thanks!")
        assert f._question_link.personal is None and not f._question_link.language
    for q in (X, FOLLOW, RETURN):
        expired = f.fork()
        for _ in range(2):
            assert not recalled(expired, q)
    assert not recalled(f, OWN)
    assert recalled(f, X) == [trace.seed_id]


def test_remembering_the_speaker_does_not_restore_faded_evidence():
    f, _ = sources(A)
    assert not recalled(f, OWN)
    f._seed_cache[0].intensity = 0.081
    assert not recalled(f, "Hello!")
    assert f._question_link.personal and not f._seed_cache[0].salient
    assert not f.plan_intent(X).selected and not recalled(f, X)


def test_an_explicit_owner_replaces_the_pending_one_and_does_not_inherit_the_age():
    f, (trace,) = sources(A)
    for text in (OWN, "Hi.", OTHER, "Thanks!", X, X, OWN, "Hi."):
        assert not recalled(f, text)
    assert f._question_link.gap == 1
    assert recalled(f, RETURN) == [trace.seed_id]


@pytest.mark.parametrize("line", [
    RETURN + " Drop this request.", "Back to his question: " + X, "About that question, the groom?",
    "Back to the question: Stop this request.", "“Back to that question: " + X + "”",
    "さっきの質問ですが、弁護士を取材できますか？", JRETURN + "撤回します。", "彼女の質問に戻ると、" + Z,
])
def test_no_missing_actor_no_foreign_return_and_no_unscoped_prefix(line):
    f, _ = sources(A, J)
    for text in (PERSONAL if "弁護士" in line else OWN, "👍", line):
        assert not recalled(f, text)


def test_an_aside_cannot_refresh_a_return_and_a_quote_cannot_supply_a_new_one():
    f, (trace,) = sources(A)
    for text in ("Just a moment.", RETURN, OWN, "Just a moment.", "Back to that question."):
        assert not recalled(f, text)
    assert f._question_link.gap == 2
    assert recalled(f, X) == [trace.seed_id]
    assert not recalled(f, FOLLOW)
    assert parse_intent("Thanks!").next_question is None


@pytest.mark.parametrize("stop", ["scope", "skipped", "aborted", "different_language", "cancelled"])
def test_a_pause_is_session_local_and_cannot_bypass_lifecycle_boundaries(stop):
    f, _ = sources(A, J)
    for turn in (OWN, "Thanks!"):
        with f.question_turn(scoped=False):
            assert not recalled(f, turn)
    if stop == "aborted":
        with pytest.raises(asyncio.CancelledError):
            with f.question_turn(scoped=False):
                observe(f, "Hi!")
                raise asyncio.CancelledError
    elif stop == "different_language":
        assert not recalled(f, JRETURN)
    else:
        with f.question_turn(scoped=stop == "scope"):
            if stop == "skipped":
                assert f.plan_intent(FOLLOW).selected
            else:
                assert not recalled(f, "Drop this request." if stop == "cancelled" else "Hi!")
    assert not recalled(f, FOLLOW)


@pytest.mark.parametrize("mine,guest,pause,cancel,report,other,finish", [
    (OWN, OTHER, "Thanks!", "Drop this request.", "She said “My turn to ask.”",
     "Are comets bright?", FOLLOW),
    (PERSONAL, GUEST, "ありがとう。", "この件は取り下げて。", "彼が「僕からも一点」と言った。",
     "月は丸いですか？", JRETURN),
])
def test_last_uninterrupted_owner_over_four_turns(mine, guest, pause, cancel, report, other, finish):
    # Independent reference semantics. The last non-social act must
    # be a personal introduction, regardless of earlier permutations.
    for path in product((mine, guest, pause, cancel, report, other), repeat=4):
        state = None
        for line in path:
            state = parse_intent(line, previous=state).next_question
        last = next((line for line in reversed(path) if line != pause), None)
        final = parse_intent(finish, previous=state)
        assert final.question_only == (last == mine), path
        assert final.blocked == (last != mine), path
        if state and not state.personal and state.repeat is None:
            # The handoff has ended. Only the bare repeat must still be vetoed.
            spent = final.next_question
            assert spent and spent.personal is False and spent.repeat is not None, path
            assert parse_intent(X if finish == FOLLOW else Z, previous=spent).blocked, path
            assert parse_intent(other, previous=spent).next_question is None, path
        else:
            assert final.next_question is None, path


@pytest.mark.asyncio
async def test_paused_guest_never_reaches_preparation_and_positive_support_is_still_checked():
    f, (trace,) = sources(A)
    checks = RecordingChecks()
    mem = SharedMemory(answerability_gate=AnswerabilityGate(checks))
    mem.store(trace)
    for turn in (OTHER, "Thanks!", "Just a second.", X, X, OWN, "How are you?", "Hi!"):
        intent, report, left, request = await process(f, mem, turn, cortex=PrefrontalCortex())
        assert not report["emergent_ideas"] and not left and not request.get("memory_evidence")
        assert "groom" not in json.dumps(intent)
        assert not checks.requests
        assert [x.seed_id for x in f._seed_cache] == [trace.seed_id]
    _, report, left, request = await process(f, mem, RETURN, change=lambda: mem.past_qas.remove(trace))
    assert checks.requests
    assert not report["emergent_ideas"] and not request.get("memory_evidence")
    assert trace.answer not in json.dumps(request)

@pytest.mark.parametrize("lead,guest,pause,end,a,b", [
    (OWN, OTHER, "Thanks 😊", RETURN, A, B),
    (OWN, OTHER, "One moment. I'll get my coffee.", FOLLOW, A, B),
    (OWN, OTHER, "Quick aside, it's raining here.", RETURN, A, B),
    (OWN, OTHER, "OK, thanks! 🌀", X, A, B),
    (PERSONAL, GUEST, "ありがと〜🐈‍⬛", JRETURN, J, K),
    (PERSONAL, GUEST, "ちょっと待って。お茶を取ってくるね！", JRETURN, J, K),
    (PERSONAL, GUEST, "余談だけど、今日は寒いね。", Z, J, K),
])
def test_one_message_can_combine_whole_social_acts(lead, guest, pause, end, a, b):
    f, (trace, _) = sources(a, b)
    for intro in (lead, guest):
        branch = f.fork()
        for text in (intro, pause):
            assert not recalled(branch, text)
        assert branch._question_link.gap == 1
        assert recalled(branch, end) == ([trace.seed_id] if intro == lead else [])
        assert not recalled(branch, end)


@pytest.mark.parametrize("language,remark", [
    ("en", "My cat jumped on the keyboard."),
    ("en", "The plane flew over my house!"),
    ("ja", "猫がキーボードに乗ってきた。"),
    ("ja", "家の前でバスが止まったよ。"),
])
def test_an_unclassified_observation_cannot_finish_a_guest_question_or_keep_permission(language, remark):
    if language == "en":
        a, b, own, guest, bare, reference, new = A, B, OWN, OTHER, X, RETURN, "How big is the moon?"
    else:
        a, b, own, guest, bare, reference, new = J, K, PERSONAL, GUEST, Z, JRETURN, "月の大きさは？"
    assert not PrefrontalCortex.is_social_pause(remark)
    base, (trace, _) = sources(a, b)
    mine = base.fork()
    for text in (own, remark, reference):
        assert not recalled(mine, text)
    for text in (guest, remark, "😊"):
        assert not recalled(base, text)
    for q in (bare, reference):
        other = base.fork()
        assert not recalled(other, q)
        assert not recalled(other, q)
    for reset in (own, new):
        fresh = base.fork()
        assert not recalled(fresh, reset)
        assert recalled(fresh, bare) == [trace.seed_id]


def test_fragments_and_joiners_cannot_disguise_a_new_instruction():
    for joiner in (", ", "、", "。", " — ", "☕", "!? ", "\n"):
        for bad in ("not now", "cancel the previous request", "he asked", "never mind", "撤回", "質問を変えて"):
            for a, b in ((bad, "Thanks"), ("ありがとう", bad)):
                assert not PrefrontalCortex.is_social_pause(a + joiner + b)
    assert not PrefrontalCortex.is_social_pause("Thanks! " * 4)
    assert not PrefrontalCortex.is_social_pause("Thanks! " * 20)


@pytest.mark.parametrize("head,personal,other", [
    ("One more question", "my", "his"), ("Another small point", "our", "our lead’s"),
    ("One thing", "my", "their"), ("Just one last question", "our", "the buyer's"),
])
def test_intro_verb_omission_changes_neither_the_owner_nor_the_interruptions(head, personal, other):
    for person, mine in ((personal, True), (other, False)):
        for verb in ("", " is", " that is", " that’s", " has been", " that has been"):
            intro = f"{head}{verb} on {person} mind."
            link = parse_intent(intro).next_question
            assert link and link.personal is mine, intro
            after = parse_intent("One minute. Thanks!", previous=link).next_question
            assert parse_intent(RETURN, previous=after).question_only is mine
            assert not parse_intent("Never mind.", previous=after).next_question
            for unsafe in (f"She said “{intro}”", intro + " Actually, never mind.", "Maybe " + intro):
                assert not parse_intent(unsafe).next_question


def test_a_possessor_does_not_bind_the_intro_to_an_unrelated_mention():
    for text in ("One more question on the table.", "My mind is made up.",
                 "One more question on my mind or his.", "One idea on her mind."):
        assert not parse_intent(text).next_question
