"""An adjacent speaker handoff licenses no evidence by itself."""
import asyncio
from dataclasses import replace
import json

import pytest

from core.memory_answerability import AnswerabilityGate
from core.prefrontal_cortex import PrefrontalCortex
from core.shared_memory import SharedMemory
from test_intent_echo import observe, process, sources
from test_memory_answerability import RecordingChecks
from test_question_ownership import A, B, J, K, X, Y, Z, REPORT, JA

OWN = "One more question from me."
OTHER = "One more question from her."
FOLLOW = "Here it is: " + X


def recalled(f, q, draft=""):
    return [x.seed_id for x in observe(f, q, draft).emergent_ideas]


@pytest.mark.parametrize("a,b,report,self_intro,other_intro,question", [
    (A, B, REPORT, OWN, OTHER, FOLLOW),
    (A, B, REPORT, "What we want to know is this.", "What they want to know is this.", "It's this: " + X),
    (A, B, REPORT, "My turn to ask.", "His turn to ask.", X),
    (J, K, JA, "僕からも一つ。", "相手からも一つ。", "その質問です。" + Z),
    (J, K, JA, "私からも一点。", "彼女からも一点。", Z),
])
def test_last_turn_is_identical_in_two_independent_branches(a, b, report, self_intro, other_intro, question):
    f, (rival, target) = sources(b, a)
    mine, guest = f.fork(), f.fork()
    assert not recalled(mine, report + " " + self_intro, other_intro)
    assert not recalled(guest, report + " " + other_intro, self_intro)
    for _ in range(3):
        assert mine.plan_intent(question).selected == (target.seed_id, target.qid)
        assert guest.plan_intent(question).selected is None
    assert recalled(mine, question) == [target.seed_id]
    assert not recalled(mine, question)
    for _ in range(3):
        assert not recalled(guest, question)
        assert guest.cue_activity()["level"] == 0
    assert recalled(guest, self_intro + " " + a) == [target.seed_id]
    assert recalled(mine, b) == recalled(guest, b) == [rival.seed_id]
    assert recalled(f, a) == [target.seed_id]


@pytest.mark.parametrize("history", [
    (), (OTHER,), ("They said “My turn to ask.”",), (OWN + " " + REPORT,),
    (OWN, "How are comets formed?"), (OWN, "Withdraw this request."), (OWN, "Perhaps."),
    (OWN, "He said “His turn to ask.”"), (OWN, OTHER), (OWN, "Can the pony?"),
    ("She said “I have a question.",), ("私からも一点。",),
])
def test_no_stale_assignment_or_positive_votes_from_a_report(history):
    f, (a,) = sources(A)
    for q in history:
        assert not recalled(f, q)
    assert not recalled(f, FOLLOW)
    assert f.cue_activity()["level"] == 0
    assert recalled(f, A) == [a.seed_id]


@pytest.mark.parametrize("lead,q", [
    ("My colleague asked:", X), ("My colleague is asking a question.", X),
    ("A question from the conductor.", X), ("I am passing on her question.", X),
    ("She's wondering about something.", X), ("Her turn to ask.", X.upper()),
    ("同僚からの質問です。", Z), ("先方が知りたがっていることです。", Z),
    ("友人の疑問を代読します。", Z), ("彼から確認したいことがあるそうです。", Z),
])
def test_a_third_party_is_not_a_lexical_cue_even_with_just_one_possible_source(lead, q):
    f, rows = sources(A if q.isascii() else J)
    assert not recalled(f, lead)
    for text in (q, q.lower(), q.replace(" ", "   ")):
        assert not recalled(f, text)
    own = OWN if q.isascii() else "私からも一点。"
    assert recalled(f, own + " " + q) == [rows[0].seed_id]


def test_an_unrelated_question_ends_a_negative_repeat_without_choosing_the_rival():
    f, (a, b) = sources(A, B)
    assert not recalled(f, OTHER)
    assert not recalled(f, X)
    assert not recalled(f, X.lower())
    assert recalled(f, Y) == [b.seed_id]
    assert recalled(f, X) == [a.seed_id]


def test_missing_actor_cannot_be_filled_from_a_previous_turn_or_the_only_source():
    f, _ = sources("弁護士を取材する？")
    assert not recalled(f, JA + "私から一点。")
    assert not recalled(f, "その質問です。弁護士を取材できますか？")


@pytest.mark.parametrize("boundary", ["skipped", "cancel", "scoped", "next_scoped"])
def test_failed_skipped_or_declared_turns_break_personal_handoffs(boundary):
    f, _ = sources(A)
    if boundary == "cancel":
        with pytest.raises(asyncio.CancelledError):
            with f.question_turn(scoped=False):
                observe(f, OWN)
                raise asyncio.CancelledError
    else:
        with f.question_turn(scoped=boundary == "scoped"):
            observe(f, OWN)
        if boundary == "skipped":
            with f.question_turn(scoped=False):
                assert f.plan_intent(FOLLOW).selected
    with f.question_turn(scoped=boundary == "next_scoped"):
        assert not recalled(f, FOLLOW)


@pytest.mark.asyncio
async def test_guest_question_never_reaches_support_preparation_or_self_seeds():
    f, (a, b) = sources(A, B)
    checks = RecordingChecks()
    memory = SharedMemory(answerability_gate=AnswerabilityGate(checks))
    memory.store(a)
    memory.store(b)
    for turn in (OTHER, X, X):
        intent, report, left, request = await process(f, memory, turn, cortex=PrefrontalCortex())
        assert not report["emergent_ideas"] and not left and not request.get("memory_evidence")
        assert "groom" not in json.dumps(intent)
        assert not checks.requests
        assert {x.seed_id for x in f._seed_cache} == {a.seed_id, b.seed_id}
    _, _, _, request = await process(f, memory, OWN + " " + X)
    assert request["memory_evidence"][0]["answer"] == a.answer


@pytest.mark.asyncio
async def test_handoff_cannot_override_a_failed_approval():
    f, (a, b) = sources(A, B)
    checks = RecordingChecks()
    memory = SharedMemory(answerability_gate=AnswerabilityGate(checks))
    memory.store(replace(a, answer="DENY " + a.answer))
    memory.store(b)
    for q in (OWN, FOLLOW, FOLLOW):
        _, report, left, request = await process(f, memory, q, cortex=PrefrontalCortex())
        assert not report["emergent_ideas"] and not left and not request.get("memory_evidence")
        assert {x.seed_id for x in f._seed_cache} == {a.seed_id, b.seed_id}
    assert [r["answer"] for r in checks.requests[0]["records"]] == ["DENY " + a.answer]


def test_adding_a_scope_does_not_remove_a_third_party_veto():
    f, _ = sources(A)
    with f.question_turn(scoped=True):
        assert not recalled(f, OTHER)
    with f.question_turn(scoped=True):
        assert not recalled(f, X)


@pytest.mark.asyncio
async def test_handoff_cannot_revive_a_source_removed_while_drafting():
    f, (a, b) = sources(A, B)
    memory = SharedMemory()
    memory.store(a)
    memory.store(b)
    await process(f, memory, OWN)
    _, report, _, payload = await process(f, memory, FOLLOW, change=lambda: memory.past_qas.remove(a))
    assert not report["emergent_ideas"] and not payload.get("memory_evidence")
    assert b.answer not in json.dumps(payload)
