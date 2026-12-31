"""A reported statement has no vote on the speaker's own event question."""
from dataclasses import replace
import json

import pytest

from core.intent_echo import parse_intent
from core.memory_answerability import AnswerabilityGate
from core.prefrontal_cortex import PrefrontalCortex
from core.shared_memory import SharedMemory
from test_intent_echo import observe, process, sources
from test_memory_answerability import RecordingChecks


A = "Can the rabbit chase the tortoise?"
B = "Can the tortoise chase the rabbit?"
REPORT = "They said “Can the tortoise chase the rabbit?”"
ASK = "My own question is: Could the rabbit chase the tortoise?"
PROBE = REPORT + " " + ASK
JA = "記録には「画家が作家を取材する？」とある。"


@pytest.mark.parametrize("a,b,report,ask", [
    (A, B, REPORT, ASK),
    (A, B, REPORT, "My question is: " + A),
    (A, B, 'The letter reads “He said ‘Forget this.’”', "We'd like to know: Is the tortoise chased by the rabbit?"),
    ("作家が画家を取材する？", "画家が作家を取材する？", JA, "僕の質問は、画家を作家が取材する？"),
])
@pytest.mark.parametrize("reverse", [True, False])
def test_explicit_voice_needs_the_event_outside_the_quote(a, b, report, ask, reverse):
    f, rows = sources(b, a) if reverse else sources(a, b)
    for q in (report + " " + ask, ask + " " + report):
        branch = f.fork()
        intent = parse_intent(q)
        assert intent.question_only and not intent.blocked and intent.summary()["question_only"]
        assert intent.content and intent.content not in str(intent.summary())
        assert [x.seed_id for x in observe(branch, q, draft=b).emergent_ideas] == [rows[int(reverse)].seed_id]
        assert not observe(branch, q).emergent_ideas
        assert [x.seed_id for x in observe(branch, b).emergent_ideas] == [rows[int(not reverse)].seed_id]


@pytest.mark.parametrize("q", [
    REPORT, REPORT + " " + REPORT, "They said “" + ASK + "”", REPORT + " His question is: " + A,
    REPORT + " " + A, REPORT + " My question is: the rabbit?", REPORT + " " + ASK[:-1],
    REPORT + " " + ASK + " " + ASK, REPORT + " My question is: Can the rabbit chase the rabbit?",
    PROBE + " Cancel this.", "Maybe. " + PROBE, "What if " + PROBE, PROBE + " Or not?",
    REPORT[:-1] + " " + ASK, "They said \0 " + ASK, REPORT + " \0 " + ASK, PROBE + " “Another quote”",
    JA + "彼の質問は、画家を作家が取材する？", JA + "僕の質問は、画家を作家が取材する？まだ迷っています。",
])
def test_no_release_from_reported_uncertain_or_unseparated_words(q):
    f, _ = sources(A, B, "作家が画家を取材する？")
    assert not parse_intent(q).question_only
    assert not observe(f, q).emergent_ideas


@pytest.mark.parametrize("residents", [
    (B,), ("What did the rabbit and tortoise eat?",), ("A rabbit ate a carrot.",),
    (A, "The rabbit and the tortoise are friends."), (A, "Can a rabbit chase a tortoise?"),
])
def test_a_quote_cannot_prime_supply_missing_words_or_break_a_tie(residents):
    f, _ = sources(*residents)
    for _ in range(2):
        result = observe(f, PROBE)
        assert not result.emergent_ideas and f.cue_activity()["level"] == 0
    assert len(f._seed_cache) == len(residents)


@pytest.mark.asyncio
async def test_authored_return_cannot_bypass_denial_or_turn_the_quote_into_a_seed():
    f, (a, b) = sources(A, B)
    checks = RecordingChecks()
    memory = SharedMemory(answerability_gate=AnswerabilityGate(checks))
    memory.store(replace(a, answer="DENY " + a.answer))
    memory.store(b)
    for _ in range(2):
        _, summary, left, request = await process(f, memory, PROBE, cortex=PrefrontalCortex())
        assert not left and not summary["emergent_ideas"] and not request.get("memory_evidence")
        assert b.answer not in json.dumps(request)
        assert {s.seed_id for s in f._seed_cache} == {a.seed_id, b.seed_id}
    assert [r["answer"] for r in checks.requests[0]["records"]] == ["DENY " + a.answer]
