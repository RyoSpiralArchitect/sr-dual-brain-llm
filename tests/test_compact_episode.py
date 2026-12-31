"""Short questions can be grounded without opening a general retrieval route."""
from dataclasses import replace
from types import SimpleNamespace
import json

import pytest

from core.memory_answerability import AnswerabilityGate
from core.prefrontal_cortex import PrefrontalCortex
from core.shared_memory import SharedMemory
from test_dual_brain import make_stage_controller
from test_intent_echo import observe, process, sources
from test_memory_answerability import RecordingChecks


A, B = "交渉を記録する？", "記録を交渉する？"
Q = "交渉を記録した？"


def prepared(gate=None):
    f, rows = sources(A, B)
    memory = SharedMemory(answerability_gate=gate)
    for row in rows:
        memory.store(row)
    return f, rows, memory


@pytest.mark.asyncio
async def test_grounded_short_question_is_exclusive_after_draft_and_only_for_this_turn():
    f, rows, memory = prepared()
    pfc = PrefrontalCortex()
    assert pfc.is_trivial_chat_turn(Q) and not pfc.should_include_long_term_memory(Q)
    assert f.plan_intent(Q).compact_question
    for q, row in zip((Q, "記録を交渉した？"), rows, strict=True):
        _, _, left, request = await process(f, memory, q, cortex=pfc)
        assert not left and memory.echo_restriction is None
        assert request["memory_evidence"][0]["answer"] == row.answer
        _, _, _, request = await process(f, memory, q, cortex=pfc)
        assert not request.get("memory_evidence")


@pytest.mark.asyncio
async def test_expiry_during_a_short_turn_still_denies_the_selected_record():
    f, _, memory = prepared()

    def expire():
        memory.past_qas[0] = replace(memory.past_qas[0], valid_until=0)

    _, summary, left, request = await process(f, memory, Q, cortex=PrefrontalCortex(), change=expire)
    assert not left and not summary["emergent_ideas"]
    assert not request.get("memory_evidence")


@pytest.mark.asyncio
async def test_compact_selection_does_not_override_an_answerability_denial():
    checker = RecordingChecks()
    f, (a, b), memory = prepared(AnswerabilityGate(checker))
    memory.past_qas[0] = replace(a, answer="DENY " + a.answer)
    _, summary, left, request = await process(f, memory, Q, cortex=PrefrontalCortex())
    assert [r["answer"] for r in checker.requests[0]["records"]] == ["DENY " + a.answer]
    assert not summary["emergent_ideas"] and not left
    assert a.answer not in json.dumps(request) and b.answer not in json.dumps(request)
    assert {s.seed_id for s in f._seed_cache} == {a.seed_id, b.seed_id}
    for _ in range(2):
        _, _, _, request = await process(f, memory, Q, cortex=PrefrontalCortex())
        assert not request.get("memory_evidence")
        assert {s.seed_id for s in f._seed_cache} == {a.seed_id, b.seed_id}


def test_a_compact_episode_requires_a_resident_identity_and_respects_both_policy_drops():
    f, (a, _), memory = prepared()
    c = make_stage_controller(memory=memory, unconscious_field=f, prefrontal_cortex=PrefrontalCortex())
    for selected, control in ((None, False), ((a.seed_id, "missing"), False), ((a.seed_id, a.qid), True)):
        memory.restrict_echo(exclusive=True, selected=selected, compact_question=True, control=control)
        assert not c._allow_recalled_evidence(Q, None, None)
    memory.restrict_echo(exclusive=True, selected=(a.seed_id, a.qid), compact_question=True)
    assert c._allow_recalled_evidence(Q, None, None)
    assert not c._compact_episode(supported=True)
    assert not c._allow_recalled_evidence(Q, SimpleNamespace(keep_long_term_memory=False), None)
    assert not c._allow_recalled_evidence(Q, None, {"memory": {"long_term": "drop"}})


@pytest.mark.parametrize("text", ["そっちは？", "交渉？", "交渉と記録は？", "交渉を記録", "記録を交渉したのか迷ってる。",
                                  "交渉の記録は撤回。", "「交渉を記録した？」", "https://example.com", "Hi?"])
def test_fragments_and_instructions_receive_no_special_handling(text):
    f, _, _ = prepared()
    assert not f.plan_intent(text).compact_question


def test_compact_flag_needs_evidence_beyond_the_short_question_shape():
    f, _ = sources("学校の広場に水仙が咲いた。")
    assert not f.plan_intent("水仙は香る？").compact_question
    assert not observe(f, "広場は広い？").emergent_ideas
    assert f.plan_intent("水仙は香る？").compact_question
    assert not f.plan_intent("水仙？").compact_question
    f._seed_cache[0].exposures = 0
    assert not f.plan_intent("水仙は香る？").compact_question
