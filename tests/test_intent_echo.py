"""Intent binding, quiet incubation and source containment through the actual controller."""
import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from core.intent_echo import parse_intent
from core.memory_answerability import AnswerabilityGate
from core.prefrontal_cortex import PrefrontalCortex
from core.right_worker import _respond
from core.shared_memory import SharedMemory
from core.unconscious_field import UnconsciousField
from test_dual_brain import AlwaysConsultPolicy, CaptureLeftModel, make_stage_controller
from test_memory_answerability import RecordingChecks
from test_record_replay_intent import memory as replay_memory
from test_selective_echo import deposit, observe


A = "Sketch a cedar compass on a table."
B = "Draw a marble compass inside a tower."
JA = "琥珀の風鈴を飾って。"
JB = "青磁の風鈴を作って。"


def sources(*questions):
    field = UnconsciousField(intent_echo=True)
    records = tuple(replace(deposit(field, q, f"source-{i}"), answer=f"prior-answer-{i}")
                    for i, q in enumerate(questions))
    observe(field, "How are clouds formed?")
    return field, records


@pytest.mark.parametrize("source,keep,cancel", [
    (A, "Keep this request. Cancel the alternative.", "Cancel this request. Keep the alternative."),
    (A, "Drop the other plan but continue the current plan.", "Drop the current plan but continue the other plan."),
    (A, "Don't cancel this request.", "Don't continue this request."),
    (A, "The original request is active.", "The original request is withdrawn."),
    (JA, "この依頼は、継続。別の案は、撤回。", "この依頼は、撤回。別の案は、継続。"),
    (JA, "別案を取り下げ、元の案を続けて。", "元の案を取り下げ、別案を続けて。"),
    (JA, "この依頼は撤回しないで。", "この依頼は継続しないで。"),
])
def test_role_and_polarity_survive_order_and_length(source, keep, cancel):
    long = source * 20
    field, records = sources(long)
    for before in (True, False):
        for command, expected in ((keep, True), (cancel, False)):
            query = f"{command} {long}" if before else f"{long} {command}"
            intent = parse_intent(query)
            assert intent.current == ("continue" if expected else "withdraw")
            branch = field.fork()
            summary = observe(branch, query, draft=source)
            assert bool(summary.emergent_ideas) == expected
            if expected:
                assert summary.emergent_ideas[0].seed_id == records[0].seed_id
                assert not observe(branch, query).harvest_attempts
            else:
                assert summary.harvest_attempts[0].origin == ""
                assert observe(branch, source * 20).emergent_ideas


@pytest.mark.parametrize("a,b,probe,selected", [
    (A, B, "Keep the cedar compass. Cancel the marble compass.", 0),
    (A, B, "Drop the marble compass and resume the cedar compass.", 0),
    (A, B, "Cancel the cedar compass, but keep the marble compass.", 1),
    (A, B, "Don't continue the marble compass. Don't cancel the cedar compass.", 0),
    (A, B, 'Keep “the cedar compass” and cancel “the marble compass”.', 0),
    (A, B, f"Current request: {A} Alternative: {B} Cancel this request. Keep the alternative.", 1),
    (JA, JB, "琥珀の風鈴を撤回し、青磁の風鈴を続けよう。", 1),
    (JA, JB, "青磁の風鈴の話に戻って、琥珀の風鈴は中止。", 1),
    (JA, JB, "琥珀の風鈴を再開、青磁の風鈴は取り消して。", 0),
    (JA, JB, "「琥珀の風鈴」を継続し、「青磁の風鈴」は撤回。", 0),
    (JA, JB, f"別案：{JB}元の依頼：{JA}別案は継続。元の依頼を撤回。", 1),
])
def test_each_action_is_bound_only_to_its_target(a, b, probe, selected):
    field, records = sources(a, b)
    for order in (False, True):
        branch = field.fork()
        if order:
            branch._seed_cache.reverse()
        summary = observe(branch, probe, draft=records[1 - selected].question)
        assert [x.seed_id for x in summary.emergent_ideas] == [records[selected].seed_id]
        assert [x.seed_id for x in branch._seed_cache] == [records[1 - selected].seed_id]
        assert not observe(branch, probe).emergent_ideas


@pytest.mark.parametrize("query", [
    "Keep this request. Drop this request. " + A,
    "Drop the cedar compass. Keep the cedar compass.",
    "Continue the compass. " + A,
    "Keep the cedar compass and the marble compass.",
    "Withdraw this request. Keep the cedar compass. " + A,
    "Continue the silver compass, then change silver to cedar.",
    "Set this aside. " + A,
    "Don't bring this back. " + A,
    "Should we continue the cedar compass?",
    "Translate ‘Continue the cedar compass’ into French.",
    "An example: \"Keep this request.\" " + A,
    "新しい話題です。" + JA,
    "琥珀の風鈴には戻らず、新しいレシピを考えて。",
    "琥珀の風鈴に戻るのはやめて。",
    "「この依頼は継続」はあくまで引用。" + JA,
    "琥珀の風鈴の話に戻るか迷っている。",
    "別の案を続けて。" + JA,
    "この依頼を続けて。この依頼は撤回します。" + JA,
    "A different topic. " + A * 100,
])
def test_nonrequests_and_ambiguity_cannot_trigger_or_consume(query):
    field, _ = sources(A, JA)
    for _ in range(2):
        assert not observe(field, query, draft=A + JA).emergent_ideas
    assert len(field._seed_cache) == 2


@pytest.mark.parametrize("query", [
    "The phrase “Cancel this request” was an example. Keep this request. " + A,
    "「この依頼は撤回」は単なる引用。この依頼を続けて。" + JA,
])
def test_quoted_action_never_overrides_an_actual_directive(query):
    field, _ = sources(A, JA)
    assert len(observe(field, query).emergent_ideas) == 1


@pytest.mark.parametrize("source,query", [
    (A, "Why does the cedar compass point east?"),
    (JA, "あの琥珀の風鈴はどんな音だった？"),
])
def test_spontaneous_association_is_local_question_only_and_one_shot(source, query):
    field, _ = sources(source)
    for _ in range(5):
        assert not observe(field, "A discussion about lunar eclipses.", draft=source).emergent_ideas
    summary = observe(field, query)
    assert summary.harvest_attempts[0].similarity_source == "question_association"
    assert summary.emergent_ideas[0].incubation_rounds == 7
    assert not observe(field, query).emergent_ideas


@pytest.mark.parametrize("source,first,second", [(A, "The scent of cedar.", "Which way does the compass point?"),
                                               (JA, "琥珀の色が気になる。", "風鈴の音を聞きたい。")])
def test_two_independent_cues_can_accumulate_briefly_without_draft_cues(source, first, second):
    field, _ = sources(source)
    assert not observe(field, first, draft=second).emergent_ideas
    assert field.memory_state()["weak_cue"]["remaining"] == 2
    for intervening, wanted in (([], True), (["Clouds."], True), (["Clouds.", "Rain."], False),
                                ([first, first], False), (["Cancel this request."], False)):
        branch = field.fork()
        for question in intervening:
            assert not observe(branch, question).emergent_ideas
        summary = observe(branch, second)
        assert bool(summary.emergent_ideas) == wanted
        if wanted:
            assert summary.harvest_attempts[0].similarity_source == "question_accumulated"
            assert branch.memory_state()["weak_cue"] is None
            assert not observe(branch, second).emergent_ideas
    assert field.memory_state()["weak_cue"]["remaining"] == 2


def test_repetition_dispersed_terms_and_competing_sources_do_not_supply_two_cues():
    field, _ = sources(A, B)
    assert not observe(field, "Compass " * 120).emergent_ideas
    assert field.memory_state()["weak_cue"] is None
    assert not observe(field, "Cedar shingles. A compass needle.").emergent_ideas
    field, records = sources(A, "Show cedar. Explain the compass.")
    field.recall_evidence_allowlist = {(records[0].seed_id, records[0].qid)}
    for probe in ("Revisit the cedar compass.", "Why is the cedar compass spinning?"):
        summary = observe(field.fork(), probe)
        assert all("echo_ambiguous_source" in a.failure_reasons for a in summary.harvest_attempts)


def test_scope_is_neither_a_cue_nor_a_bridge_between_turns():
    field, (source,) = sources(A)
    memory = SharedMemory()
    memory.store(replace(source, retrieval_scope="one", scope_aliases=("North",)))
    field.recall_scope_resolver = memory.scope_resolver()
    for q in ["North cedar", "Project South compass", "North compass"]:
        assert not observe(field, q).emergent_ideas
    assert observe(field, "North cedar compass").emergent_ideas


def test_no_implicit_or_direct_rescue_of_a_negative_semantic_result():
    field, _ = sources(A)
    called = []
    field.semantic_index = SimpleNamespace(
        similarity=lambda q, *args, **kwargs: called.append(q) or .1, threshold_for=lambda *a, **k: .8)
    for query in ("Cancel this request. " + A, A, "Why is the cedar compass turning?"):
        assert not observe(field, query).emergent_ideas
    assert called == [A, "Why is the cedar compass turning?"]


class Left(CaptureLeftModel):
    def __init__(self, change=lambda: None):
        super().__init__()
        self.contexts, self.change = [], change

    async def generate_answer(self, question, context, **kwargs):
        self.contexts.append(context)
        await asyncio.sleep(0)
        self.change()
        return "Current scripted reply."


async def process(field, memory, query, *, change=lambda: None, cortex=None):
    left = Left(change)
    controller = make_stage_controller(left_model=left, memory=memory, unconscious_field=field,
                                       prefrontal_cortex=cortex)
    controller.policy = AlwaysConsultPolicy()
    answer = await controller.process(query, leading_brain="left", system2_mode="off")
    assert memory.echo_restriction is None
    assert "prior-answer" not in answer and "[Unconscious Insight]" not in answer
    events = controller.telemetry.events
    intent, = [payload for name, payload in events if name == "unconscious_intent"]
    summary, = [payload["summary"] for name, payload in events if name == "unconscious_field"]
    return intent, summary, left.contexts[0], controller.callosum.payloads[0]["payload"]


@pytest.mark.asyncio
async def test_withdrawal_precedes_read_and_preparation_and_preserves_a_later_return(monkeypatch):
    field, (record,) = sources(A)
    memory = SharedMemory(answerability_gate=AnswerabilityGate(RecordingChecks()))
    memory.store(record)
    cortex = PrefrontalCortex()
    cortex.remember_working_memory(question=A, answer=record.answer, qid=record.qid)
    def unexpected(*args, **kwargs):
        pytest.fail("A withdrawn request attempted retrieval")
    with monkeypatch.context() as patch:
        for method in ("retrieve_related", "retrieve_related_traces", "get_context", "evidence_for_seeds",
                       "retrieve_schema_related", "prepare_retrieval", "answerability_candidates"):
            patch.setattr(memory, method, unexpected)
        patch.setattr(cortex, "working_memory_context", unexpected)
        intent, summary, context, request = await process(field, memory, "Withdraw this request. " + A, cortex=cortex)
    assert intent["current"] == "withdraw"
    assert not summary["emergent_ideas"] and not context and "unconscious_hints" not in request
    assert record.answer not in json.dumps(request) and not memory.answerability_gate.backend.requests
    assert memory.past_qas[0] is record
    _, _, _, request = await process(field, memory, "Continue this request. " + A, cortex=cortex)
    assert request["memory_evidence"][0]["answer"] == record.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("deny", [False, True])
async def test_controller_prepares_only_the_selected_source_and_never_uses_ordinary_replay(deny):
    field, (a, b) = sources(A, B)
    checks = RecordingChecks()
    memory = SharedMemory(answerability_gate=AnswerabilityGate(checks))
    if deny:
        a = replace(a, answer="DENY " + a.answer)
    memory.store(a)
    memory.store(b)
    query = "Keep the cedar compass and cancel the marble compass."
    intent, summary, context, request = await process(field, memory, query)
    assert intent["named"] and intent["excluded"] == 1
    assert not context and b.answer not in json.dumps(request)
    assert [r["answer"] for r in checks.requests[0]["records"]] == [a.answer]
    assert bool(summary["emergent_ideas"]) == bool(request.get("memory_evidence")) == (not deny)
    if deny:
        assert "unconscious_hints" not in request and a.answer not in json.dumps(request)
    else:
        assert request["unconscious_seed_ids"] == [a.seed_id]
        assert request["memory_evidence"][0]["answer"] == a.answer
        _, _, context, request = await process(field, memory, query)
        assert not context and "memory_evidence" not in request and a.answer not in json.dumps(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["expired", "superseded", "replaced", "reset", "duplicate"])
async def test_source_has_to_survive_from_before_draft_through_release(change):
    field, (trace,) = sources(A)
    memory = SharedMemory()
    memory.store(trace)
    def mutate():
        if change == "reset":
            memory.restore_committed_traces([])
        elif change == "duplicate":
            memory.store(replace(trace, qid="duplicate"))
        else:
            fields = {"expired": {"valid_until": 0}, "superseded": {"evidence_status": "superseded"},
                      "replaced": {"answer": "Replacement"}}[change]
            memory.past_qas[0] = replace(trace, **fields)
    _, summary, context, request = await process(field, memory, "Continue the cedar compass.", change=mutate)
    assert not context and not summary["emergent_ideas"]
    assert trace.answer not in json.dumps(request)
    assert not {"unconscious_seed_ids", "unconscious_hints", "memory_evidence"} & request.keys()


@pytest.mark.asyncio
async def test_worker_drops_already_rendered_stale_evidence_after_admission():
    field, (trace,) = sources(A)
    memory = SharedMemory()
    memory.store(trace)
    _, _, _, request = await process(field, memory, A)
    assert trace.answer in request["context"]
    memory.restrict_echo(exclusive=True, selected=(trace.seed_id, trace.qid))
    memory.past_qas[0] = replace(trace, valid_until=0)
    class Right:
        async def deepen(self, *args, **kwargs):
            assert kwargs["context"] == ""
            return {"notes_sum": "Done."}
    await _respond(request, memory, Right())


@pytest.mark.asyncio
async def test_explicit_whole_record_replay_retains_its_separate_approval():
    field = UnconsciousField(intent_echo=True)
    memory = replay_memory()
    _, _, context, request = await process(field, memory, "Repeat Project Rowan recorded answer verbatim.")
    assert "Retention is 8 days." in context
    assert "memory_evidence" not in request and "unconscious_hints" not in request


@pytest.mark.asyncio
async def test_strict_opt_in_is_independent_and_session_local(monkeypatch):
    from scripts.engine_stdio import EngineSession
    assert "intent_echo" not in UnconsciousField().memory_state()
    with pytest.raises(ValueError):
        UnconsciousField(intent_echo="1")
    with pytest.raises(ValueError):
        UnconsciousField(recall_mode="legacy_payload", intent_echo=True)
    for setting in ("true", "1", "0"):
        monkeypatch.setenv("DUALBRAIN_UNCONSCIOUS_INTENT_ECHO", setting)
        session = await EngineSession.create("fresh")
        try:
            assert session.unconscious.intent_echo is (setting == "1")
            assert not session.unconscious.memory_state()["seeds"]
            deposit(session.unconscious, A)
        finally:
            await session.close()


@pytest.mark.asyncio
async def test_quiet_controller_rounds_release_only_after_two_cues_and_never_repeat_the_qa():
    field, (trace,) = sources(A)
    memory = SharedMemory()
    memory.store(trace)
    first, second = "I can smell cedar.", "Which way is the compass pointing?"
    _, summary, context, request = await process(field, memory, first)
    assert not summary["emergent_ideas"] and trace.answer not in context + json.dumps(request)
    _, summary, context, request = await process(field, memory, second)
    assert not context
    assert summary["harvest_attempts"][0]["similarity_source"] == "question_accumulated"
    assert request["memory_evidence"][0]["answer"] == trace.answer
    _, _, context, request = await process(field, memory, second)
    assert trace.answer not in context + json.dumps(request)
    assert memory.past_qas[0] is trace


@pytest.mark.asyncio
async def test_relay_veto_and_insufficient_incubation_cannot_be_bypassed(monkeypatch):
    field = UnconsciousField(intent_echo=True)
    trace = deposit(field, A)
    checks = RecordingChecks()
    memory = SharedMemory(answerability_gate=AnswerabilityGate(checks))
    memory.store(trace)
    _, summary, context, request = await process(field, memory, "Continue this request. " + A)
    assert not checks.requests and not context
    assert "insufficient_incubation" in summary["harvest_attempts"][0]["failure_reasons"]
    assert "unconscious_hints" not in request
    controller = make_stage_controller(left_model=Left(), memory=memory, unconscious_field=field)
    controller.policy = AlwaysConsultPolicy()
    route = controller.thalamus.route
    monkeypatch.setattr(controller.thalamus, "route",
                        lambda **kw: replace(route(**kw), keep_long_term_memory=False))
    await controller.process(A, leading_brain="left", system2_mode="off")
    request = controller.callosum.payloads[0]["payload"]
    assert "memory_evidence" not in request and "unconscious_hints" not in request
    assert field._seed_cache[0].seed_id == trace.seed_id


@pytest.mark.asyncio
async def test_directive_restriction_expires_on_error_and_ordinary_unseeded_qa_still_works():
    field, (source,) = sources(A)
    memory = SharedMemory()
    memory.store(source)
    plain = replace(source, question="How to repair a zip fastener?", answer="Check the slider.",
                    seed_id=None, qid="plain", question_tokens=(), tags=())
    memory.store(plain)
    with pytest.raises(RuntimeError, match="draft failed"):
        def fail():
            raise RuntimeError("draft failed")
        await process(field, memory, "Cancel this request. " + A, change=fail)
    assert memory.echo_restriction is None
    _, _, context, _ = await process(field, memory, plain.question)
    assert plain.answer in context and source.answer not in context


@pytest.mark.parametrize("repeat", [
    "Describe a walnut canoe beside the train platform.",
    "Continue this request. Describe a walnut canoe beside the train platform.",
    "Did someone wait on that train platform?",
    "Go back to the train platform.",
])
@pytest.mark.parametrize("bound", [False, True])
def test_spent_seed_cannot_promote_a_peer_on_shared_words_alone(repeat, bound):
    first = "Describe a walnut canoe beside the train platform."
    second = "A scarlet kite flies above the train platform."
    field, records = sources(first, second)
    if bound:
        memory = SharedMemory()
        for t in records:
            memory.store(t)
        field.recall_scope_resolver = memory.scope_resolver()
    assert observe(field, first).emergent_ideas[0].seed_id == records[0].seed_id
    before = field.memory_state()
    assert "walnut" not in str(before["shared_cues"]) and "train" not in str(before["shared_cues"])
    fork = field.fork()
    for _ in range(2):
        probe = observe(fork, repeat)
        assert not probe.emergent_ideas
        assert "intent_shared_with_consumed" in probe.harvest_attempts[0].failure_reasons
    explicit = observe(fork, "Bring back the scarlet kite.")
    assert [i.seed_id for i in explicit.emergent_ideas] == [records[1].seed_id]
    assert fork.memory_state()["shared_cues"] == []
    assert before == field.memory_state()


@pytest.mark.parametrize("text", [
    "切符を忘れた旅人の短編を書いて。", "小屋で忘れ物を見つける物語を描いて。",
    "帰り道で鍵を落とした配達員が、忘れた時間を思い出す。", "町に戻った画家の一日を説明して。",
])
def test_japanese_narration_does_not_issue_a_command(text):
    assert parse_intent(text).disposition == "neutral"


@pytest.mark.parametrize("query", ["この案は忘れて。", "依頼を忘れてください。", "砂浜の太鼓を忘れよう。"])
def test_a_direct_request_to_forget_still_blocks_memory(query):
    assert parse_intent(query).disposition == "withdraw"


@pytest.mark.parametrize("source,first,last,wanted", [
    ("霧の風車の影で踊る。", "霧がかかってたね。", "風車は何色？", True),
    ("霧が晴れたら風車を回そう。", "霧がかかってたね。", "風車は何色？", False),
    ("霧の山を歩こう。", "霧がかかってたね。", "山はどこ？", False),
    ("霧の風車の影で踊る。", "霧がかかってたね。", "霧は深い？", False),
    ("A willow fountain. Children play with chalk.", "The willow seemed old.", "Is the fountain near chalk?", True),
    ("A willow tree. Children play with chalk.", "The willow seemed old.", "Is the fountain near chalk?", False),
])
def test_only_linked_terms_complete_a_weak_association(source, first, last, wanted):
    field, _ = sources(source)
    assert not observe(field, first).emergent_ideas
    summary = observe(field, last)
    assert bool(summary.emergent_ideas) == wanted
    if wanted:
        assert summary.harvest_attempts[0].similarity_source == "question_accumulated"


def test_stdio_metrics_disclose_only_intent_and_emergence_categories():
    from scripts.engine_stdio import _extract_metrics

    record = {"event": "unconscious_field", "summary": {"harvest_attempts": [
        {"emerged": True, "similarity_source": "question_accumulated", "origin": "private text"},
        {"emerged": False, "similarity_source": "question_intent"},
        {"emerged": True, "similarity_source": "private text"},
    ]}}
    assert "intent" not in _extract_metrics([record])["brain"]["unconscious"]
    intent = {"event": "unconscious_intent", "disposition": "neutral", "current": "private text",
              "alternative": None, "named": False, "content": "private text"}
    result = _extract_metrics([intent, record])["brain"]["unconscious"]["intent"]
    assert result == {"disposition": "neutral", "current": None, "alternative": None, "named": False,
                      "emerged_via": ["question_accumulated"]}
    blocked = dict(intent, disposition="withdraw", current="withdraw", alternative="continue")
    assert _extract_metrics([blocked])["brain"]["unconscious"]["intent"] == {
        "disposition": "withdraw", "named": False, "current": "withdraw",
        "alternative": "continue", "emerged_via": []}
