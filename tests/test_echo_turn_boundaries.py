"""Controller boundaries outside the pre-seeded bilingual experiments."""
import asyncio
import json
from dataclasses import replace

import pytest
from core.intent_echo import parse_intent
from core.memory_answerability import AnswerabilityGate
from core.memory_retrieval import QuestionSemanticIndex
from core.memory_scope import ScopeCue
from core.prefrontal_cortex import PrefrontalCortex
from core.question_ownership import MAX_PAUSE_TURNS
from core.shared_memory import MemoryTrace, SharedMemory
from core.unconscious_field import UnconsciousField
from test_dual_brain import (
    AlwaysConsultPolicy,
    InstantDirectorModel,
    make_stage_controller,
)
from test_intent_echo import JA, A, Left, observe, process, sources
from test_memory_answerability import RecordingChecks
from test_memory_retrieval import SemanticBackend
from test_question_handoff import OTHER, OWN
from test_question_ownership import A as EVENT
from test_question_ownership import J, X, Z
from test_record_replay_intent import memory as replay_memory
from test_selective_echo import prepared

ASK = "Could you continue the cedar compass?"
DECLARATION = {"id": "north", "aliases": ["North"], "remember": False}


class Skip(InstantDirectorModel):
    async def advise(self, **kwargs):
        advice = await super().advise(**kwargs)
        return replace(advice, control={"consult": "skip"})


def session(field, memory, *, cortex=None, change=lambda: None):
    controller = make_stage_controller(left_model=Left(change), memory=memory,
                                       prefrontal_cortex=cortex, unconscious_field=field)
    controller.policy = AlwaysConsultPolicy()
    return controller


async def ask(controller, text, *, metadata=None, skip=False):
    """Observe the actual draft context and consult payload separately."""
    controller.director_model = Skip() if skip else None
    sent = controller.callosum.payloads
    before = len(sent)
    await controller.process(text, leading_brain="left", system2_mode="off", memory_context=metadata,
                             executive_observer_mode="director" if skip else None)
    assert len(sent) == before + (not skip)
    assert controller.memory.echo_restriction is None
    return controller.left_model.contexts[-1], {} if skip else sent[-1]["payload"]


@pytest.mark.asyncio
@pytest.mark.parametrize("record,query", [
    ("講堂の生徒は発表を控えています。", "講堂の生徒について教えてください。"),
    ("楽団の演奏者は練習を進めています。", "楽団の演奏者について教えてください。"),
])
async def test_real_intake_is_exclusive_on_write_and_eligible_once_later(record, query):
    memory = SharedMemory()
    field = UnconsciousField(intent_echo=True)
    c = session(field, memory)
    assert parse_intent(record).source_only
    left, first = await ask(c, record)
    assert not left and not first.get("memory_evidence")
    source, = memory.past_qas
    assert source.seed_id and not source.recalled_answer
    assert not (await ask(c, "What makes a comet bright?"))[1].get("memory_evidence")
    assert any(s.seed_id == source.seed_id and s.incubated and s.salient for s in field._seed_cache)
    left, request = await ask(c, query)
    assert not left
    evidence, = request["memory_evidence"]
    assert (evidence["source_qid"], evidence["answer"]) == (source.qid, source.answer)
    assert memory.past_qas[-1].recalled_answer
    assert not (await ask(c, query))[1].get("memory_evidence")


@pytest.mark.asyncio
@pytest.mark.parametrize("record,guest,mine,command", [
    (A, OTHER, OWN, ASK),
    (A, "Her question:", "My question:", "Continue the cedar compass."),
    (JA, "先方の質問です。", "私の質問です。", "琥珀の風鈴を続けて。"),
    (JA, "姉からの質問です。", "僕からの質問です。", "「琥珀の風鈴」を続けて。"),
])
@pytest.mark.parametrize("gap", [None, 0, 1, 5])
async def test_ownership_precedes_a_governed_target_and_its_repeat(record, guest, mine, command, gap):
    for preface in (guest, mine):
        field, (source,) = sources(record)
        checks = RecordingChecks()
        memory = SharedMemory(answerability_gate=AnswerabilityGate(checks))
        memory.store(source)
        c = session(field, memory)
        if gap is not None:
            for line in (preface, *(["Thanks!"] * gap)):
                left, request = await ask(c, line)
                assert not left and not request.get("memory_evidence")
        prompt = preface + " " + command if gap is None else command
        left, request = await ask(c, prompt)
        assert not left
        assert bool(request.get("memory_evidence")) == (preface == mine)
        if preface == guest:
            assert source.answer not in json.dumps(request)
            for repeat in (command, command.upper()):
                assert not (await ask(c, repeat))[1].get("memory_evidence")
            assert not checks.requests
            assert field._seed_cache[0].seed_id == source.seed_id
            _, request = await ask(c, mine + " " + command)
        assert request["memory_evidence"][0]["source_qid"] == source.qid
        assert not (await ask(c, command))[1].get("memory_evidence")


@pytest.mark.parametrize("lead,transfer,ref,bare,source", [
    (OWN, "My sister will take over.", "Back to the earlier question: " + X, X, EVENT),
    (OWN, "The coordinator has the floor.", "Back to that question, " + X, X, EVENT),
    ("僕からも一点。", "姉が代わります。", "さっきの問いに戻ると、" + Z, Z, J),
    ("僕からも一点。", "次は同僚に交代します。", "さっきの問いに戻ると、" + Z, Z, J),
])
def test_speaker_transfer_is_not_a_comment(lead, transfer, ref, bare, source):
    for last in (ref, bare):
        f, (t,) = sources(source)
        for q in (lead, transfer, "Thanks!", last, last):
            assert not observe(f, q).emergent_ideas
        assert f._seed_cache[0].seed_id == t.seed_id


def test_a_guest_request_spends_the_handoff_without_sharing_the_record():
    for imperative, followup in [
        ("Write a haiku about rivers.", "Compare Postgres and MySQL."),
        ("Summarize the previous minutes.", "Draw a bird."),
        ("川の俳句を書いて。", "水鳥の絵を描いて。"),
    ]:
        link = parse_intent(OTHER).next_question
        for line in [imperative, imperative.upper()]:
            result = parse_intent(line, previous=link)
            assert result.blocked
            link = result.next_question
        assert parse_intent(followup, previous=link).disposition == "neutral"


@pytest.mark.parametrize("text", [
    "Why is my container not starting?", "Why are the packages not loading?",
    "サーバーを止める方法は？", "水道の供給を止める手順は？",
])
@pytest.mark.asyncio
async def test_factual_question_about_a_negative_event_is_not_a_memory_command(text):
    assert parse_intent(text).disposition == "neutral"
    assert parse_intent(text, previous=parse_intent(OTHER).next_question).blocked
    m = SharedMemory()
    await ask(session(UnconsciousField(intent_echo=True), m), text)
    assert not m.past_qas[-1].recalled_answer


@pytest.mark.parametrize("text", [
    "Why is my request not starting?", "Why is the container not working? Cancel the request.",
    "Why is the container not working? Keep the compass.", "Why are we not continuing?",
    "この依頼を止める方法は？", "サーバーを止める方法は？前の案は撤回して。", "サーバーを止めて。",
])
def test_decision_or_mixed_command_does_not_take_a_factual_shortcut(text):
    assert parse_intent(text).blocked


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata,expected", [
    (DECLARATION, True), ({"id": "south", "aliases": ["South"], "remember": False}, False),
    (None, False),
])
async def test_declared_scope_is_a_filter_even_with_no_alias_in_the_text(metadata, expected):
    f, (t,) = sources(A)
    m = SharedMemory(conversation_context=True)
    m.store(replace(t, retrieval_scope="north", scope_aliases=("North",)))
    left, request = await ask(session(f, m), A, metadata=metadata)
    assert t.answer not in left
    assert bool(request.get("memory_evidence")) == expected
    assert bool(t.answer in json.dumps(request)) == expected
    if expected:
        assert request["memory_evidence"][0]["retrieval_scope"] == "north"
    assert not f.plan_intent(A).selected


@pytest.mark.asyncio
async def test_scope_and_support_rechecked_before_exposure():
    for deny in ("expire", "deny", "duplicate"):
        f, (t,) = sources(A)
        checks = RecordingChecks()
        m = SharedMemory(conversation_context=True, answerability_gate=AnswerabilityGate(checks))
        tr = replace(t, retrieval_scope="north", scope_aliases=("North",),
                     answer=("DENY " if deny == "deny" else "") + t.answer)
        m.store(tr)

        def mutate():
            if deny == "expire":
                m.past_qas[0] = replace(tr, valid_until=0)
            if deny == "duplicate":
                m.store(replace(tr, qid="duplicate"))

        left, request = await ask(session(f, m, change=mutate), A, metadata=DECLARATION)
        assert checks.requests
        assert not request.get("memory_evidence")
        assert t.answer not in left + json.dumps(request)
        assert f._seed_cache[0].seed_id == t.seed_id


@pytest.mark.asyncio
@pytest.mark.parametrize("cmd", [ASK, A])
async def test_director_skip_preserves_the_original_for_a_future_consult(cmd):
    f, (source,) = sources(A)
    m = SharedMemory()
    m.store(source)
    c = session(f, m)
    age = f._seed_cache[0].exposures
    left, _ = await ask(c, cmd, skip=True)
    assert not left
    assert [s.seed_id for s in f._seed_cache] == [source.seed_id]
    assert f._seed_cache[0].exposures == age + 1
    _, request = await ask(c, cmd)
    assert request["memory_evidence"][0]["source_qid"] == source.qid
    assert not (await ask(c, cmd))[1].get("memory_evidence")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["plain", "expired", "scoped", "duplicate", "seed", "derived",
                                  "missing", "replaced", "check_required", "truncated"])
async def test_recent_context_requires_an_ordinary_identical_live_record(kind):
    f = UnconsciousField(intent_echo=True)
    m = SharedMemory(answerability_gate=AnswerabilityGate(RecordingChecks()) if kind == "check_required" else None)
    cortex = PrefrontalCortex()
    question = "What is a sourdough starter?"
    answer = "A flour culture." + (" bread" * 250 if kind == "truncated" else "")
    source = MemoryTrace(question=question, answer=answer, qid="starter")
    cortex.remember_working_memory(question=question, answer=answer, qid=source.qid)
    adjustments = dict(expired=dict(valid_until=0), scoped=dict(retrieval_scope="north", scope_aliases=("North",)),
                       seed=dict(seed_id="seed"), derived=dict(recalled_answer=True),
                       replaced=dict(answer="New content."))
    if kind != "missing":
        m.store(replace(source, **adjustments.get(kind, {})))
    if kind == "duplicate":
        m.store(source)
    left, _ = await ask(session(f, m, cortex=cortex), "Why does it rise?")
    assert ("A flour culture." in left) == (kind == "plain")


def test_failed_turn_cannot_carry_an_association_to_the_next_question():
    f, _ = sources(A)
    observe(f, "I can smell cedar.")
    assert f.cue_activity()["level"] > 0
    with pytest.raises(RuntimeError):
        with f.question_turn(scoped=False):
            raise RuntimeError("no response")
    assert not observe(f, "Which way is the compass pointing?").emergent_ideas


@pytest.mark.parametrize("lead,aside,command,source", [
    (OTHER, "Okay. ", ASK, A),
    (OTHER, "She said “Hi.” ", ASK, A),
    ("Her question:", "Thanks! ", "Keep “the cedar compass”.", A),
    ("My sister will take over.", "Thanks! ", ASK, A),
    ("先生の質問です。", "はい！", "琥珀の風鈴を続けて。", JA),
    ("姉が代わります。", "うん。", "琥珀の風鈴を続けて。", JA),
])
def test_an_interposed_aside_cannot_erase_the_owner_of_a_directive(lead, aside, command, source):
    f, (t,) = sources(source)
    for text in (lead + " " + aside + command, command):
        assert not observe(f, text).emergent_ideas
    assert f._seed_cache[0].seed_id == t.seed_id


@pytest.mark.parametrize("text", [
    "The director will take over the company.", "交代で運転した。", "次は昼食です。",
    "I'm worried robots will take over.", "この猫がかわいい理由は？", "石油に代わる燃料は何ですか？",
    "I passed it to the teacher.", "He took over.", "監督が交代しました。", "バスが交代した。",
    "I handed this to my colleague.", "今朝、チームが交代しました。",
])
def test_an_unrelated_activity_does_not_assign_the_floor(text):
    intent = parse_intent(text)
    assert intent.disposition == "neutral" and intent.next_question is None


@pytest.mark.asyncio
@pytest.mark.parametrize("record,guest,mine,greeting,aside,command", [
    (A, OTHER, OWN, "Hello.", "She said “Hi.”", ASK),
    (A, OTHER, OWN, "Hi, thanks!", "Maybe.", ASK),
    (A, OTHER, OWN, "Good morning!", "I'm not sure.", "Keep the cedar compass."),
    (JA, "先方の質問です。", "私の質問です。", "こんにちは。", "講堂の生徒は発表を控えています。", "琥珀の風鈴を続けて。"),
    (JA, "彼女からの質問です。", "僕の質問です。", "ありがとう！", "彼が「どうも」と言った。", "琥珀の風鈴を再開。"),
])
async def test_guest_veto_survives_greetings_and_intervening_nonrequests(record, guest, mine, greeting, aside, command):
    for history in ([greeting + " " + guest + " " + command], [guest, aside, command],
                    [greeting + " " + guest, aside, "👍", command]):
        f, (t,) = sources(record)
        checks = RecordingChecks()
        m = SharedMemory(answerability_gate=AnswerabilityGate(checks))
        m.store(t)
        c = session(f, m)
        for line in [*history, command]:
            left, request = await ask(c, line)
            assert not request.get("memory_evidence") and t.answer not in left + json.dumps(request)
        assert not checks.requests
        _, request = await ask(c, greeting + " " + mine + " " + command)
        assert request["memory_evidence"][0]["source_qid"] == t.qid


@pytest.mark.asyncio
@pytest.mark.parametrize("record,guest,command,lead,pause", [
    (A, "My colleague asked:", "Continue the cedar compass.", "The sky is clear. ", "Thanks! "),
    (A, "Her question:", "Could you continue the cedar compass?", OWN, ""),
    (A, OTHER, A, "Hello. ", ""),
    (JA, "次は姉の番です。", "琥珀の風鈴を続けて。", "僕の質問です。", "うん。"),
    (JA, "兄が電話を代わるよ。", "琥珀の風鈴を続けて。", "おはよう！", ""),
    ("楽団の演奏者は練習を進めています。", "先方の質問です。", "楽団の演奏者について教えてください。", "", "ありがとう！"),
    ("講堂の生徒は発表を控えています。", "先方の質問です。", "講堂の生徒をもう一度取り上げてください。", "", ""),
])
async def test_guest_floor_blocks_both_directives_and_ordinary_lexical_fallback(record, guest, command, lead, pause):
    for parts in ([lead + guest + " " + pause + command], [lead + guest, pause + command],
                  [lead + guest + " " + pause, command]):
        f, (t,) = sources(record)
        m = SharedMemory()
        m.store(t)
        c = session(f, m)
        for line in [*parts, command]:
            left, request = await ask(c, line)
            assert not request.get("memory_evidence") and t.answer not in left + json.dumps(request)
        assert any(seed.seed_id == t.seed_id for seed in f._seed_cache)


@pytest.mark.asyncio
@pytest.mark.parametrize("record,guest,aside,command", [
    (A, OTHER, "She is not ready yet.", ASK),
    (A, "It's her turn.", "She's not sure yet.", ASK),
    (A, "Sorry, my sister will take over.", "I am not sure.", ASK),
    (A, "Excuse me, I handed the phone to my colleague.", "She hasn't arrived.", ASK),
    (A, "My sister took over the call.", "The microphone is not working.", ASK),
    (JA, "先方の質問です。", "姉はまだ戻っていません。", "琥珀の風鈴を続けて。"),
    (JA, "姉の質問です。", "まだ迷っています。", "琥珀の風鈴を続けて。"),
    (JA, "すみません、姉に代わります。", "少し待ってね。", "琥珀の風鈴を続けて。"),
    (JA, "お母さんに代わります。", "母が戻っていない。", "琥珀の風鈴を続けて。"),
    (JA, "叔父に電話を代わりました。", "叔父は戻ってきません。", "琥珀の風鈴を続けて。"),
])
async def test_guest_floor_survives_a_status_update_before_any_request(record, guest, aside, command):
    for parts in ([guest], [guest, aside], [guest + " " + aside], ["👍", guest, aside, "👍"]):
        f, (t,) = sources(record)
        m = SharedMemory()
        m.store(t)
        c = session(f, m)
        for line in [*parts, command, command]:
            left, request = await ask(c, line)
            assert not request.get("memory_evidence") and t.answer not in left + json.dumps(request)
        assert any(seed.seed_id == t.seed_id for seed in f._seed_cache)


@pytest.mark.asyncio
async def test_selective_skip_does_not_create_a_competing_copy():
    f, source = prepared(question=A)
    m = SharedMemory()
    m.store(source)
    c = session(f, m)
    await ask(c, A, skip=True)
    assert [s.seed_id for s in f._seed_cache] == [source.seed_id]
    _, request = await ask(c, A)
    assert request["memory_evidence"][0]["source_qid"] == source.qid


@pytest.mark.asyncio
async def test_restoring_a_record_cannot_mint_an_unused_seed_permission():
    # A persisted seed id alone cannot distinguish a spent handoff from
    # one not yet used. Whole-record replay has its own support check.
    m = replay_memory()
    source = replace(m.past_qas[0], seed_id="previous-session")
    m.restore_committed_traces([source])
    f = UnconsciousField(intent_echo=True)
    c = session(f, m)
    left, first = await ask(c, source.question)
    assert source.answer not in left + json.dumps(first)
    left, second = await ask(c, "Repeat Project Rowan recorded answer verbatim.")
    assert source.answer in left and not second.get("memory_evidence")
    assert all(s.seed_id != source.seed_id for s in f._seed_cache)


@pytest.mark.asyncio
@pytest.mark.parametrize("guest,text", [
    (OTHER, "Why is my container not starting?"),
    ("A question from the pilot.", "Why are the packages not loading?"),
    ("先方の質問です。", "サーバーを止める方法は？"),
])
async def test_guest_factual_repeat_cannot_bypass_an_early_exit(guest, text):
    for parts in ([guest, text], [guest + " " + text], [guest + " 👍! " + text]):
        f, (source,) = sources(text)
        m = SharedMemory()
        m.store(source)
        c = session(f, m)
        for line in [*parts, text, text]:
            left, request = await ask(c, line)
            assert source.answer not in left + json.dumps(request)
            assert not request.get("memory_evidence")
        assert any(seed.seed_id == source.seed_id for seed in f._seed_cache)


@pytest.mark.asyncio
@pytest.mark.parametrize("guest,text,aside", [
    (OTHER, "Why is my container not starting?", "Thanks!"),
    ("A question from the pilot.", "What happened to the cedar compass?", "Good morning!"),
    ("先方の質問です。", "サーバーを止める方法は？", "ありがとう！"),
])
async def test_guest_repeat_ignores_only_complete_social_surroundings(guest, text, aside):
    for parts in ([guest, aside + " " + text], [guest, text + " 👍"],
                  [guest + " " + text + " 👍"], [guest, aside + " " + text + " 👍"]):
        f, (source,) = sources(text)
        m = SharedMemory()
        m.store(source)
        c = session(f, m)
        for line in [*parts, text, text + " 👍", text]:
            left, request = await ask(c, line)
            assert source.answer not in left + json.dumps(request)
            assert not request.get("memory_evidence")
        assert any(seed.seed_id == source.seed_id for seed in f._seed_cache)


@pytest.mark.asyncio
@pytest.mark.parametrize("source,guest,question,aside", [
    (EVENT, OTHER, X, "Thanks!"),
    (J, "彼女からも一点。", Z, "ありがとう。"),
])
@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("pause", [False, True])
async def test_cancelled_turn_preserves_only_the_preexisting_veto(source, guest, question, aside, expired, pause):
    f, (t,) = sources(source)
    f._seed_cache[0].intensity = 0.6
    checks = RecordingChecks()
    m = SharedMemory(answerability_gate=AnswerabilityGate(checks))
    m.store(t)
    await process(f, m, guest)
    if expired:
        for _ in range(MAX_PAUSE_TURNS + 1):
            observe(f, aside)
    before = f._question_link
    assert before and before.personal is (None if expired else False)

    def cancel():
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await process(f, m, aside if pause else question, change=cancel)
    assert m.echo_restriction is None and f._question_link == before
    for _ in range(2):
        _, _, left, request = await process(f, m, question)
        assert not request.get("memory_evidence") and t.answer not in left + json.dumps(request)
    assert not checks.requests
    assert any(seed.seed_id == t.seed_id for seed in f._seed_cache)


@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_guest_veto_is_transactional_even_after_the_field_has_advanced(scoped, failure):
    f, _ = sources(EVENT)
    observe(f, OTHER)
    prior = f._question_link
    if failure:
        with pytest.raises(TimeoutError):
            with f.question_turn(scoped=scoped):
                observe(f, OWN)
                raise TimeoutError
    else:
        with f.question_turn(scoped=scoped):
            pass
    assert f._question_link == prior and not f.plan_intent(X).selected
    assert not observe(f, X).emergent_ideas
    repeated = f._question_link
    assert repeated.repeat is not None
    with pytest.raises(RuntimeError):
        with f.question_turn(scoped=scoped):
            observe(f, "How are clouds formed?")
            raise RuntimeError
    assert f._question_link == repeated and not f.plan_intent(X).selected
    assert observe(f, OWN + " " + X).emergent_ideas


@pytest.mark.parametrize("command", ["Thanks! Forget it?", "Thanks! Drop the cedar compass.",
                                     "ありがとう！前の依頼を取り下げて。"])
def test_a_social_prefix_cannot_override_a_withdrawal(command):
    assert parse_intent(command, previous=parse_intent(OTHER).next_question).disposition == "withdraw"


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata,eligible", [
    (DECLARATION, True), (None, False), (dict(DECLARATION, id="south", aliases=["South"]), False),
])
async def test_declared_scope_applies_to_the_prepared_semantic_comparison(metadata, eligible):
    f, (source,) = sources(A)
    backend = SemanticBackend()
    m = SharedMemory(conversation_context=True, semantic_index=QuestionSemanticIndex(backend))
    m.store(replace(source, retrieval_scope="north", scope_aliases=("North",)))
    left, request = await ask(session(f, m), A, metadata=metadata)
    assert source.answer not in left
    assert bool(request.get("memory_evidence")) == eligible
    if eligible:
        assert request["memory_evidence"][0]["source_qid"] == source.qid
        assert backend.calls == [[A]]
    assert bool(f._seed_cache) != eligible


@pytest.mark.asyncio
async def test_declared_identity_cannot_replace_the_embedding_or_override_a_conflict():
    f, (source,) = sources(A)
    index = QuestionSemanticIndex(SemanticBackend())
    m = SharedMemory(conversation_context=True, semantic_index=index)
    m.store(replace(source, retrieval_scope="north", scope_aliases=("North",)))
    m.store(replace(source, qid="other", seed_id=None, retrieval_scope="south", scope_aliases=("South",)))
    m.scope_resolver()
    declared = ScopeCue(frozenset({"north"}), False, A)
    await index.prepare([A, "How should I log errors?"])
    args = {"source_scope": "north", "query_scope": declared}
    assert index.similarity(A, A, source_scope="north") == -1.
    assert index.similarity(A, A, **args) == 1.
    assert index.similarity("How should I log errors?", A, **args) == 0.
    assert index.similarity("South " + A, A, **args) == -1.
    assert index.similarity(A, A, source_scope="north", query_scope=replace(declared, ambiguous=True)) == -1.
    assert index.threshold_for(A, A, **args) == index.scope_min_similarity
    assert index.threshold_for(A, A, source_scope="north") == index.min_similarity


@pytest.mark.asyncio
@pytest.mark.parametrize("selective", [False, True])
@pytest.mark.parametrize("status", ["partial", "empty", "no_time"])
async def test_no_attempted_critic_request_keeps_the_seed(monkeypatch, selective, status):
    if selective:
        f, source = prepared(question=A)
    else:
        f, (source,) = sources(A)
    m = SharedMemory()
    m.store(source)
    c = session(f, m)
    age = f._seed_cache[0].exposures
    with monkeypatch.context() as patch:
        patch.setenv("DUALBRAIN_CRITIC_COMPLETION_AWARE", "1")
        patch.setattr(c, "_ordinary_candidate_status", lambda draft: "complete" if status == "no_time" else status)
        if status == "no_time":
            patch.setattr("core.dual_brain.remaining_turn_ms", lambda: 7000)
        await c.process(A, leading_brain="left", system2_mode="on")
    assert not c.callosum.payloads
    assert any(e == "critic_review_route" and not d["review_requested"] for e, d in c.telemetry.events)
    assert [s.seed_id for s in f._seed_cache] == [source.seed_id]
    assert not any(e == "unconscious_seed_routed" for e, _ in c.telemetry.events)
    assert f._seed_cache[0].exposures == age + 1
    assert (await ask(c, A))[1]["memory_evidence"][0]["source_qid"] == source.qid
    assert not (await ask(c, A))[1].get("memory_evidence")


@pytest.mark.asyncio
@pytest.mark.parametrize("revision,expire", [
    ("partial", None), ("complete", None), ("complete", "expired"), ("complete", "superseded"),
    ("complete", "replaced"), ("complete", "reset"),
])
@pytest.mark.parametrize("selective", [False, True])
async def test_rpc_charges_only_the_first_verified_dispatch(tmp_path, monkeypatch, revision, expire, selective):
    from test_completion_replanning import pilot, run_turn

    if selective:
        f, source = prepared(question=A)
    else:
        f, (source,) = sources(A)
    create = pilot.make_session
    requests = []

    async def with_history(*args, **kwargs):
        engine, clients = await create(*args, **kwargs)
        engine.unconscious = engine.controller.unconscious_field = f
        # Isolate completion receipts from the optional support provider.
        engine.memory.answerability_gate = None
        engine.memory.semantic_index = None
        engine.memory.store(source)
        consult = engine.callosum.ask_detail
        integrate = engine.left.integrate_info_async

        async def watch(payload, *args, **kwargs):
            requests.append(dict(payload))
            return await consult(payload, *args, **kwargs)

        async def revise(*args, **kwargs):
            assert f._seed_cache[0].seed_id == source.seed_id
            result = await integrate(*args, **kwargs)
            if expire == "expired":
                engine.memory.past_qas[0] = replace(source, valid_until=0)
            elif expire == "superseded":
                engine.memory.past_qas[0] = replace(source, evidence_status="superseded")
            elif expire == "replaced":
                # Even copied identifiers and identical answer text cannot
                # stand in for the originally approved object.
                engine.memory.past_qas[0] = replace(source)
            elif expire == "reset":
                engine.memory.restore_committed_traces([])
            return result

        engine.callosum.ask_detail = watch
        engine.left.integrate_info_async = revise
        return engine, clients

    monkeypatch.setattr(pilot, "make_session", with_history)
    result, provider, _ = await run_turn(tmp_path, A, "A cedar compass.", initial="partial",
                                         revision=revision, candidate_aware=True)
    assert result["ok"]
    reviewed = revision == "complete"
    assert [r for r, _ in provider.inputs] == ["draft", "integration"] + ["critic"] * reviewed
    assert [r["round"] for r in requests] == [2] * reviewed
    if reviewed and not expire:
        assert requests[0]["memory_evidence"][0]["source_qid"] == source.qid
    else:
        assert source.answer not in json.dumps(requests) and source.seed_id not in json.dumps(requests)
        assert source.answer not in json.dumps([body for role, body in provider.inputs if role == "critic"])
    assert any(s.seed_id == source.seed_id for s in f._seed_cache) == (not reviewed or bool(expire))
    routes = [e["event"] for e in result["result"]["telemetry"] if e["event"] == "unconscious_seed_routed"]
    assert len(routes) == int(reviewed and not expire)
    metrics = result["result"]["metrics"]["brain"]["unconscious"]
    sent = reviewed and not expire
    assert metrics["evidence_dispatch"] == ("requested" if sent else "withheld")
    if not selective:
        assert bool(metrics["intent"]["emerged_via"]) is sent
        assert source.seed_id not in json.dumps(metrics["intent"])


@pytest.mark.asyncio
@pytest.mark.parametrize("selective", [False, True])
@pytest.mark.parametrize("earlier_scope", [None, "south", "replan-scope"])
async def test_primary_intake_cannot_copy_a_previous_answer(tmp_path, monkeypatch, selective, earlier_scope):
    from test_completion_replanning import pilot, run_turn

    if selective:
        f, source = prepared(question=A)
    else:
        f, (source,) = sources(A)
    if earlier_scope:
        alias = "South" if earlier_scope == "south" else "Replan scope"
        source = replace(source, retrieval_scope=earlier_scope, scope_aliases=(alias,))
    create = pilot.make_session
    requests, records = [], []

    async def with_history(*args, **kwargs):
        engine, clients = await create(*args, **kwargs)
        engine.unconscious = engine.controller.unconscious_field = f
        engine.memory.answerability_gate = None
        engine.memory.semantic_index = None
        assert engine.memory.conversation_context
        engine.memory.store(source)
        consult, close = engine.callosum.ask_detail, engine.close

        async def watch(payload, *args, **kwargs):
            requests.append(dict(payload))
            return await consult(payload, *args, **kwargs)

        async def inspect_storage():
            records.extend(engine.memory.past_qas)
            await close()

        engine.callosum.ask_detail = watch
        engine.close = inspect_storage
        return engine, clients

    monkeypatch.setattr(pilot, "make_session", with_history)
    result, provider, _ = await run_turn(tmp_path, A, "A new cedar compass.", initial="complete",
                                         primary=True, system2="off")
    assert result["ok"] and requests
    assert source.answer not in json.dumps(provider.inputs)
    assert not any(r.get("memory_evidence") or r.get("unconscious_seed_ids") for r in requests)
    assert source.answer not in json.dumps(requests)
    assert any(s.seed_id == source.seed_id for s in f._seed_cache)
    fresh, = [r for r in records if r.qid == "replan"]
    assert fresh.retrieval_scope == "replan-scope" and not fresh.recalled_answer
    assert fresh.seed_id and fresh.seed_id != source.seed_id


@pytest.mark.asyncio
@pytest.mark.parametrize("selective", [False, True])
@pytest.mark.parametrize("scope,eligible", [("north", True), ("south", False), (None, False)])
async def test_declared_scope_governs_distinct_low_overlap_comparisons(selective, scope, eligible):
    if selective:
        f, source = prepared(question=A)
    else:
        f, (source,) = sources(A)
    backend = SemanticBackend()
    index = QuestionSemanticIndex(backend)
    m = SharedMemory(conversation_context=True, semantic_index=index)
    m.store(replace(source, retrieval_scope="north", scope_aliases=("North",)))
    query = "Please revisit the cedar compass."
    # Distinct texts with identical prepared embeddings. Verify that
    # suppressing the query identity actually loses the global comparison.
    c = session(f, m)
    _, request = await ask(c, query, metadata=dict(DECLARATION, id=scope, aliases=[scope.title()]) if scope else None)
    if eligible:
        assert len(backend.calls) == 1 and set(backend.calls[0]) == {A, query}
        assert index.similarity(query, A, source_scope="north") == -1.
    assert bool(request.get("memory_evidence")) is eligible
    assert any(s.seed_id == source.seed_id for s in f._seed_cache) is not eligible
    assert f.declared_scope is None and m.echo_restriction is None
    assert m.selective_echo_sources is None


@pytest.mark.asyncio
async def test_declared_semantic_match_is_required_even_before_the_field_is_consulted():
    # This pair has no shared terms. Ordinary retrieval needs a scoped
    # semantic match, even though no seed has emerged yet.
    question, query = "How should I log errors?", "障害の記録はどう残す？"
    backend = SemanticBackend()
    index = QuestionSemanticIndex(backend)
    m = SharedMemory(conversation_context=True, semantic_index=index)
    trace = MemoryTrace(question, "Write a report.", qid="first", seed_id="seed",
                        retrieval_scope="north", scope_aliases=("North",))
    m.store(trace)
    m.begin_turn(query, "second", DECLARATION)
    m.restrict_echo(exclusive=True, selected=("seed", "first"))
    assert not m.retrieve_related_traces(query)
    await m.prepare_retrieval(query)
    assert len(backend.calls) == 1 and set(backend.calls[0]) == {question, query}
    assert index.similarity(query, question, source_scope="north") == -1.
    assert m.retrieve_related_traces(query) == [trace]
    assert m.evidence_for_seeds(["seed"], question=query)[0]["source_qid"] == "first"


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [False, True])
async def test_accumulated_cue_ages_without_spending_when_no_critic_receives_it(monkeypatch, sent):
    from scripts.engine_stdio import _extract_metrics
    from test_cue_dynamics import EN

    record, first, middle, _ = EN
    f, (source,) = sources(record)
    m = SharedMemory()
    m.store(source)
    assert not observe(f, first).emergent_ideas
    assert f.cue_activity()["level"] == 4
    c = session(f, m)
    with monkeypatch.context() as patch:
        patch.setenv("DUALBRAIN_CRITIC_COMPLETION_AWARE", "1")
        patch.setattr(c, "_ordinary_candidate_status", lambda draft: "complete" if sent else "partial")
        await c.process(middle, leading_brain="left", system2_mode="on")
    events = [dict(event=k, **values) for k, values in c.telemetry.events]
    assert any(r["payload"].get("memory_evidence") for r in c.callosum.payloads) == sent
    metrics = _extract_metrics(events)["brain"]["unconscious"]
    assert metrics["cue"]["event"] == ("released" if sent else "withheld")
    assert metrics["cue"]["level"] == f.cue_activity()["level"] == (0 if sent else 3)
    assert metrics["intent"]["emerged_via"] == (["question_accumulated"] if sent else [])
    assert metrics["evidence_dispatch"] == ("requested" if sent else "withheld")
    assert not any(part in json.dumps(metrics["cue"]) for part in (source.qid, source.seed_id, source.answer))
    # A missing dispatch cannot earn extra strength or consume the clue.
    assert bool((await ask(c, middle))[1].get("memory_evidence")) != sent
    assert not (await ask(c, middle))[1].get("memory_evidence")


def test_selective_fallback_cannot_restore_an_expired_copy_from_the_old_context():
    _, original = prepared(question=A)
    m = SharedMemory()
    m.store(original)
    m.selective_echo_sources = (original,)
    packet = dict(unconscious_seed_ids=[original.seed_id], unconscious_hints=["test"],
                  memory_evidence=m.evidence_for_seeds([original.seed_id], question=A))
    refresh = PrefrontalCortex.refresh_record_replay_context
    old = refresh(m, A, "draft context", request=packet)
    assert original.answer in old
    m.past_qas[0] = replace(original, valid_until=0)
    assert refresh(m, A, old, request=packet) == ""
    assert packet == {"context": ""}
    # A fallback can receive the old local variable after the request
    # itself has already been stripped by a previous stage.
    assert refresh(m, A, old, request=packet) == ""
    assert refresh(m, A, old, request=dict(packet)) == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [2048, 2049])
async def test_selective_complete_packet_limit_cannot_spend_or_displace_context(size):
    f, row = prepared(question=A)
    source = replace(row, answer="G" * size)
    m = SharedMemory(conversation_context=True)
    m.store(source)
    m.store(MemoryTrace(A, "Unrelated ordinary context.", qid="plain"))
    c = session(f, m)
    left, request = await ask(c, A)
    assert "Unrelated ordinary context." in left and "Unrelated ordinary context." in request["context"]
    allowed = size == 2048
    assert (source.answer in left) == allowed
    assert bool(request.get("memory_evidence")) == allowed
    assert bool(request.get("unconscious_seed_ids")) == allowed
    assert (source.answer in request["context"]) == allowed
    assert any(s.seed_id == row.seed_id for s in f._seed_cache) != allowed
    assert m.selective_echo_sources is None
    if not allowed:
        m.past_qas[0] = replace(source, answer="Now fits.")
        _, next_request = await ask(c, A)
        assert next_request["memory_evidence"][0]["answer"] == "Now fits."


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["seed", "qid", "unseeded"])
@pytest.mark.parametrize("reverse", [False, True])
async def test_selective_ambiguous_identity_never_enters_a_draft(kind, reverse):
    f, row = prepared(question=A)
    other = replace(row, qid="other" if kind == "seed" else row.qid,
                    seed_id={"seed": row.seed_id, "qid": "other", "unseeded": None}[kind],
                    answer="Conflicting provenance.")
    m = SharedMemory(conversation_context=True)
    for record in ([other, row] if reverse else [row, other]):
        m.store(record)
    m.store(MemoryTrace(A, "Unrelated ordinary context.", qid="plain"))
    c = session(f, m)
    left, request = await ask(c, A)
    for text in [left, request["context"]]:
        assert row.answer not in text and other.answer not in text
        assert "Unrelated ordinary context." in text
    assert not request.get("memory_evidence") and not request.get("unconscious_seed_ids")
    assert any(s.seed_id == row.seed_id for s in f._seed_cache)
    m.past_qas.remove(other)
    _, retry = await ask(c, A)
    assert retry["memory_evidence"][0]["answer"] == row.answer
