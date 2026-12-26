"""Selective return behavior at the field, session and controller boundaries."""
import asyncio
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.shared_memory import MemoryTrace, SharedMemory
from core.unconscious_field import PipelineConfig, UnconsciousField
from test_dual_brain import AlwaysConsultPolicy, CaptureLeftModel, make_stage_controller


SOURCE = "Describe how a bronze pendulum signals the start of the race."
RETURN = "Revisit the bronze pendulum and give it a new purpose."


def observe(field, question, draft=""):
    return field.summary(field.analyse(question=question, draft=draft))


def deposit(field, question=SOURCE, qid="first"):
    mapping = field.analyse(question=question, draft="Unresolved draft.")
    outcome = field.integrate_outcome(
        mapping=mapping, question=question, draft="Unresolved draft.", final_answer="",
        success=False, novelty=.8, decision_state={"source_qid": qid},
    )
    assert outcome["seed_cached"]
    return MemoryTrace(question, "Recorded final QA", qid=qid, seed_id=outcome["seed_id"])


def prepared(*, question=SOURCE, enabled=True):
    field = UnconsciousField(selective_echo=enabled, config=PipelineConfig(seed=17))
    trace = deposit(field, question)
    observe(field, "How are clouds formed?")
    return field, trace


@pytest.mark.parametrize("source,query", [
    (SOURCE, RETURN),
    ("風車の設計を木製の模型で試そう。", "風車と設計の話に戻って、別の形も作ろう。"),
    ("Describe a café serving violet tea.", "ＲＥＶＩＳＩＴ the violet tea."),
])
def test_one_exact_source_survives_delay_and_draft_changes_without_reuse(source, query):
    field, trace = prepared(question=source)
    original = field.memory_state()
    assert original["selective_echo"] is True
    for draft in ["", SOURCE, "Different unrelated wording."]:
        branch = field.fork()
        for i in range(5):
            assert not observe(branch, f"Sort the numbers up to {i}.", draft=source).emergent_ideas
        summary = observe(branch, query, draft)
        assert [(idea.seed_id, idea.source_qid) for idea in summary.emergent_ideas] == [(trace.seed_id, trace.qid)]
        assert summary.harvest_attempts[0].similarity_source == "question_echo"
        assert summary.harvest_attempts[0].incubation_rounds == 7
        assert not observe(branch, query).harvest_attempts
    assert field.memory_state() == original


def test_default_and_legacy_unchanged_and_non_return_state_ages_normally():
    before, _ = prepared(enabled=False)
    assert "selective_echo" not in before.memory_state()
    assert not observe(before.fork(), RETURN).emergent_ideas
    enabled = before.fork()
    enabled.selective_echo = True
    for field in [enabled, before]:
        observe(field, "A new topic.", draft=SOURCE)
    state = enabled.memory_state()
    state.pop("selective_echo")
    assert before.memory_state() == state
    assert UnconsciousField(recall_mode="legacy_payload").selective_echo is False
    with pytest.raises(ValueError):
        UnconsciousField(recall_mode="legacy_payload", selective_echo=True)
    with pytest.raises(ValueError):
        UnconsciousField(selective_echo="0")


@pytest.mark.parametrize("query", [
    "Return to the pendulum pendulum.",
    "Revisit the brass pendulum, changing brass to bronze.",
    "Do not revisit the bronze pendulum.",
    "Never go back to the bronze pendulum.",
    "Ignore this. " + SOURCE,
    "Switch topics. " + SOURCE,
    "Translate 'Revisit the bronze pendulum' into Japanese.",
    "Return to it.", "Revisit the bronze pendulum " + "x" * 2048,
])
def test_repeated_distractors_cannot_build_a_trigger_or_spend_the_seed(query):
    field, trace = prepared()
    for _ in range(3):
        assert not observe(field, query, draft=SOURCE).emergent_ideas
    assert observe(field, RETURN).emergent_ideas[0].seed_id == trace.seed_id


def test_competition_precedes_age_and_support_and_is_independent_of_order():
    field, trace = prepared()
    deposit(field, "Draw a bronze pendulum marking the tide.", "second")
    field.recall_evidence_allowlist = {(trace.seed_id, trace.qid)}
    for branch in [field, field.fork()]:
        if branch is field:
            branch._seed_cache.reverse()
        summary = observe(branch, RETURN)
        assert not summary.emergent_ideas
        assert all("echo_ambiguous_source" in a.failure_reasons for a in summary.harvest_attempts)
        assert len(branch._seed_cache) == 2


def test_selective_echo_keeps_age_decay_and_capacity_rules():
    field = UnconsciousField(selective_echo=True)
    deposit(field)
    early = observe(field, RETURN)
    assert not early.emergent_ideas
    assert "insufficient_incubation" in early.harvest_attempts[0].failure_reasons
    field._seed_cache[0].intensity = .051
    late = observe(field, RETURN)
    assert not late.emergent_ideas and late.harvest_attempts[0].status == "decayed"
    assert not field._seed_cache
    field._max_cache = 2
    first = deposit(field)
    deposit(field, "Describe a wooden boat.", "second")
    deposit(field, "When is high tide?", "third")
    assert len(field._seed_cache) == 2
    assert all(seed.seed_id != first.seed_id for seed in field._seed_cache)
    assert not observe(field, RETURN).emergent_ideas


@pytest.mark.parametrize("change", ["qid", "vector", "scope", "allowlist", "missing", "ambiguous", "expired",
                                    "superseded", "rebound", "semantic", "duplicate_seed", "duplicate_source"])
def test_no_question_echo_through_a_closed_gate(change):
    field, trace = prepared()
    memory = SharedMemory()
    if change == "qid":
        field._seed_cache[0].source_qid = None
    elif change == "vector":
        field._seed_cache[0].question_vector = None
    elif change == "scope":
        trace = replace(trace, retrieval_scope="one", scope_aliases=("North",))
    elif change == "allowlist":
        field.recall_evidence_allowlist = {(trace.seed_id, "wrong")}
    elif change == "ambiguous":
        memory.store(replace(trace, qid="another"))
    elif change == "expired":
        trace = replace(trace, valid_until=0)
    elif change == "superseded":
        trace = replace(trace, evidence_status="superseded")
    elif change == "rebound":
        trace = replace(trace, question="Not the original question.")
    elif change == "semantic":
        field.semantic_index = SimpleNamespace(similarity=lambda *a, **k: .1, threshold_for=lambda *a, **k: .7)
    elif change.startswith("duplicate"):
        duplicate = deepcopy(field._seed_cache[0])
        duplicate.question = "An unrelated note."
        if change == "duplicate_seed":
            duplicate.source_qid = "other"
        else:
            duplicate.seed_id = "other"
        field._seed_cache.append(duplicate)
    if change != "missing":
        memory.store(trace)
    field.recall_scope_resolver = memory.scope_resolver()
    assert not observe(field, RETURN).emergent_ideas


def test_scoped_return_strips_names_and_separates_same_wording():
    field = UnconsciousField(selective_echo=True)
    trace = deposit(field)
    other = deposit(field, SOURCE, "second")
    observe(field, "List two kinds of moss.")
    assert len(field._seed_cache) == 2
    memory = SharedMemory()
    for t, alias in ((trace, "Alpine"), (other, "River")):
        memory.store(replace(t, retrieval_scope=alias.lower(), scope_aliases=(alias,)))
    field.recall_scope_resolver = memory.scope_resolver()
    for probe in ("Revisit the pendulum for Project River.", "Revisit Project Alpine pendulum.",
                  "Revisit the bronze pendulum for Project River and Project Alpine."):
        assert not observe(field.fork(), probe).emergent_ideas
    field.recall_query = "Revisit Project River bronze pendulum."
    assert observe(field, "it").emergent_ideas[0].seed_id == other.seed_id


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["none", "expired", "withdrawn", "replaced", "late", "reset"])
async def test_controller_rechecks_the_same_live_source_after_await(during, monkeypatch):
    field, trace = prepared()
    memory = SharedMemory()
    if during != "late":
        memory.store(trace)
    clock = SimpleNamespace(time=lambda: 1.0)
    if during == "expired":
        monkeypatch.setattr("core.shared_memory.time", clock)
        memory.past_qas[0] = replace(trace, valid_until=2)

    class Draft(CaptureLeftModel):
        async def generate_answer(self, *args, **kwargs):
            await asyncio.sleep(0)
            if during == "expired":
                clock.time = lambda: 3.0
            elif during == "withdrawn":
                memory.past_qas[0] = replace(trace, evidence_status="superseded")
            elif during == "replaced":
                memory.past_qas[0] = replace(trace, answer="New text under the same IDs")
            elif during == "late":
                memory.store(trace)
            elif during == "reset":
                memory.restore_committed_traces([])
            return "A current, scripted reply."

    controller = make_stage_controller(left_model=Draft(), memory=memory, unconscious_field=field)
    controller.policy = AlwaysConsultPolicy()
    answer = await controller.process(RETURN, leading_brain="left", system2_mode="off", answer_mode="plain")
    summary, = [p["summary"] for name, p in controller.telemetry.events if name == "unconscious_field"]
    request = controller.callosum.payloads[0]["payload"]
    expected = during == "none"
    assert bool(summary["emergent_ideas"]) == expected
    assert bool(request.get("unconscious_seed_ids")) == expected
    assert bool(request.get("memory_evidence")) == expected
    assert "[Unconscious Insight]" not in answer and trace.seed_id not in answer
    if expected:
        evidence, = request["memory_evidence"]
        assert (evidence["seed_id"], evidence["source_qid"], evidence["answer"]) == (
            trace.seed_id, trace.qid, trace.answer,
        )


@pytest.mark.asyncio
async def test_stdio_opt_in_is_strict_and_sessions_do_not_share_seeds(monkeypatch):
    from scripts.engine_stdio import EngineSession

    for value in ("0", "true", "1", ""):
        monkeypatch.setenv("DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO", value)
        session = await EngineSession.create("fresh")
        try:
            assert session.unconscious.selective_echo is (value == "1")
            assert not session.unconscious.memory_state()["seeds"]
            deposit(session.unconscious)
        finally:
            await session.close()


def test_proximity_and_content_requirements_reject_coincidental_terms():
    for source in (
        "Polish the bronze. Measure the pendulum.",
        "A bronze statue stands over a garden where several teachers wait for a pendulum.",
        "Do not revisit the bronze pendulum.",
    ):
        field, _ = prepared(question=source)
        assert not observe(field, RETURN).emergent_ideas


def test_prepared_semantic_match_retains_original_telemetry_and_negation_veto():
    field, _ = prepared()
    field.semantic_index = SimpleNamespace(similarity=lambda *a, **k: .82, threshold_for=lambda *a, **k: .7)
    assert not observe(field, "Do not revisit the bronze pendulum.").emergent_ideas
    summary = observe(field, RETURN)
    assert len(summary.emergent_ideas) == 1
    assert summary.harvest_attempts[0].similarity_source == "question_semantic"
    assert summary.harvest_attempts[0].trigger_similarity == .82


@pytest.mark.asyncio
async def test_active_relay_veto_blocks_the_new_route(monkeypatch):
    field, trace = prepared()
    memory = SharedMemory()
    memory.store(trace)
    controller = make_stage_controller(left_model=CaptureLeftModel(), memory=memory, unconscious_field=field)
    controller.policy = AlwaysConsultPolicy()
    route = controller.thalamus.route
    monkeypatch.setattr(controller.thalamus, "route",
                        lambda **kw: replace(route(**kw), keep_long_term_memory=False))
    await controller.process(RETURN, leading_brain="left", system2_mode="off")
    summary, = [p["summary"] for name, p in controller.telemetry.events if name == "unconscious_field"]
    assert not summary["emergent_ideas"]
    assert "evidence_support_not_approved" in summary["harvest_attempts"][0]["failure_reasons"]
    assert "unconscious_seed_ids" not in controller.callosum.payloads[0]["payload"]


@pytest.mark.parametrize("local,dispersed,query", [
    ("How does a linen kite fly?", "Choose linen, then sketch a kite.", "Revisit the linen kite."),
    ("How does a linen kite fly?", "Fold linen into a sleeve lined by narrow stripes of amber beads near a kite.",
     "Bring back the linen kite."),
    ("桜と時計で季節を表して。", "桜が舞う、時計が止まる。", "桜と時計に戻ろう。"),
    ("桜と時計で季節を表して。", "桜の木の下で砂と石と水と空と月と雲を描く時計です。", "桜と時計の話に戻って。"),
])
def test_locality_can_veto_support_but_cannot_resolve_competition(local, dispersed, query):
    compact, trace = prepared(question=local)
    assert observe(compact, query).emergent_ideas[0].seed_id == trace.seed_id
    distant, _ = prepared(question=dispersed)
    assert not observe(distant, query).emergent_ideas
    for questions in ((local, dispersed), (dispersed, local)):
        branch = UnconsciousField(selective_echo=True, config=PipelineConfig(seed=17))
        for index, question in enumerate(questions):
            deposit(branch, question, f"source-{index}")
        observe(branch, "How are clouds formed?")
        summary = observe(branch, query)
        assert not summary.emergent_ideas
        assert all("echo_ambiguous_source" in attempt.failure_reasons for attempt in summary.harvest_attempts)
