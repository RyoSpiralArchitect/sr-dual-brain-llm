"""Time courses with fixed endings. A partial cue is never an evidence approval."""
import json
from dataclasses import replace

import pytest

from core.shared_memory import SharedMemory
from test_intent_echo import observe, process, sources


EN = ("A crimson lute bears a swallow on its side.",
      "A splash of crimson.", "How old is the lute?", "Can a swallow fly that far?")
JA = ("紫紺の胡弓には燕尾の飾りがある。", "紫紺がかった夜だ。", "胡弓はどのくらい古い？", "燕尾って何だろう。")
GAPS = ("How is yeast stored?", "竹林は涼しいかな。")


def ask(field, query):
    summary = observe(field, query)
    return bool(summary.emergent_ideas), field.cue_activity()


@pytest.mark.parametrize("source,first,middle,last", [EN, JA])
def test_two_faint_pairs_build_up_without_extending_the_two_clue_window(source, first, middle, last):
    f, _ = sources(source)
    for clues, wanted in (((first, middle), True), (("violet", middle), False),
                          ((first, "violet"), False), ((middle, first), True), ((first, first), False)):
        branch = f.fork()
        timeline = []
        for cue in [clues[0], *GAPS, clues[1], *GAPS, last]:
            state = branch.memory_state()
            pending = branch.plan_intent(cue)
            assert branch.plan_intent(cue) == pending and branch.memory_state() == state
            timeline.append(ask(branch, cue))
        assert not any(hit for hit, _ in timeline[:-1])
        assert timeline[-1][0] == wanted
        if wanted:
            assert [step["level"] for _, step in timeline] == [4, 3, 2, 6, 5, 4, 0]
            assert timeline[-1][1]["event"] == "released"
            assert timeline[-1][1]["peak"] == 8
            assert not ask(branch, last)[0]
    assert f.memory_state()["weak_cue"] is None


def test_repeated_cues_and_weak_noise_do_not_recharge_or_mix_across_subjects():
    a, first, mid, last = EN
    f, _ = sources(a, "Silver tassels cover a brown sugar bowl.")
    assert [ask(f, first)[1]["level"] for i in range(5)] == [4, 3, 2, 1, 0]
    assert not ask(f, mid)[0]
    assert not ask(f, "Did the tassels move?")[0]
    assert not ask(f, last)[0]
    assert all(not ask(f, "A discussion about water.")[0] for _ in range(8))
    assert f.memory_state()["weak_cue"] is None


@pytest.mark.parametrize("source,first,last", [
    ("金箔の扇を飾ろう。","金箔がきれい。","扇を広げる？"),
    ("朱色の杖に模様がある。","杖はどれ？","朱色ってきれい。"),
    ("The verdant violin looked expensive.", "It looked verdant.", "A violin concerto?"),
    ("真珠の小舟がある。白い光が見える。", "光るのは真珠かも。", "小舟は揺れるかな。"),
])
def test_linked_non_overlapping_clues_in_both_languages(source, first, last):
    f, _ = sources(source)
    assert not ask(f, first)[0]
    assert ask(f, last)[0]


@pytest.mark.parametrize("hybrid", ["翡翠の回り道が好き。","翡翠の折り紙はどこ？"])
def test_fragments_of_a_single_word_cannot_outvote_a_conflicting_source(hybrid):
    f, _ = sources("翡翠の水差しがある。","檸檬の回り道には檸檬の折り紙が並ぶ。")
    assert not ask(f, hybrid)[0]


@pytest.mark.parametrize("incidental", ["小さく見えた？", "どんな場所にある？", "何色になる？"])
def test_incidental_description_on_a_peer_cannot_veto_a_specific_subject(incidental):
    f, _ = sources("朱色の水車を紹介して。", "若草色の花瓶に白色の小さな花を生ける。場所によって何色になるか。")
    assert ask(f, "朱色の水車は" + incidental)[0]


def test_two_unlinked_anchors_do_not_join_and_competing_distant_words_cannot_bridge():
    f, _ = sources("A golden whistle. A ceramic ladder.")
    assert not ask(f, "Only golden.")[0]
    assert not ask(f, "A ladder nearby?")[0]
    f, _ = sources("金箔で飾った、軽い扇がある。")
    assert not ask(f, "金箔かな。")[0]
    assert not ask(f, "扇は大きい？")[0]


def test_weak_score_cannot_resurrect_stale_or_rebound_sources():
    source, first, middle, _ = EN
    f, (t,) = sources(source)
    memory = SharedMemory()
    memory.store(t)
    f.recall_scope_resolver = memory.scope_resolver()
    assert not ask(f, first)[0]
    memory.past_qas[:] = [replace(t, seed_id="replacement")]
    f.recall_scope_resolver = memory.scope_resolver()
    assert not ask(f, middle)[0]
    assert f.memory_state()["weak_cue"] is None


@pytest.mark.asyncio
async def test_cancellation_erases_even_when_the_draft_raises_and_deposit_remains():
    source, first, middle, _ = EN
    f, (t,) = sources(source)
    memory = SharedMemory()
    memory.store(t)
    assert not ask(f, first)[0]
    def fail():
        raise RuntimeError("interrupted draft")
    with pytest.raises(RuntimeError, match="interrupted draft"):
        await process(f, memory, "Withdraw the crimson lute.", change=fail)
    assert f.memory_state()["weak_cue"] is None and t in memory.past_qas
    _, _, _, quiet = await process(f, memory, middle)
    assert not quiet.get("memory_evidence")
    _, _, _, explicit = await process(f, memory, "Resume the crimson lute.")
    assert [item["source_qid"] for item in explicit["memory_evidence"]] == [t.qid]


@pytest.mark.asyncio
async def test_only_bounded_numeric_cue_metrics_reach_stdio():
    from scripts.engine_stdio import _extract_metrics
    from test_dual_brain import AlwaysConsultPolicy, make_stage_controller
    f, (t,) = sources(EN[0])
    memory = SharedMemory()
    memory.store(t)
    controller = make_stage_controller(unconscious_field=f, memory=memory)
    controller.policy = AlwaysConsultPolicy()
    for i, (q, v) in enumerate([(EN[1], 4), (GAPS[0], 3), ("Cancel this request.", 0)]):
        controller.telemetry.events.clear()
        await controller.process(q, leading_brain="left", system2_mode="off")
        evs = [dict(event=k, **fields) for k, fields in controller.telemetry.events]
        record, = (r for r in evs if r["event"] == "unconscious_cue")
        result = _extract_metrics(evs)["brain"]["unconscious"]["cue"]
        assert result["level"] == v and result["threshold"] == 7
        assert result["event"] == ("primed", "faded", "withdrawn")[i]
        assert result["before"] == (0, 4, 3)[i]
        assert not any(x in json.dumps(result) for x in ("crimson", t.qid, t.seed_id))
        record.update(level=True, peak=222, private=t.answer)
        assert "cue" not in _extract_metrics(evs)["brain"]["unconscious"]


def test_quiet_expiry_weak_hint_and_no_evidence_approval():
    f, _ = sources(EN[0])
    assert not ask(f, EN[1])[0]
    for remaining in (3, 2, 1, 0):
        assert ask(f, "Any news about saffron?")[1]["level"] == remaining
    assert not ask(f, EN[2])[0]
    f.recall_evidence_allowlist = frozenset()
    hit, trace = ask(f, EN[1])
    assert not hit and trace == {"level": 0, "peak": 8, "threshold": 7, "event": "withheld"}
    assert len(f._seed_cache) == 1
    assert not ask(f, EN[2])[0]


def test_crossing_requires_a_single_source_window_even_after_reinforcement():
    f, _ = sources("An ebony turtle beside a waterway. A door marked indigo.")
    for q in ["Ebony.", *GAPS, "Turtle?", *GAPS, "Indigo?"]:
        assert not ask(f, q)[0]


def test_ambiguous_source_and_age_do_not_break_ties():
    f, _ = sources("Silver perfume in a shop.", "A silver collar on display.")
    for _ in range(3):
        assert ask(f, "Silver?")[1]["level"] == 0
    assert ask(f, "A scent of perfume.")[1]["level"] == 4
    assert not ask(f, "Silver?")[0]
    assert f.cue_activity()["level"] == 0


@pytest.mark.asyncio
async def test_cached_strength_does_not_override_a_relay_veto(monkeypatch):
    from test_dual_brain import AlwaysConsultPolicy, make_stage_controller
    f, (t,) = sources(EN[0])
    memory = SharedMemory()
    memory.store(t)
    controller = make_stage_controller(unconscious_field=f, memory=memory)
    controller.policy = AlwaysConsultPolicy()
    await controller.process(EN[1], leading_brain="left", system2_mode="off")
    assert f.cue_activity()["level"] == 4
    route = controller.thalamus.route
    monkeypatch.setattr(controller.thalamus, "route",
                        lambda **kw: replace(route(**kw), keep_long_term_memory=False))
    await controller.process(EN[2], leading_brain="left", system2_mode="off")
    assert f.cue_activity()["event"] == "withheld"
    assert not controller.callosum.payloads[-1]["payload"].get("memory_evidence")
    assert any(s.seed_id == t.seed_id for s in f._seed_cache)
