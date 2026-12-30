"""Counterbalanced word uses and independent gates for a pending episode."""
from dataclasses import replace
import json

import pytest

from core.associative_echo import _key, SharedCues
from core.hippocampal_roles import word_use
from core.prefrontal_cortex import PrefrontalCortex
from test_cue_dynamics import ask
from test_intent_echo import sources


FEE = ("The rope bridge requires a harness.", "Rope?", "Bridge?",
       "How can I charge a tablet?", "Is there a charge for the harness?")
VERB = ("The farm uses a filter for vinegar.", "Farm?", "Vinegar?",
        "How long is a city block?", "Would the filter block dust?")
JA = ("温室の苗木には噴霧器を使う。", "温室の中は？", "苗木は高い？",
      "整備は何時まで？", "噴霧器を整備できる？")
JA_NOUN = ("温室の苗木には噴霧器を使う。", "温室の中は？", "苗木は高い？",
           "市道を整備したの？", "噴霧器の整備はいつ？")


def primed(case=FEE, reverse=False, extra=()):
    source, first, second, rival, _ = case
    records = (source, rival, *extra)
    f, rows = sources(*records[::(-1 if reverse else 1)])
    for question, strength in ((first, 4), ("Weather?", 3), ("Breakfast?", 2), (second, 6), ("Summer?", 5)):
        hit, step = ask(f, question)
        assert not hit and step["level"] == strength
    return f, rows[::(-1 if reverse else 1)]


@pytest.mark.parametrize("case", [FEE, VERB, JA, JA_NOUN])
@pytest.mark.parametrize("reverse", [True, False])
def test_role_difference_is_negative_evidence_only_and_keeps_other_episode(case, reverse):
    f, (main, other) = primed(case, reverse)
    snapshot = f.memory_state()
    proposal = f.plan_intent(case[-1])
    assert proposal == f.plan_intent(case[-1]) and snapshot == f.memory_state()
    assert proposal.selected == (main.seed_id, main.qid)
    assert proposal.route == "question_accumulated" and proposal.peak == 9
    assert ask(f, case[-1])[0]
    assert not ask(f, case[-1])[0]
    assert f.plan_intent(case[3]).selected == (other.seed_id, other.qid)
    assert ask(f, case[3])[0]
    assert not ask(f, case[3])[0]
    assert "harness" not in json.dumps(f.cue_activity())


@pytest.mark.parametrize("query", [
    "Harness or charge?", "Harness charge?", "Is there a charge? The harness?",
    "Can I charge the harness?", "A charge for the harness and the service?",
    "A charge for the harness with a handle?", "A charge for the harness, perhaps?",
    "A charge for the harness plus another charge?", "A charge for the harness or a harness?",
    "A charge for the harness. A charge for the harness.", "Please drop the harness.",
    "She said “Is there a charge for the harness?”", "Continue the harness charge.",
])
def test_unknown_same_repeated_coordinated_and_reported_uses_never_break_ties(query):
    f, _ = primed()
    assert f.plan_intent(query).selected is None


@pytest.mark.parametrize("query", [
    "噴霧器と整備は？", "噴霧器や整備は？", "噴霧器を整備する？整備は？",
    "噴霧器の整備は？", "「噴霧器を整備できる？」", "噴霧器を整備するかどうか迷ってる。",
])
def test_japanese_mixtures_keep_the_veto(query):
    f, _ = primed(JA)
    assert f.plan_intent(query).selected is None


def test_a_mismatch_cannot_supply_a_missing_or_expired_clue_or_override_support():
    f, _ = primed()
    pending = f._weak_cue
    for changes in (dict(terms=frozenset({"rope"})), dict(strength=2),
                    dict(scope="unrelated"), dict(identity=("other", "old")),
                    dict(terms=frozenset({"rope", "harness"}))):
        branch = f.fork()
        branch._weak_cue = replace(pending, **changes)
        assert branch.plan_intent(FEE[-1]).selected is None
    branch = f.fork()
    branch.recall_evidence_allowlist = frozenset()
    assert not ask(branch, FEE[-1])[0] and branch.cue_activity()["event"] == "withheld"
    codes = tuple(map(_key, ("rope", "bridge", "harness")))
    f._consumed_cues = (SharedCues((pending.identity,), codes),)
    assert f.plan_intent(FEE[-1]).selected is None


def test_two_independent_rivals_or_a_same_term_tie_cannot_be_removed():
    f, _ = primed(extra=("Can you charge a camera?",))
    assert f.plan_intent(FEE[-1]).selected is None
    f, _ = primed((*FEE[:3], "A harness has two buckles.", FEE[-1]))
    assert f.plan_intent("Which harness?").selected is None
    assert not ask(f, FEE[-1])[0]


def test_bounded_single_occurrence_and_no_role_transcript():
    assert word_use("the charge " * 2048, "charge") is None
    assert word_use("can the filter block dust and block smoke", "block") is None
    assert word_use("pre-charge", "charge") is None
    assert word_use("観測装置の整備", "装置") is None
    assert word_use("観測装置で整備する", "整備").partner == "観測装置"
    assert "観測装置" not in repr(word_use("観測装置で整備する", "整備"))
    assert not PrefrontalCortex.incidental_recall_role(
        "would the filter block dust", "can we filter the vinegar", "a city block", "filter", "block")


@pytest.mark.parametrize("case", [
    ("At the square the sculpture rests on a plinth.", "Square?", "Sculpture?",
     "Can the charity support refugees?", "How much can the plinth support?"),
    ("The underpass has a scaffold for repairs.", "Underpass?", "Repairs?",
     "Can you hear the pitch of a bell?", "What pitch should we give the scaffold ramp?"),
    (*JA[:3], "市道を整備したの？", "噴霧器を整備できる？"),
    (*JA[:3], "国道の整備はいつ？", "噴霧器の整備は次の月？"),
])
def test_same_category_needs_a_bound_change_of_referent(case):
    f, rows = primed(case)
    assert f.plan_intent(case[-1]).selected == (rows[0].seed_id, rows[0].qid)
    assert ask(f, case[-1])[0]
    assert ask(f, case[3])[0]


@pytest.mark.parametrize("old,new,anchor,word", [
    ("what is the charge", "is there a charge for the harness", "harness", "charge"),
    ("can i charge a tablet", "can i charge a harness", "harness", "charge"),
    ("can they charge", "can the harness charge", "harness", "charge"),
    ("what is a charge", "how do the harness and charge relate", "harness", "charge"),
    ("can i charge a tablet", "a charge for the harness after rain", "harness", "charge"),
    ("整備できる", "噴霧器を整備できる", "噴霧器", "整備"),
    ("整備は大切", "噴霧器を整備してから移動する", "噴霧器", "整備"),
])
def test_no_free_vote_for_unbound_or_ambiguous_frames(old, new, anchor, word):
    source = FEE[0][:-1].lower() if anchor.isascii() else JA[0][:-1]
    assert not PrefrontalCortex.incidental_recall_role(new, source, old, anchor, word)


@pytest.mark.asyncio
async def test_repeated_frame_changes_neither_the_object_nor_the_storage_policy():
    from scripts import benchmark_unconscious_intent_echo as study

    scene = dict(id="zz1", target="The clock tower at the college needs a pendulum.",
                 foil="The library owns an atlas.")
    with study.forbid_provider_network() as guard:
        f, traces, _ = study.setup("intent", scene, False, ["What is granite?"], native=True)
        branch = study.Branch(f.fork(), traces)
        field = branch.controller.unconscious_field
        for question, strength in [
            ("Does a clock run fast?", 4), ("When does it snow?", 3), ("Who invented the umbrella?", 2),
            ("How tall is a tower?", 6), ("Who invented swing music?", 5),
        ]:
            assert not (await branch.ask(question))["delivered"]
            assert field.cue_activity()["level"] == strength
        assert {s.source_qid for s in field._seed_cache} >= {"turn-3", "turn-5"}
        for q, expected in (("How far does the pendulum swing?", ["target"]), ("Why is ice cold?", []),
                            ("Who invented swing music?", ["new"]), ("Who invented swing music?", [])):
            assert (await branch.ask(q))["delivered"] == expected
            if expected == ["new"]:
                assert branch.consult.payloads[0]["memory_evidence"][0]["source_qid"] == "turn-5"
    assert guard.blocked_requests == 0


@pytest.mark.parametrize("query,word,partner", [
    ("in an emergency could that light signal a safe path", "signal", "light"),
    ("will the model we trained test predictions too", "test", "model"),
    ("who can the guide escort tomorrow", "escort", "guide"),
    ("would this monitor display traffic after sunset", "display", "monitor"),
    ("has a file been assigned to that case yet", "file", "case"),
    ("where is the closest dock for this vessel", "dock", "vessel"),
    ("今回の点検は紙に記録しておくの", "記録", "点検"),
    ("取材の様子を撮影してもいい", "撮影", "取材"),
    ("今期の講座の案内を読めますか", "案内", "講座"),
])
def test_local_relations_survive_bounded_modifiers(query, word, partner):
    assert word_use(query, word).partner == partner


@pytest.mark.parametrize("query,word", [
    ("would the monitor display traffic after an accident", "display"),
    ("will the monitor display the display after sunset", "display"),
    ("will the monitor display traffic or play movies", "display"),
    ("will the monitor display traffic. will it rain", "display"),
    ("試合も中継も楽しめる", "中継"),
    ("今日の点検を記録するけど明日は休み", "記録"),
    ("今期の講座の案内はある。案内を見たい", "案内"),
])
def test_an_adjunct_cannot_hide_a_second_topic_or_an_extra_occurrence(query, word):
    assert word_use(query, word) is None
