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
