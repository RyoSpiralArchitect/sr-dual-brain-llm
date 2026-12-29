"""Independent lexical and context controls for a pending association."""
import pytest

from core.associative_echo import _competing_clues, WeakCue
from core.hippocampal_lexicon import content_tokens
from core.temporal_hippocampal_indexing import TemporalHippocampalIndexing
from scripts import benchmark_unconscious_intent_echo as study
from test_cue_dynamics import ask
from test_intent_echo import sources


def test_episodic_floor_preserves_strong_words_and_linked_single_nouns_remain_competitors():
    tokens = [" Why ", "", "foo", "a", "桜", "風車", "The", "FOO", "石", "  "]
    assert content_tokens(tokens) == TemporalHippocampalIndexing._content_tokens(tokens) == {"foo", "風車"}
    pending = WeakCue(("seed", "question"), None, frozenset({"紅葉", "庭園"}), 5)
    common = {0: "風車", 1: "扇", 2: "扇"}
    # A local noun in one source keeps every occurrence in competition.
    assert _competing_clues(common, {0: "庭園の風車", 1: "扇を使う", 2: "青銅の扇"},
                            frozenset({"風車", "扇"}), pending) == common


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_word_in_another_topic_ages_but_never_reinforces_or_breaks_a_tie(reverse):
    items = ["An obsidian lamp contains wax in a chapel.", "A chapel has a walnut chair."]
    f, rows = sources(*items[::(-1 if reverse else 1)])
    for question, strength in [("Obsidian?", 4), ("How old is a glacier?", 3), ("How warm is June?", 2),
                               ("Does a lamp glow?", 6)]:
        hit, step = ask(f, question)
        assert not hit and step["level"] == strength
    for other in ("Chapel?", "Lamp or walnut?", "A question about the chapel."):
        branch = f.fork()
        assert not ask(branch, other)[0]
        assert branch.cue_activity()["level"] == 0
        assert not ask(branch, "Wax?")[0]
    branch = f.fork()
    for strength in range(5, -1, -1):
        hit, step = ask(branch, "Who paints a chapel ceiling?")
        assert not hit and step["level"] == strength
    assert not ask(branch, "Wax?")[0]
    assert not ask(f, "Who paints a chapel ceiling?")[0]
    assert f.cue_activity()["level"] == 5
    assert f.plan_intent("What is wax?").selected == (rows[int(reverse)].seed_id, rows[int(reverse)].qid)
    assert ask(f, "What is wax?")[0]
    assert not ask(f, "What is wax?")[0]


def test_distinct_rival_still_replaces_a_partial_association():
    f, rows = sources("An obsidian lamp contains wax in a chapel.", "A chapel has a walnut chair.")
    for q in ["Obsidian?", "Any rain?", "Tea?", "Lamp?", "Walnut?"]:
        assert not ask(f, q)[0]
    assert f.cue_activity()["level"] == 4
    assert not ask(f.fork(), "Wax?")[0]
    assert f.plan_intent("Chair?").selected == (rows[1].seed_id, rows[1].qid)


def test_lone_han_cannot_interrupt_a_pending_link_or_authorize_a_blocked_source():
    f, _ = sources("金箔の獅子に首輪がある。", "魚屋の旗は揺れる。")
    for question, expected in [("金箔とは？", 4), ("木曜かな。", 3), ("葡萄は好き？", 2),
                               ("獅子はどこ？", 6), ("地面が揺れる？", 5)]:
        observed, cue = ask(f, question)
        assert not observed and cue["level"] == expected
    assert ask(f.fork(), "首輪の長さは？")[0]
    f.recall_evidence_allowlist = frozenset()
    assert not ask(f, "首輪の長さは？")[0]
    assert f.cue_activity()["event"] == "withheld"


@pytest.mark.asyncio
async def test_real_detour_deposit_cannot_outvote_a_valid_later_clue():
    scene = dict(id="zz1", target="工房では硝子の風車に塗料を使う。", foil="倉庫には布地の見本がある。")
    with study.forbid_provider_network():
        field, records, _ = study.setup("intent", scene, False, ["蜜蜂は飛ぶ？"], native=True)
        branch = study.Branch(field.fork(), records)
        for q in ("硝子は透明かな。", "季節は秋？", "明日は快晴？", "風車が回る？", "星座が変わるのはなぜ？"):
            assert not (await branch.ask(q))["delivered"]
        assert any(seed.source_qid == "turn-5" for seed in branch.controller.unconscious_field._seed_cache)
        last = await branch.ask("塗料で何が変わる？")
        assert last["delivered"] == last["consult"] == ["target"]
        assert last["paths"] == ["question_accumulated"]
        assert not (await branch.ask("塗料で何が変わる？"))["delivered"]
