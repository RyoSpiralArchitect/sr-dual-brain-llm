"""A noun and a verb can occupy the same surface slot in two records."""
import pytest

from test_cue_dynamics import ask
from test_intent_echo import sources


MAIN = "A badge identifies the guard at the palace."
ACTION = "Will the robots guard the vault?"
OBJECT = "Can the guard screen visitors?"
REVERSE = "Can the screen guard visitors?"
CLUES = ["Who owns the palace?", "How long do crickets live?", "Where do coconuts grow?", "Can a badge fade?"]
OTHER = "When do hedgehogs sleep?"


def prefix(f):
    for text, strength in zip(CLUES, (4, 3, 2, 6), strict=True):
        hit, step = ask(f, text)
        assert not hit and step["level"] == strength


def test_a_foreign_predicate_cannot_prime_or_cash_out_the_noun():
    f, rows = sources(MAIN)
    assert not ask(f, ACTION)[0]
    assert f.memory_state()["weak_cue"] is None
    prefix(f)
    for question in (ACTION, REVERSE):
        branch = f.fork()
        hit, step = ask(branch, question)
        assert not hit and step["event"] == "faded" and step["level"] == 5
        assert branch.plan_intent(OBJECT).selected == (rows[0].seed_id, rows[0].qid)
        assert ask(branch, OBJECT)[0]


def test_noun_does_not_prime_a_foreign_predicate_and_exact_evidence_still_works():
    f, _ = sources(ACTION)
    assert not ask(f, OBJECT)[0] and f.memory_state()["weak_cue"] is None
    assert ask(f, ACTION)[0]
    assert not ask(f, ACTION)[0]


@pytest.mark.parametrize("reverse", [True, False])
def test_preexisting_owners_are_separated_only_for_a_bound_noun(reverse):
    items = (MAIN, ACTION)
    f, rows = sources(*items[::(-1 if reverse else 1)])
    prefix(f)
    assert not ask(f, OTHER)[0]
    for prompt in ("The guard?", "Guard or screen?", "The guard and another guard?", REVERSE,
                   "She wrote “Can the guard screen visitors?”", "Cancel the guard."):
        assert not ask(f.fork(), prompt)[0]
    assert f.plan_intent(OBJECT).selected == (rows[int(reverse)].seed_id, rows[int(reverse)].qid)
    assert ask(f, OBJECT)[0] and not ask(f, OBJECT)[0]
    assert ask(f, ACTION)[0]


def test_another_noun_is_still_a_real_competitor():
    f, _ = sources(MAIN, "Is the guard near the prison?")
    prefix(f)
    assert not ask(f, OTHER)[0]
    assert not ask(f, OBJECT)[0]


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.asyncio
async def test_live_predicate_deposit_then_noun_then_the_original_action(reverse):
    from scripts import benchmark_unconscious_intent_echo as study

    scene = dict(id="zz2" if reverse else "zz1", target=MAIN, foil="The dentist keeps a mirror in velvet.")
    with study.forbid_provider_network() as guard:
        f, traces, _ = study.setup("intent", scene, False, ["Why is chalk soft?"], native=True)
        b = study.Branch(f.fork(), traces)
        for q in (*CLUES, ACTION):
            assert not (await b.ask(q))["delivered"]
        assert any(s.source_qid == "turn-5" for s in b.controller.unconscious_field._seed_cache)
        assert (await b.ask(OBJECT))["delivered"] == ["target"]
        assert not (await b.ask(OTHER))["delivered"]
        assert (await b.ask(ACTION))["delivered"] == ["new"]
        assert b.consult.payloads[0]["memory_evidence"][0]["source_qid"] == "turn-5"
        assert not (await b.ask(ACTION))["delivered"]
    assert guard.blocked_requests == 0


@pytest.mark.parametrize("role,allowed", [("車両を点検する？", True), ("学校の点検はいつ？", False)])
def test_two_japanese_owners_preserve_nominal_ambiguity(role, allowed):
    f, _ = sources("構内の発電機は点検が必要です。", role)
    for q in ("構内はどこ？", "雨の日は？", "木曜だね。", "発電機は重い？", "空は晴れ？"):
        assert not ask(f, q)[0]
    assert not ask(f.fork(), "点検は？")[0]
    assert ask(f, "点検を記録する？")[0] == allowed
