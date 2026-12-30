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
