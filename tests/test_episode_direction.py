"""An episode and its converse use exactly the same vocabulary."""
import pytest

from core.hippocampal_roles import relation
from core.shared_memory import SharedMemory
from test_intent_echo import observe, sources


WOLF = "Can a wolf follow a fox?"
FOX = "Can a fox follow a wolf?"
GUARD = "Can a guard screen visitors?"
SCREEN = "Can a screen guard visitors?"
CASES = (
    (WOLF, FOX, "Does the wolf follow the fox?", "Does the fox follow the wolf?"),
    (WOLF, FOX, "Which fox can the wolf follow?", "Is the wolf followed by the fox?"),
    (GUARD, SCREEN, "Can the visitors be screened by the guard?", "Could the screen guard visitors?"),
    ("医師が患者を治療する？", "患者が医師を治療する？", "患者を医師が治療した？", "患者が医師を治療しますか？"),
    ("発注を管理できる？", "管理を発注できる？", "発注を管理したの？", "管理を発注する？"),
)


def seen(field, text):
    return [idea.seed_id for idea in observe(field, text).emergent_ideas]


@pytest.mark.parametrize("a,b,forward,inverse", CASES)
@pytest.mark.parametrize("reverse", [True, False])
def test_one_missing_relation_cannot_be_substituted_by_a_word_permutation(a, b, forward, inverse, reverse):
    if reverse:
        a, b, forward, inverse = b, a, inverse, forward
    f, rows = sources(a)
    for probe in (b, inverse):
        branch = f.fork()
        assert branch.plan_intent(probe).vetoes == ("intent_role_conflict",)
        assert not seen(branch, probe)
        assert seen(branch, forward) == [rows[0].seed_id]
    assert seen(f, a) == [rows[0].seed_id]


@pytest.mark.parametrize("a,b,forward,inverse", CASES)
@pytest.mark.parametrize("reverse", [True, False])
def test_consumption_preserves_only_the_independently_identified_other_direction(a, b, forward, inverse, reverse):
    f, rows = sources(b, a) if reverse else sources(a, b)
    memory = SharedMemory()
    for row in rows:
        memory.store(row)
    f.recall_scope_resolver = memory.scope_resolver()
    for texts in ((forward, inverse), (inverse, forward)):
        branch = f.fork()
        for question in texts:
            i = int((question == inverse) != reverse)
            assert seen(branch, question) == [rows[i].seed_id]
            assert not seen(branch, question)
            assert not seen(branch, rows[i].question)
            if question == texts[0]:
                snapshot = str(branch.memory_state()["shared_cues"])
                assert not any(term in snapshot for term in ("wolf", "fox", "guard", "医師", "発注"))
        assert not branch.memory_state()["shared_cues"]


def test_a_partial_repeat_after_consumption_does_not_promote_the_peer():
    f, rows = sources(WOLF, FOX)
    assert seen(f, WOLF)
    for q in ("The wolf and the fox?", "What about the fox and wolf?", "Continue the wolf and fox."):
        branch = f.fork()
        assert not seen(branch, q)
        assert seen(branch, "Could the fox follow the wolf?") == [rows[1].seed_id]


@pytest.mark.parametrize("q", [
    "can a wolf follow a wolf", "can anyone follow a fox", "can a wolf follow them",
    "can the wolf follow the fox or the bear", "can a wolf follow a fox while asleep",
    "患者が患者を治療した", "医師と患者が治療する", "患者を治療した後で医師が答える",
    "can a wolf follow a fox" * 100,
])
def test_incomplete_or_repeated_participants_supply_no_override(q):
    assert relation(q) is None


def test_unresolved_peer_cannot_be_chosen_by_elimination():
    f, _ = sources(WOLF, "A story about a wolf and a fox.")
    assert not seen(f, "Does the fox follow the wolf?")
    f, _ = sources(WOLF, "Can the wolf follow the fox?", FOX)
    assert not seen(f, "Does the wolf follow the fox?")
    assert not seen(f, "The fox and the wolf?")


def test_an_unavailable_winner_does_not_authorize_the_converse():
    f, _ = sources(WOLF, FOX)
    f._seed_cache[0].exposures = 0
    assert f.plan_intent("Which fox can the wolf follow?").selected is None
    f._seed_cache[0].exposures = 1
    f.recall_evidence_allowlist = frozenset()
    assert not seen(f, "Which fox can the wolf follow?")
    assert len(f._seed_cache) == 2
