"""Fixed challenges for the blind rule read, separate from the fresh Luna questions."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_ok_check import INJECTED_OK
from benchmark_queue_matched import FIELDS, QueueReconciliationTrial
from core.event_queue import queue_interpretation
from event_queue_cases import FOOTER, RULES
from event_queue_policy import check_queue_draft
from queue_coordination import apply_rule_read
import queue_field_reconciliation as projection
from queue_order_cases import _oracle, _FIELDS
from queue_rule_reader import LINE, parse_read, rule_prompt


ALPHA = "the tied name that would lead a dictionary listing"
OPEN = "Before the initial action of each maximal unbroken same-time group,"
TRACE = "0 put ash 0 9\n0 put bud 1 9\n0 serve\n1 serve\n2 put cit 2 9\n2 put cit 2 9"
TIED = TRACE.replace("bud 1", "bud 0")


def question(trace=TRACE, *, phase="Before every event", tie=ALPHA):
    rules = RULES.replace("Before every event", phase).replace("alphabetically earliest name", tie)
    return f"{rules}\n\n{trace}\n\n{FOOTER}"


def ledger(trace, phase="before", tie="earliest"):
    return dict(zip(_FIELDS, _oracle(trace, phase, False, tie), strict=True))


def complete(obj):
    return {"output": json.dumps(obj), "output_status": "complete", "terminal": "returned", "fatal": None}


def classifier(parsed, choices):
    return {key: {"label": value, "line": LINE[key], "quote": parsed.rules.splitlines()[LINE[key]-1]}
            for key, value in choices.items()}


def attempt(q, draft, verified, labels, *, quotes=True, spaces=False, composed=False):
    parsed = queue_interpretation(q, FIELDS)
    proposal = complete(classifier(parsed, labels))
    evidence = [{"line": 1, "quote": q.splitlines()[0]}] if quotes else []
    checks = complete({"fields": [{"field": k, "value": v, "derivation": "Fixed control", "evidence": evidence}
                                  for k,v in verified.items()]})
    return apply_rule_read(q, complete(draft), FIELDS, checks, parsed, proposal, spaces=spaces, composed=composed)


@pytest.mark.parametrize("name,before,verification,accepted", [
    ("counter_unique", {"successes": 3}, {}, "both"),
    ("counter_two_options", {"pending": 0}, {}, "both"),
    ("counter_shared_mistake", {"pending": 0}, {"expired": 1, "pending": 0}, "neither"),
    ("space_same", {"served": "ash bud"}, {}, "spaces"),
    ("space_draft_order_wrong", {"served": "bud ash"}, {}, "neither"),
    ("space_verifier_order_wrong", {"served": "ash bud"}, {"served": "budash"}, "spaces"),
    ("space_both_order_wrong", {"served": "bud ash"}, {"served": "budash"}, "neither"),
    ("inexistent", {"served": "ash new"}, {}, "neither"),
    ("no_change", {}, {}, "neither"),
    ("missing_quote", {"pending": 0}, {}, "neither"),
])
def test_ten_original_shortcut_controls(name, before, verification, accepted):
    exact = ledger(TRACE)
    assert exact == dict(served="ashbud", successes=2, ignored=1, expired=0, pending=1)
    original = {**exact, **before}
    for spaces in (False, True):
        final, _, _ = attempt(question(), original, {**exact, **verification}, {"tie": "earliest"},
                              spaces=spaces, quotes=name != "missing_quote")
        if accepted == "both" or (spaces and accepted == "spaces"):
            assert final["terminal"] == "commit_rule_read"
            assert json.loads(final["output"]) == exact
        else:
            assert final["terminal"] == "retain_rule_draft"
            assert final["output"] == complete(original)["output"]


@pytest.mark.parametrize("original", [
    ledger(TIED),
    {**ledger(TIED, tie="latest"), "expired": 1},
    {**ledger(TIED), "served": "bud ash"},
])
def test_competing_tie_countermodels_and_correlated_misread(original):
    # The verifier is internally consistent with the opposite dictionary direction.
    for direction in ("earliest", "latest"):
        for spaces in (False, True):
            final, _, _ = attempt(question(TIED), original, ledger(TIED, tie="latest"),
                                  {"tie": direction}, spaces=spaces)
            assert final["terminal"] == "retain_rule_draft"
            assert final["output"] == complete(original)["output"]


def test_competing_expiry_and_off_menu_tie():
    trace = "0 put sky 0 -1\n0 serve"
    q = question(trace, phase=OPEN, tie="alphabetically earliest name")
    gold = ledger(trace, "start")
    for reading in ("before", "start", "unknown"):
        final, _, _ = attempt(q, gold, ledger(trace), {"phase": reading})
        assert final["output"] == complete(gold)["output"]
    trace = "0 put ash 0 9\n0 put bud 0 9\n0 put cit 0 9\n0 serve"
    q = question(trace, tie="the middle name in dictionary order when three jobs tie")
    gold = {**ledger(trace), "served": "bud"}
    for reading in ("earliest", "other"):
        final, reason, _ = attempt(q, gold, ledger(trace), {"tie": reading})
        assert reason in ("reader_unanchored", "reader_abstained")
        assert final["output"] == complete(gold)["output"]


@pytest.mark.parametrize("phase,expected", [
    ("Immediately before executing every input line,", "before"),
    ("After processing each row,", "after"),
    ("As each uninterrupted stretch of equal times opens, before its first action,", "start"),
    ("Before the first row in each maximal run of same-time rows,", "start"),
    ("After the last row in each maximal run of same-time rows,", "timestamp"),
    ("After each row, if the next line shows a different time or there is no next line,", "timestamp"),
    ("Finish the current line and look ahead. If there is no next line or its time differs "
     "from the current line's time,", "timestamp"),
    ("Immediately before executing every input line except the last,", None),
    ("After each row, if the next line shows a different time,", None),
    ("After each row, if the next line shows a greater time or there is no next line,", None),
    ("Before each row if the previous line has a different time,", None),
    ("After each successful serve,", None),
    ("After each put event,", None),
    ("Before the last row in each maximal run of same-time rows,", None),
    ("After the first row in each maximal run of same-time rows,", None),
])
def test_phase_composition_and_near_misses(phase, expected):
    trace = "3 put x 0 1\n3 serve\n0 put y 0 1\n3 serve\n3 put z 1 0"
    q = question(trace, phase=phase, tie="alphabetically earliest name")
    partial = queue_interpretation(q, FIELDS, composed_wording=True)
    assert partial.phase == expected
    assert partial.tie == "earliest"
    if expected is not None:
        assert partial.resolve({})[0].answer == ledger(trace, expected)
    else:
        assert partial.resolve({}) is None
        parsed = queue_interpretation(q, FIELDS)
        for label in ("start", "timestamp", "before", "after"):
            assert parse_read(parsed, complete(classifier(parsed, {"phase": label})))[0] != "read"


@pytest.mark.parametrize("tie,expected", [
    ("selecting whichever of the tied pending jobs joined the queue earliest", "fifo"),
    ("selecting whichever of the tied pending jobs joined the queue latest", "lifo"),
    ("the line number of the put that began each tied job's current stay (larger line number wins)", "lifo"),
    ("the line number of the put that began each tied job's current stay (smaller line number wins)", "fifo"),
    ("the location of each tied job's current successful put in the input (prefer the one on the last such line)", "lifo"),
    ("the line number of each job's first ever put (smaller line number wins)", None),
    ("the smallest clock time of a tied pending job's successful put", None),
    ("the tied job with the highest input line number for its current put attempt", None),
])
def test_tie_composition_is_current_admission_only(tie, expected):
    trace = "3 put a 0 9\n1 put b 0 9\n1 serve\n2 put a 0 9\n3 serve\n3 serve"
    q = question(trace, tie=tie)
    parsed = queue_interpretation(q, FIELDS, composed_wording=True)
    assert parsed.tie == expected
    assert parsed.resolve({"phase": "before", "tie": "fifo"}) is None
    if expected is not None:
        assert parsed.resolve({})[0].answer == ledger(trace, tie=expected)
    else:
        for label in ("fifo", "lifo"):
            assert parse_read(parsed, complete(classifier(parsed, {"tie": label})))[0] != "read"


def test_rulebook_is_blind_and_the_entire_clause_is_required():
    parsed = queue_interpretation(question(phase=OPEN), FIELDS)
    prompt = json.loads(rule_prompt(parsed))
    assert set(prompt) == {"rulebook", "requested"}
    assert tuple(prompt["requested"]) == ("phase", "tie")
    assert [r["text"] for r in prompt["rulebook"]] == parsed.rules.splitlines()
    assert "ash" not in rule_prompt(parsed)
    good = classifier(parsed, {"phase": "start", "tie": "earliest"})
    assert parse_read(parsed, complete(good))[0] == "read"
    for wrong in ({"label": "timestamp"}, {"line": True}, {"line": 4}, {"quote": OPEN},
                  {"line": 2.0}, {"label": "other"}, {"extra": "value"}, {"label": ["before"]}):
        bad = {**good, "phase": {**good["phase"], **wrong}}
        assert parse_read(parsed, complete(bad))[0] != "read"
    for text in ('{"phase": {}, "phase": {}, "tie": {}}', '{"tie":"earliest"}', "null", "[]"):
        assert parse_read(parsed, {**complete({}), "output": text})[0] != "read"
    assert parse_read(parsed, {**complete(good), "terminal": "owner_deadline"})[0] != "read"
    assert queue_interpretation(question().replace("strictly less than", "near"), FIELDS) is None
    with pytest.raises(ValueError, match="does not match"):
        apply_rule_read(question(TIED), complete(ledger(TIED)), FIELDS, complete({}), parsed, complete(good))


def test_plausible_order_and_budget_exhaustion_preserve_draft(monkeypatch):
    draft, truth = ledger(TIED, tie="latest"), ledger(TIED)
    for reason in ("plausible_draft", "search_exhausted"):
        result, why, _ = attempt(question(TIED), draft, truth, {"tie": "earliest"})
        assert (why, result["output"]) == (reason, complete(draft)["output"])
        monkeypatch.setattr(projection, "_MAX_SERVICE_STATES", 0)


def test_composed_policy_only_solves_both_slots_when_known():
    q = question(TIED, phase="After executing every row,",
                 tie="the tied job with the lowest input line number for its current admission")
    draft = complete({**ledger(TIED), "served": "budash"})
    assert QueueReconciliationTrial.candidate_check(q, FIELDS, draft, INJECTED_OK).output is None
    solution = check_queue_draft(q, FIELDS, draft, INJECTED_OK, source_repairs=True,
                                 rule_variants=True, post_event_expiry=True, insertion_order=True,
                                 timestamp_expiry=True, rule_wording=True, wording_extension=True,
                                 extended_semantics=True, composed_wording=True)
    assert json.loads(solution.output) == ledger(TIED)
    assert solution.rule_profile == "after_strict_fifo"
