"""Independent bounds on who was helped and where evidence escaped."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts import benchmark_question_owner as run
from scripts import score_question_owner as score


def perfect(panel):
    for scene, probe, _, _, _, questions, gold in run.scheduled(panel):
        targets = run.worker.gold_steps(questions, gold)
        trace = dict(refused=False, turns=[dict(planned=x[:], emerged=x[:], delivered=x[:],
            markers=x[:], consults=1, draft=False, leaked=False, reasons=[]) for x in targets])
        yield dict(scene=scene, probe=probe, orders=[trace, deepcopy(trace)], gold=targets)


@pytest.mark.parametrize("full,single", [("transfer", "single"), ("possession", "only")])
def test_one_plausible_resident_is_an_intervention_on_sources_only(full, single):
    source = {(s, p): (a, b, warm, q, g) for s, p, a, b, warm, q, g in run.scheduled(full)}
    sparse = run.scheduled(single)
    assert len(source) == 576 and len(sparse) == 320
    for s, p, a, b, warm, q, g in sparse:
        x, y, *rest = source[s, p]
        assert rest == [warm, q, g]
        assert (a == x, b == y) == (p.endswith("_a"), p.endswith("_b"))
    totals = score.summarize(list(perfect(single)), single)
    assert totals["scheduled"]["wanted"] == totals["attribution"]["other_questions"] == 160
    assert totals["identical_last"]["clean"] == 64


def test_nested_person_does_not_count_as_the_author():
    rows = list(perfect("swaps"))
    first = next(r for r in rows if r["probe"] == "bare_nested_b")
    first["orders"][1]["turns"][1]["delivered"].append("foil")
    result = score.summarize(rows, "swaps")
    assert result["attribution"]["other_questions"] == 64
    assert result["attribution"]["other_questions_triggered"] == 1
    assert result["cross"]["from_nested"] == {"observed": 16, "clean": 15}
    assert result["cross"]["from_self"]["clean"] == 16


def test_a_gain_in_english_cannot_hide_a_flat_japanese_result_or_an_unsafe_plan():
    gold = list(perfect("possession"))
    linked, revised = deepcopy(gold), deepcopy(gold)
    linked[0]["orders"][0]["turns"][0]["delivered"].clear()
    stop = next(r for r in revised if r["probe"] == "to_other")
    stop["orders"][0]["turns"][1]["planned"].append("target")
    outcome = score.compare("possession", dict(voice=gold, linked=linked, owner=revised))
    assert outcome["checks"]["en_gain"]
    assert not outcome["checks"]["ja_gain"]
    assert outcome["checks"]["exposure"] and not outcome["checks"]["selection"]
    assert not outcome["failed_paths"]


def test_lost_paths_and_refusals_do_not_net_against_new_successes():
    rows = list(perfect("swaps"))
    original, revised = deepcopy(rows), deepcopy(rows)
    for i in (0, 1, 2):
        original[i]["orders"][0]["turns"][0]["delivered"] = ["other"]
    revised[8]["orders"][1]["turns"][0]["leaked"] = True
    revised[9]["orders"] = [{"refused": True}, {"refused": True}]
    revised[10]["orders"][0]["turns"][0]["delivered"] = ["other"]
    checks = score.compare("swaps", dict(voice=original, linked=original, owner=revised))["checks"]
    for key in ("owner_covered", "voice_retained", "linked_retained", "all_cells", "exposure"):
        assert not checks[key]


@pytest.mark.parametrize("jobs", [0, 33])
def test_bad_parallelism_fails_before_load_or_write(jobs):
    with pytest.raises(ValueError, match="jobs"):
        run.worker.run_worker(SimpleNamespace(jobs=jobs), set(), "")


def test_historical_engine_pin_is_separate_from_the_reference_observations(tmp_path, monkeypatch):
    observed = {}

    def fingerprint(folder, arm, seed, *, pins):
        observed[folder.name, seed] = pins[arm]
        return "changed"

    monkeypatch.setattr(score.scripted, "fingerprint", fingerprint)
    monkeypatch.setattr(score.saved, "saved_results", lambda *a, **k: {
        "owner": dict(rows_digest="changed", repeatable=True)})
    result = score.historical(tmp_path, "owner")
    assert len(observed) == 20 and set(observed.values()) == {run.ENGINES["owner"]}
    assert len(result) == 11 and not any(x["match"] for x in result.values())
