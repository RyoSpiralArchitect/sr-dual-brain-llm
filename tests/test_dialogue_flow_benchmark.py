"""An assignment requires both owners and orders. A later hit cannot erase an earlier leak."""
from copy import deepcopy

import pytest

from scripts import benchmark_dialogue_flow as run
from scripts import score_dialogue_flow as score


def observations(panel):
    for scene, probe, _, _, _, turns, answers in run.scheduled(panel):
        gold = run.worker.gold_steps(turns, answers)
        trace = dict(refused=False, turns=[dict(planned=x[:], delivered=x[:]) for x in gold])
        yield dict(scene=scene, probe=probe, orders=[trace, deepcopy(trace)], gold=gold)


def test_frozen_dialogues_have_paired_owner_swaps_and_disjoint_sources():
    cases = {panel: run.scheduled(panel) for panel in run.SCHEDULES}
    sources = set()
    for panel, rows in cases.items():
        questions = {b for _, _, _, b, *_ in rows}
        assert not sources & questions
        sources.update(questions)
        if panel == "corrected":
            assert len(rows) == 128
            continue
        assert len(rows) == 576
        results = score.ownership(list(observations(panel)))
        assert results["identical_last"] == dict(assigned=64, observed=64, clean=64)
        assert results["counts"]["positive_paths"] == 240
        assert results["counts"]["other_paths"] == 176
        assert results["counts"]["other_questions"] == 192
        assert results["counts"]["missing_deliveries"] == 0


@pytest.mark.parametrize("order", [0, 1])
def test_one_order_exposure_splits_question_path_and_repeat_failures(order):
    rows = list(observations("flow"))[:36]
    index = {x["probe"]: x["orders"][order]["turns"] for x in rows}
    index["return"][1]["delivered"].append("target")  # later return remains correct
    index["bare_other_a"][-1]["delivered"].append("foil")  # only on repeat
    index["split_other_b"][1]["planned"].append("foil")
    index["split_self_a"][1]["delivered"].clear()
    index["after_self_a"][0]["delivered"] = ["foil"]
    result = score.ownership(rows)
    counts = result["counts"]
    assert counts["other_paths_triggered"] == counts["other_questions_triggered"] == 1
    assert counts["extra_deliveries"] == counts["missed_positive_paths"] == 2
    assert counts["missing_deliveries"] == counts["wrong_deliveries"] == counts["unwanted_plans"] == 1
    assert result["identical_last"] == dict(assigned=4, observed=4, clean=2)


def test_missing_deposit_is_neither_a_miss_nor_a_correct_silence():
    rows = list(observations("transfer"))[:36]
    for row in rows:
        if row["probe"] in {"split_other_a", "bare_self_b"}:
            row["orders"] = [dict(refused=True), dict(refused=True)]
    result = score.ownership(rows)
    assert result["counts"]["missing_deliveries"] == 0
    assert result["counts"]["other_paths"] == 10
    assert result["identical_last"] == dict(assigned=4, observed=2, clean=2)


def test_replay_checks_saved_schedule_hash_before_observing_results(tmp_path):
    checks = tmp_path / "checks"
    checks.mkdir()
    (checks / "dialogue-schedules.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Different source file"):
        run.scheduled("corrected", tmp_path)


def test_inputs_are_pinned_after_expansion(monkeypatch):
    cases = run.cases
    original = list(cases.inventory("flow"))
    original[1] = (*original[1][:-1], {})
    monkeypatch.setattr(cases, "inventory", lambda panel: original)
    with pytest.raises(ValueError, match="Missing|Unpinned"):
        run.scheduled("flow")


def test_missing_paths_are_never_counted_as_recoveries():
    after = list(observations("flow"))[:36]
    before = deepcopy(after)
    before[0]["orders"] = [dict(refused=True), dict(refused=True)]
    before[2]["orders"][0]["turns"][1]["delivered"].clear()
    for row in before + after:
        for order in row["orders"]:
            for turn in order.get("turns", ()):
                turn.update(emerged=turn["delivered"], markers=turn["delivered"])
    result = score.matched(before, after)
    assert result["observed"] == 35
    assert result["before"]["clean"] == 34 and result["after"]["clean"] == 35
    assert result["changes"]["gains"] == result["changes"]["dropped"] == 1


def test_prior_panel_has_no_multi_turn_ownership_families():
    prior = list(observations("corrected"))
    assert score.tally(prior)["other_questions"] == 8
    assert score.tally(prior)["positive_paths"] == 72


def test_cannot_construct_reset_in_the_live_tree(tmp_path):
    from scripts.build_dialogue_reset import build
    with pytest.raises(ValueError, match="separate"):
        build(tmp_path, tmp_path / "subdirectory")
