"""An empty deposit, a leaked repeat and an incorrect speaker are different errors."""
from copy import deepcopy
import json

import pytest

from scripts import benchmark_question_detours as worker
from scripts import score_question_detours as score


def paired(gap=1):
    for scene, probe, a, b, warm, qs, gold in score.cases.scheduled("trial"):
        if not probe.startswith(f"{gap}_bare_"):
            continue
        required = worker.worker.gold_steps(qs, gold)
        before = dict(owner="self" if gold else "other", gap=gap, target="present", foil="present")
        turn = [dict(planned=g[:], emerged=g[:], delivered=g[:], markers=g[:], consults=1,
                     draft=False, leaked=False, reasons=[], before=before.copy()) for g in required]
        record = dict(refused=False, sixth=None, turns=turn)
        yield dict(scene=scene, probe=probe, orders=[record, deepcopy(record)], gold=required)


def test_pinned_owner_swaps_share_every_aside_and_both_source_conditions():
    inventory = {panel: score.cases.scheduled(panel) for panel in score.cases.PINS}
    assert [len(rows) for rows in inventory.values()] == [384, 112, 1920, 1920, 192, 448, 288, 240, 96, 192, 192]
    distance = inventory["distance"]
    assert {r[2] for r in distance}.isdisjoint({r[2] for r in inventory["trial"]})
    intros = {}
    for original, sparse in zip(distance, inventory["sparse"], strict=True):
        scene, probe, main, alt, warm, qs, gold = original
        n, kind, owner, side = probe.split("_")
        assert original[:2] == sparse[:2] and original[4:] == sparse[4:]
        assert (main == sparse[2], alt == sparse[3]) == (side == "a", side == "b")
        assert bool(gold) == (owner == "self")
        assert len(qs) == int(n) + 2
        old = intros.get((scene, side), ())
        assert old[:int(n)] == qs[1:-1][:len(old)]
        intros[scene, side] = qs[1:-1]
    assert all(len(set(deck)) == 32 for deck in intros.values())


@pytest.mark.parametrize("order", [0, 1])
def test_one_order_exposure_and_lost_source_are_counted(order):
    mine, guest = list(paired())[:2]
    base = score.summarize([mine, guest])
    assert base["pairs"]["clean"] == 1
    a, b = [row["orders"][order]["turns"] for row in (mine, guest)]
    a[-2]["delivered"].clear()
    a[-2]["before"]["target"] = "weak"
    b[-2]["delivered"].append("target")
    b[-1]["delivered"].append("target")
    b[1]["planned"].append("foil")
    result = score.summarize([mine, guest])
    assert result["pairs"]["clean"] == 0
    counts = result["counts"]
    assert counts["missed"] == counts["guest_triggered"] == counts["repeat"] == counts["plans"] == 1
    assert counts["extra"] == 2 and counts["source_weak"] == 1


def test_a_refused_deposit_does_not_count_as_correct_silence():
    mine, guest = list(paired())[:2]
    guest["orders"] = [dict(refused=True), dict(refused=True)]
    report = score.summarize([mine, guest])
    assert report["pairs"] == dict(assigned=1, observed=0, clean=0)
    assert report["counts"]["guest"] == 0
    with pytest.raises(ValueError):
        score.pair_counts([guest])


def test_horizon_selection_requires_exact_boundaries_then_breaks_ties_by_shorter_cap():
    dev = {panel: {arm: dict(passed=True, pairs=dict(clean=n)) for arm, n in zip(
        score.LIMITS, (2, 4, 5), strict=True)} for panel in score.cases.FIT}
    assert score.choose(dev) == "wide"
    dev["breaks"]["wide"]["passed"] = False
    assert score.choose(dev) == "twelve"
    dev["trial"]["twelve"]["pairs"]["clean"] = 2
    assert score.choose(dev) == "four"
    for arm in score.LIMITS:
        dev["trial"][arm]["passed"] = False
    assert score.choose(dev) is None


def test_a_miss_outside_the_window_is_still_counted():
    rows = list(paired(25))
    for order in rows[0]["orders"]:
        order["turns"][-2]["delivered"].clear()
    stats = score.describe(rows, "trial")
    assert stats["counts"]["missed"] == stats["by_gap"]["25"]["counts"]["missed"] == 1


def test_unrecognized_trace_state_is_rejected():
    with pytest.raises(ValueError):
        score.pending({"before": dict(owner="self", gap=True, target="present", foil="weak")})


def test_observation_contains_no_text_or_ids():
    from types import SimpleNamespace
    trace = SimpleNamespace(seed_id="seed_name", qid="record-id", answer="private")
    cache = SimpleNamespace(seed_id=trace.seed_id, source_qid=trace.qid, salient=True, incubated=True)
    field = SimpleNamespace(_seed_cache=[cache], _question_link=SimpleNamespace(personal=None, repeat=None, gap=25))
    session = SimpleNamespace(memory=SimpleNamespace(past_qas=[trace]), unconscious=field)
    before = worker.snapshot(session, dict(target=trace))
    assert json.dumps(before, sort_keys=True) == '{"gap": 25, "owner": "expired", "target": "present"}'


def test_strict_read_requires_both_hashes_and_valid_per_turn_observations(tmp_path):
    inventory = score.cases.scheduled("breaks")
    arm, panel = "adjacent", "breaks"
    runtime, pin = worker.ENGINES[arm], score.cases.PINS[panel]
    raw = []
    for scene, probe, a, b, warm, qs, gold in inventory:
        steps = worker.worker.gold_steps(qs, gold)
        before = dict(owner="none", gap=0, target="present", foil="present")
        turn = [dict(planned=g[:], emerged=g[:], delivered=g[:], markers=g[:], consults=1,
                     draft=False, leaked=False, reasons=[], before=before.copy()) for g in steps]
        order = dict(refused=False, sixth=None, turns=turn)
        raw.append(dict(scene=scene, probe=probe, orders=[order, deepcopy(order)], gold=steps))

    def capture(seed, target):
        envelope = dict(panel=panel, hash_seed=seed, parallel_paths=2)
        (tmp_path / f"{panel}{arm}{seed}.json").write_text(json.dumps(
            dict(run=envelope, runtime=runtime, fixture=pin, complete=True, blocked=0, rows=target)))

    capture("0", raw)
    capture("818", raw)
    assert len(set(score.read(tmp_path, panel, arm)[1])) == 1
    raw[-1]["orders"][1]["turns"][0]["before"]["owner"] = "expired"
    capture("818", raw)
    assert len(set(score.read(tmp_path, panel, arm)[1])) == 2
    raw[-1]["orders"][1]["turns"][0]["before"]["owner"] = "unknown"
    capture("818", raw)
    with pytest.raises(ValueError, match="snapshot"):
        score.read(tmp_path, panel, arm)


def test_historical_pairings_remain_the_original_inventories():
    for panel, count in zip(("corrected", "courtesy", "quote"), (128, 576, 384), strict=True):
        histories, reference = worker.inventory(panel)
        assert len(histories) == count and worker.worker.bench.digest(histories) == reference


def test_reproduction_promotes_only_the_chosen_horizon():
    from scripts import reproduce_question_detours as replay
    tasks = replay.tasks("development")
    assert len(tasks) == len(set(tasks)) == 16
    assert {arm for _, arm, _ in tasks} == {score.BASE, *score.LIMITS}
    fresh = replay.tasks("fresh", "twelve")
    assert len(fresh) == len(set(fresh)) == 16
    assert {arm for _, arm, _ in fresh} == {score.BASE, "twelve"}
    assert {p for p, _, _ in fresh} == set(score.cases.TEST)
    assert len(replay.tasks("history", "twelve")) == 6


def test_reminders_and_ambient_comments_preserve_the_same_questions_and_budget():
    bank = {p: {row[:2]: row for row in score.cases.scheduled(p)}
            for p in ("composed", "ambient", "reminder", "further")}
    for key, row in bank["ambient"].items():
        first = bank["composed"][key]
        assert first[:5] == row[:5] and first[6] == row[6]
        assert [i for i, (a, b) in enumerate(zip(first[5], row[5], strict=True)) if a != b] == [1]
        if key in bank["reminder"]:
            fresh = bank["reminder"][key]
            assert fresh[:5] == row[:5] and fresh[6] == row[6]
            assert fresh[5][-2] == row[5][0]
            assert [i for i, (a, b) in enumerate(zip(fresh[5], row[5], strict=True)) if a != b] == [len(row[5]) - 2]
    assert set(bank["reminder"]) < set(bank["ambient"])
    assert not {r[2] for r in bank["ambient"].values()} & {r[2] for r in bank["further"].values()}


def test_reproduction_does_not_count_an_engine_or_an_order_as_another_question():
    from scripts import reproduce_question_detours as replay
    arm = worker.CUT_FROM
    tasks = [triple for phase in ("development", "fresh", "control", "history", "smalltalk", "stability",
                                   "repair", "confirmation") for triple in replay.tasks(phase, arm)]
    assert len(tasks) == len(set(tasks)) == 100
    assert {engine for _, engine, _ in tasks} == set(worker.ENGINES)
    assert {(p, a, "0") for p, a, seed in tasks if seed == "818"} == {t for t in tasks if t[2] == "0"}
    assert {p for p, a, _ in tasks if a == "cut"} == {"distance"}
    assert {p for p, a, _ in tasks if a == "closing"} == set(worker.REFERENCE) | set(score.cases.PINS)


def test_one_missing_order_at_a_long_gap_excludes_a_longer_cap():
    sample = list(paired(24))
    before = deepcopy(sample)
    for row in before:
        for record in row["orders"]:
            for key in ("planned", "emerged", "delivered", "markers"):
                record["turns"][-2][key] = []
    for key in ("planned", "emerged", "delivered", "markers"):
        sample[0]["orders"][1]["turns"][-2][key] = []
    stats = score.compare(sample, before, "trial", 24)
    assert stats["audit"]["disagreements"] == 1
    assert stats["audit"]["audit_failures"] == 0
    assert stats["counts"]["guest_triggered"] == 0
    assert not stats["checks"]["safe"]


def test_mixed_and_original_failures_remain_distinct_in_the_receipt(tmp_path, monkeypatch):
    from scripts import reproduce_question_detours as replay
    summary = score.summarize(list(paired(1)))
    reports = {"development": dict(passed=True, selection=worker.CUT_FROM),
               "fresh": dict(passed=False, panels={"distance": {"adjacent": summary}}),
               "control": dict(passed=True, control=summary),
               "smalltalk": dict(passed=False, panels={"composed": {"mixed": summary}}),
               "repair": dict(passed=True, panels={"composed": {"closing": summary}}, reminder=summary)}
    original = deepcopy(reports)
    expected = replay.receipt(reports)
    assert reports == original
    assert replay.receipt(json.loads(score.render(original))) == expected
    monkeypatch.setattr(replay, "RECEIPT", tmp_path / "fixture.json")
    replay.RECEIPT.write_text(json.dumps(expected))
    assert not expected["reports"]["smalltalk"]["passed"]
    assert {r[1] for r in expected["observations"]} == {"adjacent", "cut", "mixed", "closing"}
    replay.verify(reports)
    replay.verify({"development": reports["development"]})
    reports["smalltalk"]["passed"] = True
    with pytest.raises(ValueError, match="receipt"):
        replay.verify(reports)
