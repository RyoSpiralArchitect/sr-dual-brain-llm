"""A newly successful lexical match alone cannot pass the recovery study."""

from copy import deepcopy

import pytest

from scripts import reproduce_question_recovery as replay

study = replay.study


def test_removing_the_confirming_turn_only_changes_one_input():
    removal = study.scheduled("removed")
    ordinary = [r for r in study.scheduled("returning") if r[1].startswith("2_")]
    assert len(removal) == len(ordinary) == 72
    for a, b in zip(removal, ordinary, strict=True):
        assert a[:5] == b[:5] and a[6] == b[6]
        assert [i for i, (x, y) in enumerate(zip(a[5], b[5], strict=True)) if x != y] == [2]
    assert len(study.scheduled("interruption")) == 288
    assert len(study.scheduled("returning")) == 504


def example(texts, gold, self_stage="signalled"):
    steps = study.worker.gold_steps(texts, gold)
    turns = [
        dict(
            planned=x[:],
            emerged=x[:],
            delivered=x[:],
            markers=x[:],
            consults=1,
            draft=False,
            leaked=False,
            reasons=[],
            before=dict(owner="none", gap=0, target="present", foil="present", stage="none"),
        )
        for x in steps
    ]
    turns[-2]["before"].update(
        owner="self" if gold else "other", gap=len(texts) - 2, stage=self_stage if gold else "none"
    )
    return dict(refused=False, sixth=None, turns=turns)


def test_same_number_of_hits_can_hide_a_lost_owner():
    pair = []
    for scene, probe, a, b, warm, texts, gold in study.scheduled("returning"):
        if not probe.startswith("4_resume"):
            continue
        r = example(texts, gold)
        pair.append(
            dict(scene=scene, probe=probe, orders=[r, deepcopy(r)], gold=study.worker.gold_steps(texts, gold))
        )
        if len(pair) == 2:
            break
    assert replay.detail(pair)["self_stages"]["delivered_signalled"] == 1
    for order in pair[0]["orders"]:
        order["turns"][-2]["before"].update(owner="none", stage="none")
    observed = replay.detail(pair)
    assert observed["counts"]["delivered"] == observed["self_stages"]["delivered_none"] == 1
    assert observed["counts"]["owner_at_return"] == 1


def test_inconsistent_second_seed_trace_is_rejected(monkeypatch, tmp_path):
    panel = "removed"
    row = study.scheduled(panel)[0]
    sample = example(row[5], row[6])
    values = [
        dict(
            scene=row[0],
            probe=row[1],
            orders=[sample, deepcopy(sample)],
            gold=study.worker.gold_steps(row[5], row[6]),
        )
    ]

    def read(directory, panel, arm, seed, *args):
        data = deepcopy(values)
        if seed == "818":
            data[0]["orders"][1]["turns"][-2]["before"]["stage"] = "unverified"
        return data

    monkeypatch.setattr(replay.grade, "read_capture", read)
    with pytest.raises(ValueError, match="attribution trace"):
        replay.read(tmp_path, panel, "dormant")
