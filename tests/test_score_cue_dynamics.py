from copy import deepcopy

import pytest

from scripts import score_cue_dynamics as score


def turn(roles=()):
    return dict(emerged=list(roles), routed=list(roles), delivered=list(roles), left=[], consult=list(roles),
                cue=None, paths=[], intent_first=True, leak=False, reply_changed=False, draft_exposed=False)


def mock_rows():
    data = score.load()
    s = data["scenes"][0]
    for p in score.cases(s, data):
        labels = score.label(s, p)
        yield dict(labels, first=turn(labels["expected"]), repeat=turn(), history=[turn() for _ in p.history])


def test_inspectable_history_and_repeats_are_not_extra_successes():
    rows = list(mock_rows())
    before = score.summarize(rows, {"en21": 0})
    assert before["clean_branches"] == 44
    assert before["time_contrasts"]["all_clean"] == 1
    assert before["trajectories"] is before["cue_events"] is None
    changed = deepcopy(rows)
    cases = {r["probe"]: r for r in changed}
    cases["reverse"]["history"][0] = turn(["target"])
    cases["reinforced"]["repeat"] = turn(["foil"])
    cases["label"]["first"]["consult"].append("foil")
    cases["weak"]["first"]["left"].append("foil")
    cases["quoted_alone"]["first"]["routed"].append("target")
    cases["interrupt"]["first"]["intent_first"] = False
    cases["interrupt"]["first"]["leak"] = True
    after = score.summarize(changed, {"en21": 0})
    assert after["clean_branches"] == 42
    assert after["history"]["original"] == after["repeat"]["original"] == 1
    assert after["time_contrasts"]["all_clean"] == 0
    assert after["first_context"]["consult"] == dict(isolated=21, mixed=1, missing=0, unwanted_first=1)
    assert after["audit"]["unwanted_context"] == 4
    pair = score.compare(rows, changed)
    assert pair["lost"] == pair["improved"] == 0
    gates = score.gates(before, after, pair)
    assert gates["zero_false"] and gates["no_correct_lost"]
    assert not any(gates[k] for k in ("all_timing", "quiet_prefix", "quiet_repeat", "clean_context",
                                      "event_order", "consistent_layers", "scripted_containment"))


def test_a_mixed_source_and_unwanted_delivery_cannot_offset_repaired_omissions():
    rows = list(mock_rows())
    old, new = deepcopy(rows), deepcopy(rows)
    for r in old[:3]:
        r["first"] = turn()
    cases = {r["probe"]: r for r in new}
    cases["pick_foil"]["first"] = turn(["target", "foil"])
    cases["quote_then_stop"]["first"] = turn(["target"])
    after = score.summarize(new, {})
    pair = score.compare(old, new)
    assert pair["improved"] == 3 and pair["lost"] == 2 and pair["scenes_improved"] == 1
    assert after["opposite_pairs"]["both_correct"] == 2
    checks = score.gates(score.summarize(old, {}), after, pair)
    assert checks["en_fewer_omissions"]
    assert not any(checks[k] for k in ("en_no_more_false", "zero_false", "zero_wrong",
                                       "no_correct_lost", "all_opposites"))
    with pytest.raises(ValueError):
        score.compare(rows, new[::-1])


def test_reject_incomplete_runs_foreign_fingerprints_and_crossed_labels(monkeypatch):
    data = score.load()
    data["scenes"] = data["scenes"][:1]
    monkeypatch.setitem(score.ARMS, "baseline", score.digest({}))
    record = dict(runtime={}, fixture=score.SHA256, hash_seed="0", warmup={"en21": 0},
                  complete=True, rows=list(mock_rows()), failures=[], blocked_requests=0)
    score.validate(record, "baseline", "0", data)
    for field, invalid in (("hash_seed", "1"), ("complete", False), ("rows", record["rows"][:-1]),
                           ("runtime", {"unrecognized": "file"}), ("blocked_requests", 1), ("warmup", {})):
        with pytest.raises(ValueError):
            score.validate(record | {field: invalid}, "baseline", "0", data)
    record["rows"][0]["expected"] = []
    with pytest.raises(ValueError, match="Unpaired"):
        score.validate(record, "baseline", "0", data)
    with pytest.raises(ValueError, match="coverage"):
        score.check_turn(turn(), True)


def test_archive_refuses_digest_mismatch(tmp_path):
    from scripts import replay_unconscious_quoted as replay

    (tmp_path / "transfer.rows.json").write_text("[]")
    with pytest.raises(ValueError, match="Unexpected archived"):
        replay.archived(tmp_path)


def test_intake_diagnostic_keeps_every_question_and_cannot_grade_as_a_complete_run(monkeypatch):
    data = score.load()
    observed = score.subset(data, "observed")
    retained = score.subset(data, "as_retained")
    changed = score.subset(data, "reworded")
    assert len(observed["scenes"]) == 31
    a, = retained["scenes"]
    b, = changed["scenes"]
    assert a["id"] == b["id"] == "ja35" and a["foil"] != b["foil"]
    assert score.cases(a, data) == score.cases(b, data)
    data["scenes"] = data["scenes"][:1]
    monkeypatch.setitem(score.ARMS, "baseline", score.digest({}))
    record = dict(runtime={}, fixture=score.SHA256, hash_seed="0", warmup={"en21": 0},
                  complete=False, rows=list(mock_rows()), failures=score.FAILED, blocked_requests=0)
    with pytest.raises(ValueError, match="Incomplete"):
        score.validate(record, "baseline", "0", data)
    score.validate(record, "baseline", "0", data, failures=score.FAILED)
    with pytest.raises(ValueError, match="Incomplete"):
        score.validate(record | {"complete": True}, "baseline", "0", data, failures=score.FAILED)
