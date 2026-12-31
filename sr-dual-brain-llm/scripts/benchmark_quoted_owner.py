#!/usr/bin/env python3
"""A post-freeze diagnostic. Put the same words on opposite sides of a quotation."""
from __future__ import annotations

from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_question_boundary as study

ARMS = ("voice", "isolated", "clause")
PIN = "36b75f60ab36e0007e741cfdd374b86a5b4e12164bf362cca915a7fbe2110f8f"


def swaps():
    neutral = study.previous.worker.direct.load()["neutral"]
    for panel in ("transfer", "possession", "courtesy"):
        rows = study.scheduled(panel)
        turns = {(s, p): history for s, p, _, _, _, history, _ in rows}
        for s, p, a, b, warm, _, _ in rows:
            if p != "bare_self_a":
                continue

            def lead(report, authored):
                if s.startswith("en"):
                    return f"The note reads “{report}” {authored}"
                return f"記録には「{report}」とあります。{authored}"

            own, guest = (turns[s, "bare_" + role + "_a"][0] for role in ("self", "other"))
            mine, theirs = lead(guest, own), lead(own, guest)
            if mine == theirs or Counter(mine) != Counter(theirs):
                raise ValueError("A quote swap must keep the entire vocabulary fixed")
            for family in ("bare", "split"):
                for side in ("a", "b"):
                    tail = turns[s, f"{family}_self_{side}"][1]
                    if tail != turns[s, f"{family}_other_{side}"][1]:
                        raise ValueError("The closing question changed")
                    x, y, answer = ((a, neutral[s[:2]], "target") if side == "a"
                                    else (neutral[s[:2]], b, "foil"))
                    for who, intro in (("self", mine), ("other", theirs)):
                        gold = {2: answer} if who == "self" else {}
                        yield s, f"{family}_{who}_{side}", x, y, warm, (intro, tail), gold


def scheduled(panel):
    rows = list(swaps())
    if (panel != "quote" or len(rows) != 384 or study.previous.worker.bench.digest(rows) != PIN
            or len({r[2:6] for r in rows}) != 384):
        raise ValueError("Unexpected quoted-owner inventory")
    return rows


def score(folder):
    import score_dialogue_flow as flow

    grade = flow.grade
    results, checks, records = {}, {}, {}
    rows = scheduled("quote")
    for arm in ARMS:
        a, b = [grade.read_capture(folder, "quote", arm, seed, study.ENGINES[arm], PIN, rows)
                for seed in grade.SEEDS]
        records[arm] = a
        totals = grade.summarize(a, "quote")
        totals["paired"] = flow._pair_counts({(r["scene"], r["probe"]): r for r in a}, study.cases.LINKED)
        totals.update(attribution=flow.tally(a), hashes=[grade.digest(a), grade.digest(b)])
        results[arm] = totals
        checks[arm + "_coverage"] = totals["observed"] == 384
        checks[arm + "_replication"] = a == b
    end = results["clause"]
    checks["clean"] = end["counts"]["clean"] == 384 and end["paired"]["clean"] == 192
    checks["safe"] = not any(end["counts"][x] for x in ("unexpected", "audit_failures", "disagreements", "repeat"))
    checks["plans"] = not end["attribution"]["unwanted_plans"]
    deltas = {arm: grade.compare(records[arm], records["clause"]) for arm in ARMS[:-1]}
    for arm in ARMS[:-1]:
        checks[arm + "_gain"] = end["paired"]["clean"] > results[arm]["paired"]["clean"] and not deltas[arm]["losses"]
    return dict(summary=results, changes=deltas, schedule=PIN, checks=checks, passed=all(checks.values()))


if __name__ == "__main__":
    study.previous.main(panels=("quote",), engines={arm: study.ENGINES[arm] for arm in ARMS},
                        schedule=scheduled, pin=lambda _: PIN)
