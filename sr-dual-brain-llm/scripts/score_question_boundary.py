#!/usr/bin/env python3
"""Check punctuation effects, history dependence and exact replay retention."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_question_boundary as study
import score_question_owner as prior

flow, grade = prior.flow, prior.grade


def arms(panel):
    if panel in prior.PANELS:
        return (*study.previous.ENGINES, "clause")
    if panel in study.EXTRA:
        return ("voice", "owner", "clause", "isolated") if panel == "courtesy" else ("voice", "owner", "clause")
    raise ValueError(panel)


def compare_pause(left, right):
    """Fixed order, probes, labels and repeats. Missing is never agreement."""
    counts = dict(observed=0, identical_delivery=0, identical_observation=0, restored=0, lost=0)
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("scene", "probe", "gold")):
            raise ValueError("Unpaired conditions")
        if any(row["orders"][0]["refused"] for row in (a, b)):
            continue
        counts["observed"] += 1
        counts["identical_observation"] += a == b
        counts["identical_delivery"] += all(
            t["delivered"] == u["delivered"]
            for x, y in zip(a["orders"], b["orders"], strict=True)
            for t, u in zip(x["turns"], y["turns"], strict=True))
        counts["restored"] += not grade.clean(a) and grade.clean(b)
        counts["lost"] += grade.clean(a) and not grade.clean(b)
    return counts


def transfer_gates(result):
    checks, summary = result["checks"], result["summary"]
    for lang in ("en", "ja"):
        end = summary["clause"]["languages"][lang]
        control = summary["isolated"]["languages"][lang]
        for arm in ("voice", "owner"):
            old = summary[arm]["languages"][lang]
            checks[lang + "_gain_" + arm] = (end["clean"] > old["clean"] and
                end["scheduled"] - end["delivered"] < old["scheduled"] - old["delivered"])
        old, new = (x["ownership"]["identical_last"] for x in (control, end))
        checks[lang + "_context"] = old["observed"] == new["observed"] == 32 and old["clean"] < new["clean"]


def panel_score(panel, data, hashes):
    result = prior.compare(panel, data, candidate="clause")
    checks = result["checks"]
    result["hashes"] = hashes
    checks["replicated"] = all(len(set(group)) == 1 for group in hashes.values())
    if panel == "courtesy":
        transfer_gates(result)
    if panel in ("possession", "only"):
        missed = set(prior.invalid(data["owner"]))
        checks["owner_replay"] = (len(missed) == (5 if panel == "possession" else 4)
                                    and missed.isdisjoint(result["failed_paths"]))
    result["passed"] = all(checks.values())
    return result


def score(directory, earlier, history):
    panels, paired = {}, {}
    for panel in (*prior.PANELS, *study.EXTRA):
        data, hashes = {}, {}
        for arm in arms(panel):
            folder = earlier if panel in prior.PANELS and arm != "clause" else directory
            data[arm], hashes[arm] = flow.captures(folder, panel, arm, experiment=study)
        panels[panel] = panel_score(panel, data, hashes)
        if panel in ("courtesy", "unmarked"):
            paired[panel] = data
    pause = {arm: compare_pause(paired["courtesy"][arm], paired["unmarked"][arm]) for arm in arms("unmarked")}
    guards = flow.guard_results(directory, "clause", experiment=study)
    # The 480-row legacy recorder covers only a subset of the engine.
    # Its instrumented files are unchanged since owner. All ten scripted
    # panels and all worker runs additionally require the full engine pin.
    previous = prior.historical(history, "clause", engines=study.ENGINES,
                                literal_pins={"clause": prior.LITERAL["owner"]})
    passed = (all(x["passed"] for x in panels.values()) and all(x["unchanged"] for x in guards.values())
              and all(x["match"] for x in previous.values()) and pause["clause"]["identical_delivery"] == 576)
    return dict(panels=panels, punctuation=pause, guards=guards, historical=previous, runtimes=study.ENGINES,
                fixtures={p: study.fixture(p) for p in panels}, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("earlier", type=Path, help="Reuse the seven pre-boundary sets of comparison captures")
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    report = score(args.directory, args.earlier, args.history)
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if report["passed"] else 1)
