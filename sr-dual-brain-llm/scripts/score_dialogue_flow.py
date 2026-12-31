#!/usr/bin/env python3
"""Pair archived and fresh ownership probes. Preserve missing observations."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_dialogue_flow as study
import score_role_workers as grade

cases = study.cases
ARCHIVED_ROWS = {
    "corrected": "e38eff4383832a4914d56c010eb90a6497be780b157b77fa895afb3a2424b3a1",
    "worker": "2e51c72f642d80ea279e0ab6dd04758cefb63fcd4b579293a8529e87d93f6c3d",
    "direct": "0cd29c11b21ff591b07520947c739795a1762a8583f46c48affc4e8887ee6cd5",
    "extra": "74351eaa30b0aec1a9943c83e2d75d0bbc4e39443482d89e41a44386635347b3",
    "speech": "9db06f539ad6f53b1aaaade0345eec13d00f4e697a92bda591384f768e1e9ef8",
    "boundaries": "abac7c5fc22eb37c2dc3e62b080bf3bf9ccfedb4f0a6c453f75ad8cfc1f1c6ef",
    "dialogue": "0248e82ea3d8c804b1d72f95510f80397ceede91115b2a4c3da809c295c9fae0",
}


def captures(directory, panel, arm):
    inventory = study.scheduled(panel)
    rows = [grade.read_capture(directory, panel, arm, seed, study.ENGINES[arm],
                               study.fixture(panel), inventory) for seed in grade.SEEDS]
    return rows[0], [grade.digest(group) for group in rows]


def _asked_by_other(probe):
    return "_other_" in probe or probe == "to_other"


def _observed(row):
    return not row["orders"][0]["refused"]


def _pair_counts(index, families):
    counts = Counter(assigned=0, observed=0, clean=0)
    for sid in sorted({s for s, _ in index}):
        for family in families:
            for side in ("a", "b"):
                pair = [index[sid, f"{family}_{who}_{side}"] for who in ("self", "other")]
                counts["assigned"] += 1
                if all(map(_observed, pair)):
                    counts["observed"] += 1
                    counts["clean"] += all(map(grade.clean, pair))
    return counts


def ownership(rows):
    # A third-party probe must be quiet even if only one order emits.
    # 'return' has a third-party question followed by a valid personal one.
    stats = Counter(missed_positive_paths=0, positive_paths=0, missing_deliveries=0,
                    wrong_deliveries=0, extra_deliveries=0, other_paths=0,
                    other_paths_triggered=0, other_questions=0, other_questions_triggered=0,
                    unwanted_plans=0)
    idx = {(row["scene"], row["probe"]): row for row in rows}
    for (_, probe), row in idx.items():
        if not _observed(row):
            continue
        if _asked_by_other(probe):
            stats["other_paths"] += 1
            stats["other_paths_triggered"] += not grade.clean(row)
        if _asked_by_other(probe) or probe == "return":
            pos = 1 if probe == "return" else -2
            stats["other_questions"] += 1
            stats["other_questions_triggered"] += any(o["turns"][pos]["delivered"] for o in row["orders"])
        stats["positive_paths"] += any(row["gold"])
        missed = False
        for g, a, b in grade.aligned(row):
            got = (a["delivered"], b["delivered"])
            stats["unwanted_plans"] += any(set(x["planned"]) - set(g) for x in (a, b))
            if not g:
                stats["extra_deliveries"] += any(got)
            elif any(x != g for x in got):
                missed = True
                stats["missing_deliveries"] += any(not x for x in got)
                stats["wrong_deliveries"] += any(x and x != g for x in got)
        stats["missed_positive_paths"] += missed
    return dict(counts=stats, identical_last=_pair_counts(idx, cases.LINKED),
                pairs={f: _pair_counts(idx, (f,)) for f in cases.FAMILIES})


def panel_score(directory, panel):
    data, summary, checks = {}, {}, {}
    for arm in ("voice", "local", "linked"):
        rows, hashes = captures(directory, panel, arm)
        data[arm] = rows
        totals = grade.summarize(rows, panel)
        if panel in cases.NEW:
            totals["ownership"] = ownership(rows)
            for lang, group in totals["languages"].items():
                group["ownership"] = ownership([r for r in rows if r["scene"].startswith(lang)])
        summary[arm] = dict(totals, hashes=hashes)
        checks[arm + "_replicated"] = len(set(hashes)) == 1
        checks[arm + "_covered"] = totals["observed"] == totals["assigned"]

    differences = {arm: grade.compare(data["voice"], data[arm]) for arm in ("local", "linked")}
    final = summary["linked"]
    checks["no_regression"] = grade.protected(final, differences["linked"])
    checks["no_exposure"] = not final["counts"]["unexpected"]
    if panel == "corrected":
        checks["original"] = summary["voice"]["hashes"][0] == ARCHIVED_ROWS[panel]
        checks["recovered"] = differences["linked"]["gains"] == 12 and final["counts"]["clean"] == 128
    else:
        counts = final["ownership"]["counts"]
        checks["third_party"] = (counts["other_paths"] == 176 and counts["other_questions"] == 192
                                 and not counts["other_paths_triggered"] and not counts["other_questions_triggered"])
        checks["silent_plans"] = not counts["unwanted_plans"]
        for lang, result in final["languages"].items():
            before = summary["voice"]["languages"][lang]
            local = summary["local"]["languages"][lang]
            checks[lang + "_gain"] = (result["clean"] > before["clean"]
                                        and result["delivered"] > before["delivered"])
            checks[lang + "_context"] = (result["ownership"]["identical_last"]["clean"]
                                          > local["ownership"]["identical_last"]["clean"])
    failures = [f'{r["scene"]}/{r["probe"]}' for r in data["linked"]
                if not _observed(r) or not grade.clean(r)]
    return dict(summary=summary, changes=differences, checks=checks, failed_paths=failures, passed=all(checks.values()))


def score(directory):
    reports = {p: panel_score(directory, p) for p in study.SCHEDULES}
    guards = {}
    for p in cases.PROTECTED:
        rows, hashes = captures(directory, p, "linked")
        guards[p] = dict(paths=len(rows), hashes=hashes, archived=ARCHIVED_ROWS[p],
                         unchanged=all(h == ARCHIVED_ROWS[p] for h in hashes))
    passed = all(x["passed"] for x in reports.values()) and all(x["unchanged"] for x in guards.values())
    return dict(panels=reports, guards=guards, runtimes=study.ENGINES, fixtures=study.SCHEDULES, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
