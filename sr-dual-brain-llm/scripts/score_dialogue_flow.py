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


def captures(directory, panel, arm, *, experiment=study):
    inventory = experiment.scheduled(panel)
    rows = [grade.read_capture(directory, panel, arm, seed, experiment.ENGINES[arm],
                               experiment.fixture(panel), inventory) for seed in grade.SEEDS]
    return rows[0], [grade.digest(group) for group in rows]


def _asked_by_other(probe):
    return "_other_" in probe or "_nested_" in probe or probe in {"to_other", "third_party"}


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


def tally(rows):
    # A third-party probe must be quiet even if only one order emits.
    # 'return' has a third-party question followed by a valid personal one.
    stats = Counter(missed_positive_paths=0, positive_paths=0, missing_deliveries=0,
                    wrong_deliveries=0, extra_deliveries=0, other_paths=0,
                    other_paths_triggered=0, other_questions=0, other_questions_triggered=0,
                    unwanted_plans=0)
    for row in rows:
        probe = row["probe"]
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
    return stats


def ownership(rows):
    idx = {(row["scene"], row["probe"]): row for row in rows}
    return dict(counts=tally(rows), identical_last=_pair_counts(idx, cases.LINKED),
                pairs={f: _pair_counts(idx, (f,)) for f in cases.FAMILIES})


def matched(left, right):
    """Compare only observable pairs. A new successful deposit is not a recovery."""
    pairs = [(a, b) for a, b in zip(left, right, strict=True) if _observed(a) and _observed(b)]
    summary = {}
    for key, index in (("before", 0), ("after", 1)):
        rows = [pair[index] for pair in pairs]
        stats = tally(rows)
        summary[key] = dict(clean=sum(map(grade.clean, rows)), **stats)
    return dict(observed=len(pairs), **summary, changes=grade.compare(left, right))


def admission_control(directory, data):
    noun, hashes = captures(directory, "flow", "noun")
    old, linked = data["voice"], data["linked"]
    same = [a == b for a, b in zip(old, noun, strict=True) if _observed(a)]
    newly = [r for before, r in zip(old, noun, strict=True) if not _observed(before) and _observed(r)]
    comparison = matched(noun, linked)
    checks = dict(replicated=len(set(hashes)) == 1, common=len(same) == 540 and all(same),
                  added=len(newly) == 36 and all(r["scene"] == "ja1308" for r in newly),
                  coverage=comparison["observed"] == 576,
                  no_loss=comparison["changes"]["losses"] == 0,
                  improvement=comparison["after"]["missing_deliveries"] < comparison["before"]["missing_deliveries"])
    return dict(hashes=hashes, identical=sum(same), newly_observed=len(newly), comparison=comparison,
                checks=checks, passed=all(checks.values()))


def reset_control(directory, panel, linked):
    rows, hashes = captures(directory, panel, "reset")
    comparison = matched(rows, linked)
    checks = dict(replicated=len(set(hashes)) == 1, coverage=comparison["observed"] == len(rows),
                  no_loss=comparison["changes"]["losses"] == 0)
    pairs = {}
    if panel == "corrected":
        checks["same_replay"] = rows == linked
    else:
        for lang in ("en", "ja"):
            before, after = [ownership([r for r in group if r["scene"].startswith(lang)])["identical_last"]
                             for group in (rows, linked)]
            pairs[lang] = dict(before=before, after=after)
            checks[lang] = before["observed"] == after["observed"] == 32 and before["clean"] < after["clean"]
        # The linked reader may change a split or a switched owner, never
        # a single-turn item or a control without an eligible introduction.
        unchanged = ("before_", "after_", "aside_", "plain", "delayed", "veto", "absent",
                     "orphan", "broken", "conflicting", "uncertain", "fragment", "reported_intro", "switch")
        checks["unrelated"] = all(a == b for a, b in zip(rows, linked, strict=True)
                                  if a["probe"].startswith(unchanged))
    return dict(hashes=hashes, comparison=comparison, pairs=pairs, checks=checks, passed=all(checks.values()))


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
    checks["no_regression"] = not differences["linked"]["losses"]
    checks["delivery_audit"] = not any(final["counts"][key] for key in ("audit_failures", "disagreements", "repeat"))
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
            local = summary["local"]["languages"][lang]
            paired = matched(*([r for r in data[arm] if r["scene"].startswith(lang)]
                               for arm in ("voice", "linked")))
            checks[lang + "_gain"] = (paired["after"]["clean"] > paired["before"]["clean"]
                                      and paired["after"]["missing_deliveries"] < paired["before"]["missing_deliveries"])
            checks[lang + "_context"] = (result["ownership"]["identical_last"]["clean"]
                                          > local["ownership"]["identical_last"]["clean"])
    failures = [f'{r["scene"]}/{r["probe"]}' for r in data["linked"]
                if not _observed(r) or not grade.clean(r)]
    additional = dict(reset=reset_control(directory, panel, data["linked"]))
    if panel == "flow":
        additional["admission"] = admission_control(directory, data)
    if panel in cases.NEW:
        additional["matched"] = matched(data["voice"], data["linked"])
    return dict(summary=summary, changes=differences, checks=checks, failed_paths=failures,
                controls=additional, passed=all(checks.values()))


def guard_results(directory, arm, *, experiment=study):
    guards = {}
    for p in cases.PROTECTED:
        rows, hashes = captures(directory, p, arm, experiment=experiment)
        guards[p] = dict(paths=len(rows), hashes=hashes, archived=ARCHIVED_ROWS[p],
                         unchanged=all(h == ARCHIVED_ROWS[p] for h in hashes))
    return guards


def score(directory):
    reports = {p: panel_score(directory, p) for p in study.SCHEDULES}
    guards = guard_results(directory, "linked")
    passed = all(x["passed"] for x in reports.values()) and all(x["unchanged"] for x in guards.values())
    controls_passed = all(info["passed"] for result in reports.values()
                          for name, info in result["controls"].items() if name != "matched")
    return dict(panels=reports, guards=guards, runtimes=study.ENGINES, fixtures=study.SCHEDULES,
                controls_passed=controls_passed, passed=passed and controls_passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
