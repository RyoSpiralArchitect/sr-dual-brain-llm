#!/usr/bin/env python3
"""Compare question owners under a second freeze. Keep the failed first results separate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_question_owner as study
import score_compact_episode as scripted
import score_cue_dynamics as saved
import score_dialogue_flow as flow

grade = flow.grade
PANELS = ("corrected", "flow", "transfer", "single", "swaps", "possession", "only")
ORIGINAL = Path(__file__).resolve().parents[2] / "docs/benchmarks/unconscious-cue-roles-dialogue.metrics.json"
LITERAL = {
    "linked": "48b38f3fcc1d109db277c6992d9c51f14ed99e4c304c89b4a2844505a335e227",
    "owner": "9f2fd8fd0682ba6c6eb63766bf5c8f93de0e42c444859444739ccfefe0ff7653",
}


def historical(folder, arm, *, engines=study.ENGINES, literal_pins=LITERAL):
    """Check all scripted returns and rescore both copies of the 480 literal paths."""
    prior = study.cases.read_pinned(ORIGINAL, "f8dd3f23ae9d487b07c191a93af9295e5eb440cd75ab985439c719a153c5a39e")
    result = {}
    for panel, baseline in prior["scripted"].items():
        hashes = [scripted.fingerprint(folder / panel, arm, seed, pins=engines) for seed in grade.SEEDS]
        result[panel] = dict(observed=hashes, previous=baseline["voice"], match=hashes == baseline["voice"])
    literal = saved.saved_results(folder / "saved", fingerprints={arm: literal_pins[arm]})[arm]
    result["literal"] = dict(observed=literal["rows_digest"], previous=prior["literal"],
                             match=literal["repeatable"] and literal["rows_digest"] == prior["literal"])
    return result


def summarize(rows, panel):
    result = grade.summarize(rows, panel)
    result["attribution"] = flow.tally(rows)
    if panel == "swaps":
        result["cross"] = {}
        for kind in ("from", "whose"):
            for who in ("self", "other", "nested"):
                group = [r for r in rows if r["scene"].endswith("_" + kind)
                         and r["probe"].split("_")[1] == who and not r["orders"][0]["refused"]]
                result["cross"][kind + "_" + who] = dict(observed=len(group), clean=sum(map(grade.clean, group)))
    elif panel != "corrected":
        result.update({k: v for k, v in flow.ownership(rows).items() if k != "counts"})
        for lang, group in result["languages"].items():
            group["ownership"] = flow.ownership([r for r in rows if r["scene"].startswith(lang)])
    return result


def invalid(rows):
    return [f'{r["scene"]}/{r["probe"]}' for r in rows if r["orders"][0]["refused"] or not grade.clean(r)]


def compare(panel, data, *, candidate="owner"):
    summary = {k: summarize(rows, panel) for k, rows in data.items()}
    revised = summary[candidate]
    checks, changes = {}, {}
    for arm, totals in summary.items():
        # Preserve the recorded pre-flow refusal. It is not a successful silence.
        refused = [(r["scene"], r["probe"]) for r in data[arm] if r["orders"][0]["refused"]]
        if panel == "flow" and arm == "voice":
            checks["original_refusals"] = len(refused) == 36 and all(s == "ja1308" for s, _ in refused)
        else:
            checks[arm + "_covered"] = not refused
        if arm != candidate:
            delta = changes[arm] = flow.matched(data[arm], data[candidate])
            checks[arm + "_retained"] = (delta["observed"] == totals["observed"]
                                           and not delta["changes"]["losses"])
    checks["exposure"] = not any(revised["counts"][key] for key in
                                 ("unexpected", "audit_failures", "repeat", "disagreements"))
    checks["selection"] = not any(revised["attribution"][key] for key in (
        "unwanted_plans", "wrong_deliveries", "extra_deliveries", "other_questions_triggered"))
    if panel == "swaps":
        checks["all_cells"] = all(x["clean"] == x["observed"] == 16 for x in revised["cross"].values())
    if panel == "corrected":
        checks["original"] = grade.digest(data["voice"]) == flow.ARCHIVED_ROWS[panel]
        checks["rescued"] = changes["voice"]["changes"]["gains"] == 12 and revised["counts"]["clean"] == 128
    if panel == "possession":
        for lang, after in revised["languages"].items():
            before = summary["linked"]["languages"][lang]
            checks[lang + "_gain"] = (after["clean"] > before["clean"] and
                after["ownership"]["counts"]["missing_deliveries"] < before["ownership"]["counts"]["missing_deliveries"])
    return dict(summary=summary, changes=changes, checks=checks, failed_paths=invalid(data[candidate]))


def panel_score(directory, panel):
    data, hashes = {}, {}
    for arm in study.ENGINES:
        data[arm], hashes[arm] = flow.captures(directory, panel, arm, experiment=study)
    result = compare(panel, data)
    result["hashes"] = hashes
    result["checks"]["replicated"] = all(len(set(group)) == 1 for group in hashes.values())
    result["passed"] = all(result["checks"].values())
    return result


def score(directory, history):
    panels = {p: panel_score(directory, p) for p in PANELS}
    guards = flow.guard_results(directory, "owner", experiment=study)
    previous = historical(history, "owner")
    passed = (all(x["passed"] for x in panels.values()) and all(x["unchanged"] for x in guards.values())
              and all(x["match"] for x in previous.values()))
    return dict(panels=panels, guards=guards, historical=previous, runtimes=study.ENGINES,
                fixtures={p: study.fixture(p) for p in PANELS}, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    report = score(args.directory, args.history)
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if report["passed"] else 1)
