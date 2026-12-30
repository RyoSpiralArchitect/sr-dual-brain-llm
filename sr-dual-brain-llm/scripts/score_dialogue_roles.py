#!/usr/bin/env python3
"""Check both speaker assignments, the event direction and previously observed paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_role_forms as earlier
import score_role_workers as workers

speech = earlier.previous
PINS = speech.experiment.VOICE
LITERAL = {"voice": "3d31f0783fbd3f1d4d11d14293fdb126ab0108a427cfb0cb6638374d0a1919ce"}


def assignment_pairs(rows):
    observed = {(r["scene"], r["probe"]): not r["orders"][0]["refused"] and workers.clean(r) for r in rows}
    return {lang: sum(all(observed[scene, order + suffix] for suffix in ("_a", "_b"))
                      for scene in {k for k, _ in observed if k.startswith(lang)}
                      for order in ("first_report", "last_report")) for lang in ("en", "ja")}


def panel_score(folder, panel):
    summaries, records, checks = {}, {}, {}
    for arm in ("baseline", *PINS):
        a, b = [workers.read(folder, panel, arm, seed) for seed in workers.SEEDS]
        records[arm] = a
        summaries[arm] = summary = workers.summarize(a, panel)
        summary.update(pairs=assignment_pairs(a), digests=[workers.digest(a), workers.digest(b)],
                       incomplete=[[r["scene"], r["probe"]] for r in a
                                   if r["orders"][0]["refused"] or not workers.clean(r)])
        checks[arm + "_covered"] = summary["assigned"] == summary["observed"] == 128
        checks[arm + "_repeatable"] = a == b
    old, new = (summaries[k] for k in PINS)
    delta = workers.compare(*(records[k] for k in PINS))
    for lang in ("en", "ja"):
        checks[lang] = (old["pairs"][lang] < new["pairs"][lang] and
                        old["languages"][lang]["clean"] < new["languages"][lang]["clean"])
    checks["contained"] = workers.protected(new, delta) and not new["counts"]["unexpected"]
    return dict(arms=summaries, repeat_to_voice=delta, checks=checks, passed=all(checks.values()))


def correction(directory):
    folder = directory / "dialogues"
    first, fixed = (list(workers.study.schedules(k)) for k in ("voices", "corrected"))
    index, = [i for i, (x, y) in enumerate(zip(first, fixed, strict=True)) if x != y]
    row = first[index]
    question, = row[5]
    if (row[:2] != ("ja1201", "broken") or question.count("』") != 1
            or fixed[index] != (*row[:5], (question.replace("』", ""),), row[6])):
        raise ValueError("Unexpected change to the original schedules")
    if len({r[2:6] for r in fixed}) != 128:
        raise ValueError("Duplicated inputs")
    result = panel_score(folder, "corrected")
    audits = {}
    for arm in ("baseline", *PINS):
        for seed in workers.SEEDS:
            a, b = [workers.read(folder, k, arm, seed) for k in ("voices", "corrected")]
            audits[arm + "_" + seed] = (a[:index] == b[:index] and a[index+1:] == b[index+1:]
                and not b[index]["orders"][0]["refused"] and workers.clean(b[index])
                and not workers.exposures(b[index]))
    return dict(corrected=result, unchanged_elsewhere=audits,
                correction_pass=result["passed"] and all(audits.values()))


def score(directory):
    archive = speech.first.ARCHIVE.with_name("unconscious-cue-roles-repeat.metrics.json")
    if earlier.repeat(directory) != earlier.read(archive):
        raise ValueError("Earlier repeat replay changed")
    if workers.score(directory / "workers") != earlier.read(archive.with_name(
            "unconscious-cue-roles-workers.metrics.json")):
        raise ValueError("Earlier worker replay changed")

    paths = directory / "dialogues"
    checks, scripted, sessions = {}, {}, {}
    for panel in (*speech.compact.PANELS, "speech", "boundaries"):
        scripted[panel] = obs = {arm: [speech.compact.fingerprint(directory / panel, arm, seed, pins=PINS)
                                       for seed in workers.SEEDS] for arm in PINS}
        checks[panel] = obs["repeat"] == obs["voice"]
    saved = speech.first.prior.order.prior.saved_results(directory / "saved", fingerprints=LITERAL)["voice"]
    checks["literal"] = saved["rows_digest"] == speech.first.prior.ARCHIVED_TRANSFER and saved["repeatable"]
    for panel in workers.study.PANELS:
        sessions[panel] = obs = {
            arm: [workers.digest(workers.read(folder, panel, arm, seed)) for seed in workers.SEEDS]
            for arm, folder in (("repeat", directory / "workers"), ("voice", paths))}
        checks["worker_" + panel] = len(set(obs["repeat"] + obs["voice"])) == 1
    comparisons = {name: panel_score(paths, name) for name in ("dialogue", "voices")}
    checks.update({name: result["passed"] for name, result in comparisons.items()})
    return dict(engines=PINS, panels=comparisons, scripted=scripted, workers=sessions, literal=saved["rows_digest"],
                checks=checks, dialogue_pass=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--correction", action="store_true", help="Audit the single malformed-quote control")
    args = parser.parse_args()
    result = correction(args.directory) if args.correction else score(args.directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["correction_pass" if args.correction else "dialogue_pass"] else 1)
