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
    comparisons = {name: panel_score(paths, name) for name in workers.study.DIALOGUE}
    checks.update({name: result["passed"] for name, result in comparisons.items()})
    return dict(engines=PINS, panels=comparisons, scripted=scripted, workers=sessions, literal=saved["rows_digest"],
                checks=checks, dialogue_pass=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["dialogue_pass"] else 1)
