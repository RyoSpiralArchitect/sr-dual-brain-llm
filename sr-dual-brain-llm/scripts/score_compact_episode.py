#!/usr/bin/env python3
"""Compare every scripted observation around the prefrontal length decision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_episode_direction as previous
from benchmark_unconscious_cue_dynamics import digest

PINS = previous.experiment.COMPACT
LITERAL = {"direction": previous.LITERAL["direction"],
           "compact": "a99fa0fdefd10c395e1c666480cfc855ae6d43b13d71d537180b624b4e76c33d"}
PANELS = ("context", "fresh", "returns", "roles", "transfer", "same_word", "new_words", "direction")


def fingerprint(folder, arm, seed, *, pins=PINS):
    data = previous.word.grade.read(folder / f"{arm}.{seed}.json")
    runtime = data.pop("runtime")
    if (digest(runtime) != pins[arm] or data["hash_seed"] != seed or data["complete"] is not True
            or type(data["blocked_requests"]) is not int or data["blocked_requests"] != 0
            or data.pop("arm", arm) != arm):
        raise ValueError(f"Unverified replay for {folder.name}")
    return digest(data)


def score(directory):
    archive = previous.first.ARCHIVE.with_name("unconscious-cue-roles-direction.metrics.json")
    if previous.score(directory) != previous.word.grade.read(archive):
        raise ValueError("Earlier direction study changed")
    observations = {p: {arm: {s: fingerprint(directory / p, arm, s) for s in previous.first.SEEDS}
                        for arm in PINS} for p in PANELS}
    checks = {p: a["direction"] == a["compact"] for p, a in observations.items()}
    raw = previous.first.prior.order.prior.saved_results(directory / "saved", fingerprints=LITERAL)
    literal = {k: v["rows_digest"] for k, v in raw.items()}
    checks["literal"] = all(v["rows_digest"] == previous.first.prior.ARCHIVED_TRANSFER and v["repeatable"]
                            for v in raw.values())
    return dict(observations=observations, engines=PINS, checks=checks, literal=literal,
                scripted_unchanged=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["scripted_unchanged"] else 1)
