#!/usr/bin/env python3
"""Collect one frozen controller arm in its own offline process."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from cue_dynamics_cases import SHA256, cases, load

# Digests of the same runtime file map as the literal replay. Neither
# revision names nor filesystem paths are provided to the controller.
ARMS = {
    "baseline": "5021c771ce3b3eab35669e7d44aee8c39cc3a12b6a86219ef474251f02ad33a8",
    "quotes": "6cee9a99c2ac35ae7a9e8c69c68d07759d75638ee4aeefda9ae696933c8b6011",
    "dynamics": "fb2588441ef141ef827cb8e303c1e8cacd77d615e91673871b0c4f4736ebb3cc",
    "both": "c0f5656cfd726e9f32bccbe9dbea5c12290485cdf06bec3bca0b1327416b8dc3",
}


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(compact(value).encode()).hexdigest()


def label(scene, case):
    return dict(scene=scene["id"], language=scene["language"], family=case.family,
                probe=case.name, expected=[case.expected] if case.expected else [])


async def observe(branch, question):
    turn = await branch.ask(question)
    report = getattr(branch.controller.unconscious_field, "cue_activity", None)
    return dict(turn, cue=report() if report else None)


async def collect(study, data, result, *, setup=None, case_builder=cases):
    if setup is None:
        setup = study.setup
    for scene in data["scenes"]:
        key = scene["id"]
        try:
            field, traces, premature = setup(
                "intent", scene, False, [data["warmup"][scene["language"]]], native=True)
        except ValueError as exc:
            # Preserve the other scenes for diagnosis, never grade a subset.
            result["failures"].append([key, "deposit", str(exc)])
            continue
        result["warmup"][key] = premature
        state = field.memory_state()
        for case in case_builder(scene, data):
            branch = study.Branch(field.fork(), traces)
            history = [await observe(branch, text) for text in case.history]
            first = await observe(branch, case.question)
            repeat = await observe(branch, case.question)
            if field.memory_state() != state:
                raise ValueError(f"Mutated parent field in {key}")
            result["rows"].append(dict(label(scene, case), history=history, first=first, repeat=repeat))


def engine_at(engine, *, fingerprints=ARMS):
    sys.path.insert(0, str(engine / "scripts"))
    import benchmark_unconscious_intent_echo as study
    if study.ROOT != engine or Path(sys.modules["core.dual_brain"].__file__).resolve().parents[1] != engine:
        raise ValueError("Wrong controller checkout")
    if digest(study.hashes(True)) not in fingerprints.values():
        raise ValueError("Unpinned runtime for this study")
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-root", type=Path, default=ROOT, help="Checkout directory containing core/")
    parser.add_argument("--rows", type=Path, required=True, help="New role-only observation file")
    args = parser.parse_args()
    study = engine_at(args.engine_root.resolve())
    runtime = study.hashes(True)
    data = load()
    result = dict(fixture=SHA256, runtime=runtime, hash_seed=os.environ.get("PYTHONHASHSEED"),
                  warmup={}, rows=[], failures=[], blocked_requests=None, complete=False)
    with args.rows.open("x", encoding="utf-8") as file:
        try:
            with study.forbid_provider_network() as guard:
                asyncio.run(collect(study, data, result))
            result["blocked_requests"] = guard.blocked_requests
            result["complete"] = not result["failures"] and len(result["rows"]) == 1408
        finally:
            print(compact(result), file=file)
    print(json.dumps({k: v for k, v in result.items() if k not in ("runtime", "rows", "warmup")}
                     | dict(row_count=len(result["rows"]), rows_digest=digest(result["rows"]))))
    raise SystemExit(0 if result["complete"] else 2)


if __name__ == "__main__":
    main()
