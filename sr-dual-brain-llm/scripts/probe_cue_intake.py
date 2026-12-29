#!/usr/bin/env python3
"""Two diagnostic continuations of the failed native intake. Never replace the first run."""
import argparse
import asyncio
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_unconscious_cue_dynamics import SHA256, cases, collect, compact, engine_at, load

FAILED = [["ja35", "deposit", "Source deposit failed"]]
DIAGNOSTICS = ("as_retained", "reworded")


def subset(data, mode):
    scenes = [s for s in data["scenes"] if (s["id"] == "ja35") == (mode in DIAGNOSTICS)]
    if mode == "reworded":
        original, = scenes
        foil = original["foil"].replace("忘れられた", "見つかった")
        edited = dict(original, foil=foil)
        if foil == original["foil"] or cases(original, data) != cases(edited, data):
            raise ValueError("The intake control must only change the second source")
        scenes = [edited]
    return dict(data, scenes=scenes)


def retained_setup(study):
    def setup(arm, scene, single, detours, *, native):
        if arm != "intent" or single or not native or scene["id"] != "ja35":
            raise ValueError("Unexpected intake probe")
        echo = study.echo
        field = echo.UnconsciousField(config=echo.PipelineConfig(seed=17), intent_echo=True)
        target = echo.deposit(field, scene["target"], "target", echo.DRAFT)
        try:
            echo.deposit(field, scene["foil"], "foil", echo.DRAFT)
        except ValueError as exc:
            if str(exc) != FAILED[0][2]:
                raise
        else:
            raise ValueError("Expected a native refusal")
        memory = echo.SharedMemory()
        memory.store(target)
        traces = {"target": target}
        field.recall_scope_resolver = memory.scope_resolver()
        return field, traces, sum(bool(echo.release(field, d, traces)) for d in detours)
    return setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    args = parser.parse_args()
    study = engine_at(args.engine_root.resolve())
    records = {}
    with args.rows.open("x", encoding="utf-8") as file:
        try:
            for mode in DIAGNOSTICS:
                data = subset(load(), mode)
                setup = retained_setup(study) if mode == "as_retained" else None
                record = dict(fixture=SHA256, runtime=study.hashes(True), hash_seed=os.environ.get("PYTHONHASHSEED"),
                              warmup={}, rows=[], failures=[], blocked_requests=None, complete=False, mode=mode)
                records[mode] = record
                with study.forbid_provider_network() as guard:
                    asyncio.run(collect(study, data, record, setup=setup))
                record["blocked_requests"] = guard.blocked_requests
                record["complete"] = not record["failures"] and len(record["rows"]) == 44
        finally:
            print(compact(records), file=file)
    raise SystemExit(0 if all(r["complete"] for r in records.values()) else 2)


if __name__ == "__main__":
    main()
