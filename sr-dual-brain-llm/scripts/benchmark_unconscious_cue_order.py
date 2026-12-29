#!/usr/bin/env python3
"""Measure a pinned controller with both source orders. One process per arm and hash seed."""
from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_unconscious_cue_dynamics import ARMS, collect, compact, engine_at
from cue_order_cases import CONTEXT_SHA, ORDERS, SHA256, cases, load

FINGERPRINTS = {"baseline": ARMS["baseline"], "joint": ARMS["both"],
                "speaker": "0224dddf14ba51c38340813183f015e07b0edfb63dee2cd649e2aa4c2c50bcc6"}
CONTEXT_ARMS = {**FINGERPRINTS, "context": "e687e29203729096ac13a8d4e0b7af58f787094689da61946bf3a3c8b1969220"}


def setup_order(study, order, *, common=False):
    """Reuse the original harness without changing the question, source role, or gold."""
    expected = {"target_first": ["target", "foil"], "foil_first": ["foil", "target"]}[order]

    def setup(arm, scene, single, detours, *, native):
        # The old setup chooses deposit order from a numeric suffix. Neither
        # this local setup index nor the evaluation ID enters a controller.
        setup_input = dict(target=scene["target"], foil=scene["foil"],
                           id="zz1" if order == "target_first" else "zz2")
        field, traces, premature = study.setup(arm, setup_input, single, detours, native=native and not common)
        if list(traces) != expected:
            raise RuntimeError("Harness did not counterbalance deposit order")
        return field, traces, premature
    return setup


async def run(study, data, result):
    for order in ORDERS:
        block = dict(rows=[], failures=[], warmup={})
        result["orders"][order] = block
        await collect(study, data, block, setup=setup_order(study, order, common=result.get("deposits") == "common"),
                      case_builder=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-root", type=Path, required=True, help="Checkout directory containing core/")
    parser.add_argument("--rows", type=Path, required=True, help="New role-only observation file")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--context", action="store_true", help="Controlled-source replication with a fourth arm")
    split.add_argument("--common-deposits", action="store_true", help="Diagnostic with neutral initial deposits")
    args = parser.parse_args()
    study = engine_at(args.engine_root.resolve(), fingerprints=CONTEXT_ARMS if args.context else FINGERPRINTS)
    result = dict(fixture=CONTEXT_SHA if args.context else SHA256, runtime=study.hashes(True),
                  hash_seed=os.environ.get("PYTHONHASHSEED"),
                  orders={}, blocked_requests=None, complete=False)
    if args.common_deposits:
        result["deposits"] = "common"
    data = load(context=args.context)
    with args.rows.open("x", encoding="utf-8") as file:
        try:
            with study.forbid_provider_network() as guard:
                asyncio.run(run(study, data, result))
            result["blocked_requests"] = guard.blocked_requests
            result["complete"] = all(not v["failures"] and len(v["rows"]) == 1024
                                     for v in result["orders"].values())
        finally:
            print(compact(result), file=file)
    print(compact({o: dict(branches=len(v["rows"]), failures=v["failures"]) for o, v in result["orders"].items()}))
    raise SystemExit(0 if result["complete"] else 2)


if __name__ == "__main__":
    main()
