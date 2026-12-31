#!/usr/bin/env python3
"""Replay one pinned engine in isolation with native deposits in both orders."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_unconscious_cue_dynamics import collect, compact, digest
from benchmark_unconscious_cue_order import setup_order
import cue_order_cases as context

ENGINES = {
    "context": "eb3706c21c8b728a852619e3bf0bbed032eb712dd4090aa22f28feacddc02dda",
    "focus": "1badcd69c540c8603b59cc04e7effad8200537d8a23c98b1c892a15e426813af",
    "refusal": "e09326325f7a7a4dd76fbb4b4e3f211a7ecdad91a649f7f002478f9022d2c005",
    "focus_refusal": "b731ff3a4b03e8e7364c761eb9529d4f22e2651079bfda2426060195568fd01d",
    "competition": "cce25d41b04779e758fc214f2e77b48de2c87cc217c8168dd66b9354819ae4ba",
    "focus_competition": "faaaf398b07d5b4744e6c0d2d4e3d003cc5c9b28368d45ac848528ea78f4f92b",
    "refusal_competition": "1c93c03b7f9be2d39d468ad4fe6ff75262f2c318bd1995736a9c4093081f9077",
    "combined": "aeaa33ad5959193342106ad6c867b931d1eb644b5f947790fe28241968fe9a2e",
}
SEEDS = ("0", "818")


def runtime(root):
    paths = list((root / "core").rglob("*.py"))
    paths.extend(root / "scripts" / (name + ".py") for name in (
        "benchmark_unconscious_intent_echo", "benchmark_unconscious_selective_echo",
        "benchmark_unconscious_creativity", "engine_stdio", "intent_echo_cases", "offline_provider_guard",
    ))
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def stimuli(split):
    if split == "context":
        return context.CONTEXT_SHA, context.load(context=True), context.cases
    if split == "fresh":
        import cue_competition_cases as fresh
        return fresh.SHA256, fresh.load(), fresh.cases
    raise ValueError("Unknown split")


def tracked_branch(study, snapshots):
    # Keep observations outside the original row schema so archived traces
    # compare exactly. Only retain turn numbers, never seed IDs or text.
    class TrackedBranch(study.Branch):
        def __init__(self, field, traces):
            super().__init__(field, traces)
            self.resident = []
            snapshots.append(self.resident)

        async def ask(self, question):
            result = await super().ask(question)
            cache = self.controller.unconscious_field._seed_cache
            added = [int(s.source_qid[5:]) for s in cache if (s.source_qid or "").startswith("turn-")]
            self.resident.append(sorted(added))
            return result
    return TrackedBranch


async def run(study, data, builder, record):
    for order in context.ORDERS:
        block = dict(rows=[], failures=[], warmup={})
        record["orders"][order] = block
        resident = record["resident"][order] = []
        observed = SimpleNamespace(Branch=tracked_branch(study, resident))
        await collect(observed, data, block, setup=setup_order(study, order), case_builder=builder)


def main(*, fingerprints=ENGINES, inventory=None, expected=1024):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-root", type=Path, required=True)
    if inventory is None:
        parser.add_argument("--split", choices=("context", "fresh"), required=True)
    parser.add_argument("--rows", type=Path, required=True)
    args = parser.parse_args()
    engine = args.engine_root.resolve()
    files = runtime(engine)
    seed = os.environ.get("PYTHONHASHSEED")
    if seed not in SEEDS or digest(files) not in fingerprints.values():
        raise ValueError("Unpinned engine or hash seed")
    fixture, data, builder = inventory or stimuli(args.split)
    sys.path.insert(0, str(engine / "scripts"))
    import benchmark_unconscious_intent_echo as study
    if study.ROOT != engine or any(
        not Path(mod.__file__).resolve().is_relative_to(engine)
        for k, mod in sys.modules.items() if k.startswith("core.") and getattr(mod, "__file__", None)
    ):
        raise ValueError("Mixed controller checkouts")
    record = dict(fixture=fixture, runtime=files, hash_seed=seed, orders={}, resident={},
                  complete=False, blocked_requests=None)
    with args.rows.open("x", encoding="utf-8") as file:
        guard = None
        try:
            with study.forbid_provider_network() as guard:
                asyncio.run(run(study, data, builder, record))
            record["complete"] = all(not v["failures"] and len(v["rows"]) == expected
                                     for v in record["orders"].values())
        finally:
            if guard is not None:
                record["blocked_requests"] = guard.blocked_requests
            print(compact(record), file=file)
    print(compact({o: dict(branches=len(v["rows"]), failures=v["failures"]) for o, v in record["orders"].items()}))
    raise SystemExit(0 if record["complete"] else 2)


if __name__ == "__main__":
    main()
