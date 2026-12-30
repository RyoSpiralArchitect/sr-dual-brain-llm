#!/usr/bin/env python3
"""Measure counterbalanced role histories on a separately pinned controller."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_cue_retention as retention
from benchmark_unconscious_cue_dynamics import compact, digest

PINS = {
    "baseline": "19d9afd91a9acfad9de06305700b7d9e65abf63da329d733cf19a7597dab9724",
    "grammar": "da72a0e53e73497f69ee6fd59c13ac781c39716c37de13971725da6e926b1f2d",
    "bound": "19c80007a929b4d3f9b08e8baad89ce10d35d1905c1e15e92822edf2c728cc3d",
}
ARMS = (*PINS, "shortcut")


def before_six(branch, question):
    """Observe actual cache membership. Never send these flags to the policy."""
    from core.associative_echo import _terms
    from core.intent_echo import parse_intent

    field = branch.controller.unconscious_field
    cache, cue = field._seed_cache, field._weak_cue
    target = branch.traces["target"]
    strong = bool(cue and cue.identity == (target.seed_id, target.qid) and len(cue.terms) >= 2
                  and cue.strength >= 3)
    focus = _terms(parse_intent(question).content)
    matches = {}
    for seed in cache:
        overlap = _terms(parse_intent(seed.question).content) & focus
        if overlap:
            matches[seed.source_qid] = overlap
    left, right = matches.get(target.qid, set()), matches.get("turn-5", set())
    two = len(left) == len(right) == 1 and left != right
    return dict(pending=strong, distinct=two, isolated=two and len(matches) == 2,
                fresh=bool(strong and left and left.isdisjoint(cue.terms)))


def tracked(study):
    class ObservedBranch(study.Branch):
        async def ask(self, question):
            if self.turn == 5:
                self.sixth = before_six(self, question)
            return await super().ask(question)
    return ObservedBranch


async def collect(study, data, record):
    import cue_role_cases as cases

    branch_type = tracked(study)
    for order in retention.ORDERS:
        setup = retention.bench.setup_order(study, order)
        rows = record["orders"][order] = []
        refused = record["refused"][order] = []
        for scene in data["scenes"]:
            try:
                field, traces, premature = setup(
                    "intent", scene, False, [data["warmup"][scene["language"]]], native=True)
            except ValueError as exc:
                if str(exc) != "Source deposit failed":
                    raise
                refused.append(scene["id"])
                continue
            state = field.memory_state()
            for probe in cases.probes(scene, data):
                branch = branch_type(field.fork(), traces)
                trace = await retention.observe_return(branch, probe[1])
                if field.memory_state() != state:
                    raise ValueError("Changed the shared history")
                rows.append(dict(retention.metadata(scene, *probe), **trace, warmup=premature, sixth=branch.sixth))


def main(*, pins=PINS, arms=ARMS, fixture=None):
    import cue_role_cases as cases

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--arm", choices=arms, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    args = parser.parse_args()
    engine, arm = args.engine_root.resolve(), args.arm
    runtime = retention.bench.runtime(engine)
    seed = os.environ.get("PYTHONHASHSEED")
    shortcut = arm == "shortcut"
    if seed not in retention.bench.SEEDS or digest(runtime) != pins["bound" if shortcut else arm]:
        raise ValueError("Unpinned engine or seed")
    sys.path.insert(0, str(engine / "scripts"))
    import benchmark_unconscious_intent_echo as study
    from core.prefrontal_cortex import PrefrontalCortex

    if study.ROOT != engine or any(
        not Path(mod.__file__).resolve().is_relative_to(engine)
        for k, mod in sys.modules.items() if k.startswith("core.") and getattr(mod, "__file__", None)
    ):
        raise ValueError("Mixed controller checkouts")
    inputs = cases if fixture is None else fixture
    data = inputs.load()
    # Deliberately bad control. The ordinary two-clue, membership, threshold,
    # locality and support gates all still run. The patch ends with this run.
    bypass = patch.object(PrefrontalCortex, "incidental_recall_role", staticmethod(lambda *_: True))
    record = dict(arm=arm, shortcut=shortcut, fixture=inputs.SHA256, runtime=runtime, hash_seed=seed,
                  complete=False, orders={}, refused={}, blocked_requests=None)
    with args.rows.open("x", encoding="utf-8") as file:
        guard = None
        try:
            with study.forbid_provider_network() as guard, (bypass if shortcut else nullcontext()):
                asyncio.run(collect(study, data, record))
                if fixture is not None:
                    record["pairs"] = fixture.observe_pairs(study, data)
            record["complete"] = True
        finally:
            if guard is not None:
                record["blocked_requests"] = guard.blocked_requests
            print(compact(record), file=file)


if __name__ == "__main__":
    if sys.argv[1:2] == ["recheck"]:
        sys.argv.pop(1)
        retention.bench.main(fingerprints=PINS)
    elif sys.argv[1:2] == ["returns"]:
        sys.argv.pop(1)
        retention.main(pins=PINS)
    else:
        main()
