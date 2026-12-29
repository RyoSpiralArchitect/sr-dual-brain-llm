#!/usr/bin/env python3
"""Replay disposable forks and remove at most one latent seed after the prefix."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_cue_competition as bench
from benchmark_unconscious_cue_dynamics import compact, digest, observe
from cue_order_cases import ORDERS

PROBES = {"context": ("reinforced", "reverse"),
          "fresh": ("neutral", "setting", "polysemy", "bare", "rival", "switch")}
STRATEGIES = ("untouched", "designated", "control")


def intervene(field, step):
    """Only alter the latent cache of a disposable fork. Keep the pending association."""
    if step is None:
        return False
    matches = [i for i, seed in enumerate(field._seed_cache) if seed.source_qid == f"turn-{step}"]
    if len(matches) > 1:
        raise ValueError("Nonunique detour")
    if matches:
        field._seed_cache.pop(matches[0])
    return bool(matches)


async def collect(study, split, source, output):
    _, data, builder = bench.stimuli(split)
    designated = 5 if split == "fresh" else 6
    for order in ORDERS:
        setup = bench.setup_order(study, order)
        prior = source["orders"][order]
        index = {(r["scene"], r["probe"]): (r, track)
                 for r, track in zip(prior["rows"], source["resident"][order], strict=True)}
        for s in data["scenes"]:
            field, traces, warmup = setup("intent", s, False, [data["warmup"][s["language"]]], native=True)
            if warmup != prior["warmup"][s["id"]]:
                raise ValueError("Different warmup")
            parent = field.memory_state()
            for case in builder(s, data):
                if case.name not in PROBES[split]:
                    continue
                reference, track = index[s["id"], case.name]
                responses = {}
                for name, step in zip(STRATEGIES, (None, designated, 2), strict=True):
                    observed = []
                    branch = bench.tracked_branch(study, observed)(field.fork(), traces)
                    history = [await observe(branch, q) for q in case.history]
                    if history != reference["history"] or observed[0] != track[:-2]:
                        raise ValueError("Different prefix before intervention")
                    removed = intervene(branch.controller.unconscious_field, step)
                    if removed != (step in track[-3]):
                        raise ValueError("Unexpected detour presence")
                    first = await observe(branch, case.question)
                    repeat = await observe(branch, case.question)
                    if not removed and (first != reference["first"] or repeat != reference["repeat"]
                                        or observed[0] != track):
                        raise ValueError("Unmodified fork differs from archived observation")
                    if field.memory_state() != parent:
                        raise ValueError("Intervention affected parent")
                    responses[name] = dict(removed=removed, first=first, repeat=repeat)
                output.append(dict(scene=s["id"], language=s["language"], probe=case.name, order=order,
                                   expected=reference["expected"], responses=responses))


def tally(pairs, strategy):
    def exact(pair, key):
        return all(r["responses"][key]["first"]["delivered"] == r["expected"] for r in pair)
    gains = losses = 0
    for pair in pairs:
        old, new = exact(pair, "untouched"), exact(pair, strategy)
        gains += new and not old
        losses += old and not new
    return dict(pairs=len(pairs), removed=sum(all(r["responses"][strategy]["removed"] for r in p) for p in pairs),
                different_removal=sum(a["responses"][strategy]["removed"] != b["responses"][strategy]["removed"]
                                      for a, b in pairs),
                exact=sum(exact(p, strategy) for p in pairs), improved=gains, lost=losses,
                false_activation=sum(not p[0]["expected"] and not exact(p, strategy) for p in pairs),
                wrong_source=sum(any(r["expected"] and r["responses"][strategy]["first"]["delivered"]
                                     and r["responses"][strategy]["first"]["delivered"] != r["expected"]
                                     for r in p) for p in pairs),
                repeat=sum(any(r["responses"][strategy]["repeat"]["delivered"] for r in p) for p in pairs))


def summarize(split, rows):
    left, right = ([r for r in rows if r["order"] == order] for order in ORDERS)
    pairs = list(zip(left, right, strict=True))
    for a, b in pairs:
        if any(a[k] != b[k] for k in ("scene", "language", "probe", "expected")):
            raise ValueError("Unpaired intervention")
    result = {}
    for key in PROBES[split]:
        choices = [p for p in pairs if p[0]["probe"] == key]
        if len({p[0]["scene"] for p in choices}) != 32 or len(choices) != 32:
            raise ValueError("Partial detour intervention")
        result[key] = {strategy: tally(choices, strategy) for strategy in STRATEGIES}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("arm", choices=("context", "combined"))
    args = parser.parse_args()
    engine = (args.folder / "engines" / args.arm / "sr-dual-brain-llm").resolve()
    if os.environ.get("PYTHONHASHSEED") != "0" or digest(bench.runtime(engine)) != bench.ENGINES[args.arm]:
        raise ValueError("Wrong engine or hash seed")
    sys.path.insert(0, str(engine / "scripts"))
    import benchmark_unconscious_intent_echo as study
    import score_cue_competition as scorer
    if study.ROOT != engine or Path(sys.modules["core.dual_brain"].__file__).resolve().parents[1] != engine:
        raise ValueError("Different engine imported")
    report = json.loads((args.folder / "metrics.json").read_bytes())
    summary = {}
    for split in PROBES:
        source = json.loads((args.folder / split / f"{args.arm}.0.json").read_bytes())
        scorer.validate(source, args.arm, "0", *scorer.plan_for(split))
        pins = report[split]["arms"][args.arm]
        for k, label in (("orders", "order_digests"), ("resident", "resident_digests")):
            if digest(source[k]) != pins[label]["0"]:
                raise ValueError("Modified observations")
        rows = []
        with (args.folder / f"{split}.{args.arm}.forks.json").open("x", encoding="utf-8") as file:
            try:
                with study.forbid_provider_network():
                    asyncio.run(collect(study, split, source, rows))
            finally:
                print(compact(rows), file=file)
        summary[split] = dict(rows_digest=digest(rows), profiles=summarize(split, rows))
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
