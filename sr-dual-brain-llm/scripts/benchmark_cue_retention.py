#!/usr/bin/env python3
"""Check retention in separate processes, including frozen regression replays."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_cue_competition as bench
import cue_competition_cases as challenge
from benchmark_unconscious_cue_dynamics import compact, digest, observe
from cue_order_cases import ORDERS

RECHECK = {"retention": "19d9afd91a9acfad9de06305700b7d9e65abf63da329d733cf19a7597dab9724"}
PINS = {k: bench.ENGINES[k] for k in ("context", "combined")} | RECHECK

FIXTURE = Path(__file__).resolve().parents[1] / "examples/unconscious_cue_retention.json"
SHA256 = "6a25107cfb96d0f367ab67d0406d56c66b1f23eaa0601ad2231f47d7b1e85a1c"


def load(split):
    if split == "exploratory":
        return challenge.SHA256, challenge.load()
    raw = FIXTURE.read_bytes()
    if split != "retention" or hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unpinned retention stimuli")
    data = json.loads(raw)
    scenes = data["scenes"]
    if (Counter(s["language"] for s in scenes) != {"en": 12, "ja": 12}
            or any(len({s[k] for s in scenes}) != 24 for k in ("place", "id", "aside"))
            or any(s["place"] not in s[k].casefold() for s in scenes for k in ("target", "foil", "aside"))):
        raise ValueError("Invalid setting controls")
    return SHA256, data


def probes(scene, data, split):
    """Return each text sequence with the intended turns as a separate evaluator key."""
    lang = scene["language"]
    u, v, w, z, extra = data["detours"][lang][:5]
    if split == "exploratory":
        for case in challenge.cases(scene, data):
            if case.name in {"neutral", "setting", "polysemy"}:
                yield case.name, (*case.history, z, extra, case.history[4]), {8: "detour"}
        return
    a, b, c, d, e = scene["clues"]
    p, stop = scene["aside"], data["cancel"][lang]
    bare = scene["place"] + ("?" if lang == "en" else "は？")
    prefix = a, u, v, b
    yield "main", (*prefix, p, c), {6: "target"}
    yield "aside", (*prefix, p, z, extra, p), {8: "detour"}
    yield "both", (*prefix, p, c, z, p), {6: "target", 8: "detour"}
    yield "neutral", (*prefix, w, z, extra, w), {8: "detour"}
    yield "switch", (*prefix, d, e), {6: "foil"}
    yield "bare", (*prefix, bare, c), {}
    yield "withdraw", (*prefix, p, stop, c), {}
    yield "duplicate", (*prefix, a, a), {}


def metadata(scene, name, questions, wanted):
    return dict(scene=scene["id"], language=scene["language"], probe=name,
                expected=[wanted.get(i) for i in range(1, len(questions)+1)])


async def observe_return(branch, questions):
    turns = []
    qa = latent = False
    for i, question in enumerate((*questions, questions[-1]), 1):
        turn = await observe(branch, question)
        if i == 5:
            qa = any(t.qid == "turn-5" and t.question == question for t in branch.memory.past_qas)
            cache = branch.controller.unconscious_field._seed_cache
            latent = any(s.source_qid == "turn-5" and s.question == question for s in cache)
        # Branch.ask verifies the complete original seed, qid, QA pair before
        # labelling it "new". Disambiguate one specific new record as well.
        evidence = branch.consult.payloads[0].get("memory_evidence", [])
        fifth = (turn["delivered"] == ["new"] and len(evidence) == 1
                 and evidence[0].get("source_qid") == "turn-5" and evidence[0].get("question") == questions[4])
        turns.append(dict(turn, fifth=fifth))
    return dict(turns=turns, qa=qa, latent=latent)


async def collect(study, split, data, result):
    for order in ORDERS:
        setup = bench.setup_order(study, order)
        rows = result[order] = []
        for scene in data["scenes"]:
            field, traces, premature = setup("intent", scene, False, [data["warmup"][scene["language"]]], native=True)
            state = field.memory_state()
            for name, questions, wanted in probes(scene, data, split):
                branch = study.Branch(field.fork(), traces)
                trace = await observe_return(branch, questions)
                if state != field.memory_state():
                    raise ValueError("Changed parent after branch")
                rows.append(dict(metadata(scene, name, questions, wanted), **trace, warmup=premature))


def main(*, pins=PINS):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    args = parser.parse_args()
    engine = args.engine_root.resolve()
    files, seed = bench.runtime(engine), os.environ.get("PYTHONHASHSEED")
    if seed not in bench.SEEDS or digest(files) not in pins.values():
        raise ValueError("Unpinned engine or seed")
    sys.path.insert(0, str(engine / "scripts"))
    import benchmark_unconscious_intent_echo as study
    if study.ROOT != engine or Path(sys.modules["core.dual_brain"].__file__).resolve().parents[1] != engine:
        raise ValueError("Different engine imported")
    report = dict(complete=False, runtime=files, hash_seed=seed, blocked_requests=None)
    with args.rows.open("x", encoding="utf-8") as file:
        try:
            with study.forbid_provider_network() as guard:
                for split in ("exploratory", "retention"):
                    fixture, data = load(split)
                    result = report[split] = dict(fixture=fixture, orders={})
                    asyncio.run(collect(study, split, data, result["orders"]))
            report.update(complete=True, blocked_requests=guard.blocked_requests)
        finally:
            print(compact(report), file=file)

if __name__ == "__main__":
    if sys.argv[1:2] == ["recheck"]:
        sys.argv.pop(1)
        bench.main(fingerprints=RECHECK)
    else:
        main()
