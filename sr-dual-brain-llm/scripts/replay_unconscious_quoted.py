#!/usr/bin/env python3
"""Replay the literal archived EN/JA questions with the original history and source order."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    "transfer-questions.json": "fa53abf24ea0e34c05f1019ad7c127ca607189cf07e663a9555050ae7dea47aa",
    "transfer.rows.json": "b549d5463410e03076069c631c472ae12aae983ae93449483e3ddffda806c422",
    "unconscious_intent_echo_transfer.json": "84e6ee06dd58039d50ee405d5c4265f77b9e041ab17cb152b633f3d6f282ac51",
}


def archived(folder):
    def read(name):
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != FROZEN[name]:
            raise ValueError(f"Unexpected archived {name}")
        return json.loads(data)

    original = read("transfer.rows.json")["intent"]
    questions = {(p["scene"], p["probe"]): p for p in read("transfer-questions.json")}
    if len(questions) != 480 or len(original) != 480:
        raise ValueError("Incomplete archived transfer")
    inputs = []
    for row in original:
        probe = questions.pop((row["scene"], row["probe"]))
        if (probe["expected"] != row["expected"] or probe["language"] != row["language"]
                or len(probe["history"]) != len(row["history"])):
            raise ValueError("Archive question/observation mismatch")
        inputs.append(probe)
    return read("unconscious_intent_echo_transfer.json"), inputs, original


def comparison(study, old, new):
    paired = study.matched(old, new)
    restored = []
    changes = []
    for a, b in zip(old, new, strict=True):
        if a["probe"] == "quoted_veto":
            if a["first"]["delivered"] or a["expected"] != ["target"]:
                raise ValueError("Unexpected archived quote decision")
            if study.correct(b):
                restored.append(a["scene"])
        if a["first"]["delivered"] != b["first"]["delivered"]:
            changes.append(dict(scene=a["scene"], probe=a["probe"], expected=a["expected"],
                                before=a["first"]["delivered"], after=b["first"]["delivered"]))
    if sum(r["probe"] == "quoted_veto" for r in old) != 16:
        raise ValueError("Incomplete archived quote subset")
    return dict(paired=paired, quote_recoveries=restored, changed_deliveries=changes)


async def replay(study, folder):
    fixture, inputs, original = archived(folder)
    scenes = {s["id"]: s for s in fixture["scenes"]}
    scenes_cache = {}
    rows = []
    detours = dict(turns=0, activated=0)
    for probe in inputs:
        sid, single, delay = probe["scene"], probe["single"], probe["delay"]
        key = sid, single, delay
        if key not in scenes_cache:
            field, traces, premature = study.setup("intent", scenes[sid], single,
                                                  fixture["detours"][:delay], native=True)
            detours["turns"] += delay
            detours["activated"] += premature
            scenes_cache[key] = field, traces, field.memory_state()
        field, traces, state = scenes_cache[key]
        branch = study.Branch(field.fork(), traces)
        history = [await branch.ask(text) for text in probe["history"]]
        first = await branch.ask(probe["question"])
        repeat = await branch.ask(probe["question"])
        if field.memory_state() != state:
            raise ValueError("Replay branch changed its parent")
        rows.append(dict(scene=sid, language=probe["language"], probe=probe["probe"], history=history,
                         expected=probe["expected"], first=first, repeat=repeat))
    summary = study.summarize(rows, detours, transfer=True)
    changes = comparison(study, original, rows)
    return dict(saved=FROZEN, providers=0, exact_trace_reproduction=rows == original,
                runtime=study.hashes(True), **changes, intent=summary), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="The retained field directory, read only")
    parser.add_argument("--engine-root", type=Path, default=ROOT, help="Directory containing core/ and scripts/")
    parser.add_argument("--rows", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine_root.resolve() / "scripts"))
    import benchmark_unconscious_intent_echo as study
    if study.ROOT != args.engine_root.resolve():
        raise ValueError("Wrong controller checkout")
    with study.forbid_provider_network():
        report, rows = asyncio.run(replay(study, args.archive))
    if args.rows:
        with args.rows.open("x", encoding="utf-8") as file:
            print(json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")), file=file)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
