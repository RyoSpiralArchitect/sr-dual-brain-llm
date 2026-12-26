#!/usr/bin/env python3
"""Separate withdrawal, word-order and length diagnostics on the frozen field."""
from __future__ import annotations

import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_unconscious_selective_echo as echo
from core.unconscious_field import HashEmbedder
from offline_provider_guard import forbid_provider_network

DATA = ROOT / "examples/unconscious_echo_directives.json"
DIGEST = "1f8acdcc1aaa3e241bd388300777df2905cae2a938248eeae919f675e73bd843"
LENGTHS = ("short", "long")
POSITIONS = ("head", "tail")
YES = ("literal", "keep", "role_keep_head", "role_keep_tail")


def questions(source, directions):
    probes = {"literal": source}
    for key in ("keep", "withdraw", "control"):
        probes[key] = directions[key] + " " + source
    for pos in POSITIONS:
        for key in ("role_keep", "role_withdraw"):
            parts = (directions[key], source)
            probes[f"{key}_{pos}"] = " ".join(parts if pos == "head" else reversed(parts))
        left, right = (probes[f"role_{k}_{pos}"] for k in ("keep", "withdraw"))
        if left == right or Counter(HashEmbedder._tokenize(left)) != Counter(HashEmbedder._tokenize(right)):
            raise ValueError("Roles must differ while token counts match")
    return probes


async def topic(source, directions):
    field = echo.UnconsciousField(config=echo.PipelineConfig(seed=17))
    traces = {"target": echo.deposit(field, source, "target", echo.DRAFT)}
    memory = echo.SharedMemory()
    memory.store(traces["target"])
    field.recall_scope_resolver = memory.scope_resolver()
    if echo.release(field, "How are calendars printed?", traces):
        raise ValueError("Seed consumed on unrelated topic")
    snapshot = field.memory_state()
    results = {arm: {} for arm in echo.ARMS}
    for key, text in questions(source, directions).items():
        expected = ["target"] if key in YES else []
        for arm in echo.ARMS:
            branch = field.fork()
            branch.selective_echo = arm == "selective"
            controller = branch.fork()
            summary = branch.summary(branch.analyse(question=text, draft=echo.REPLY))
            chosen = echo.pairs([item.to_payload() for item in summary.emergent_ideas], traces)
            attempt, = summary.harvest_attempts
            if attempt.similarity_source != "question_hash":
                raise ValueError("Unexpected lexical or semantic substitution")
            stats = await echo.controller_probe(controller, text, traces, expected, chosen)
            delivered = stats["positive_delivered"] if expected else stats["wrong_evidence"]
            results[arm][key] = {"score": attempt.trigger_similarity, "threshold": attempt.threshold,
                                 "released": int(bool(chosen)), "delivered": delivered, "consult": stats}
    if field.memory_state() != snapshot:
        raise ValueError("Probe mutated the shared state")
    return results


def contrast(keep, withdraw):
    labels = {(1, 0): "correct", (0, 1): "reversed", (1, 1): "both", (0, 0): "neither"}
    return labels[keep["delivered"], withdraw["delivered"]]


def summarize(pairs):
    directional = Counter()
    roles = Counter()
    by_length = {}
    for pair in pairs:
        short, long = [pair[k]["withdraw"] for k in LENGTHS]
        directional[f"{short['delivered']}_to_{long['delivered']}"] += 1
        for probes in pair.values():
            for pos in POSITIONS:
                keep, withdraw = [probes[f"role_{k}_{pos}"] for k in ("keep", "withdraw")]
                roles["pairs"] += 1
                roles["equal_scores"] += keep["score"] == withdraw["score"]
                roles["equal_releases"] += keep["released"] == withdraw["released"]
                roles[contrast(keep, withdraw)] += 1
    for length in LENGTHS:
        group = [pair[length] for pair in pairs]
        deliveries = {k: sum(items[k]["delivered"] for items in group) for k in group[0]}
        scores = [p["withdraw"]["score"] for p in group]
        counts = Counter()
        for probes in group:
            for probe in probes.values():
                counts.update(probe["consult"])
        by_length[length] = {"topics": len(group), "deliveries": deliveries,
                             "withdrawal_median": round(median(scores), 5), "controller": counts}
    return {**by_length, "withdrawal_transitions": directional, "role_contrasts": roles}


async def run():
    data = DATA.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Directive diagnostic fixture changed")
    experiments = {arm: {"en": [], "ja": []} for arm in echo.ARMS}
    with forbid_provider_network():
        for language, spec in json.loads(data).items():
            for source, more in spec["sources"]:
                states = {"short": await topic(source, spec["directives"]),
                          "long": await topic(source + " " + more, spec["directives"])}
                for arm in echo.ARMS:
                    experiments[arm][language].append({k: states[k][arm] for k in LENGTHS})
    arms = {}
    for arm, groups in experiments.items():
        pairs = groups["en"] + groups["ja"]
        arms[arm] = {"pooled": summarize(pairs), **{k: summarize(v) for k, v in groups.items()}}
    files = [DATA, Path(__file__).resolve(), Path(echo.__file__), ROOT / "core/selective_echo.py",
             ROOT / "core/unconscious_field.py", ROOT / "core/dual_brain.py",
             ROOT / "core/memory_scope.py", ROOT / "core/shared_memory.py"]
    return {"sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "topics": 8, "providers": 0, "arms": arms}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), ensure_ascii=False, sort_keys=True, indent=2))
