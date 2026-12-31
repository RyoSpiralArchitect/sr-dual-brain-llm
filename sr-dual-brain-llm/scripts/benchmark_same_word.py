#!/usr/bin/env python3
"""Measure a shared word under three timings and two deposit orders."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_role_admission as previous
from benchmark_unconscious_cue_dynamics import digest, compact

bench = previous.bench
PINS = {
    "clause": previous.PINS["clause"],
    "inhibit": "0ff0c08cd4ed4ceeafa8439151466af0d2a7241821ba364cb71303f3f81fedfa",
    "owner": "8f64d3546bfd246213204e4340b8e3e4c62c7cf86b7312e1db0ff6acecd0e755",
}

FIXTURE = Path(__file__).resolve().parents[1] / "examples/unconscious_same_word.json"
SHA256 = "541aa8d6142734fa34f6e05469e05f977e07d1d3def6639d558c519c165d179b"
REPAIR_PINS = {
    "clause": PINS["clause"],
    "owner": PINS["owner"],
    "repair": "6c2888ea3a96bb180d4bd4d9c1cc37948e0a27cfe38e192734fa3ea3417efad3",
}
INVENTORIES = {
    "same_word": (FIXTURE, SHA256, 8),
    "new_words": (FIXTURE.with_name("unconscious_role_repair.json"),
                  "2c08c59fe122979b67ae3b22bae993644a7c0022e8d11f97b2df0c5336c2d489", 4),
}


def load(panel="same_word"):
    path, checksum, per_language = INVENTORIES[panel]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Unpinned same-word inventory")
    data = json.loads(raw)
    scenes = data["scenes"]
    if (Counter(s["language"] for s in scenes) != {"en": per_language, "ja": per_language}
            or any(len({s[k] for s in scenes}) != per_language * 2 for k in ("id", "word", "target", "action", "peer"))):
        raise ValueError("Incomplete word inventory")
    return data


def probes(s, data):
    """The second entry is the *other deposited question*, never a policy hint."""
    lang, x = s["language"], s["word"]
    a, b, d, e = s["clues"]
    u, v, w, z, extra = data["detours"][lang]
    plain, action, peer, noun, verb = data["neutral"][lang], s["action"], s["peer"], s["noun"], s["verb"]
    common = a, u, v, b
    bare = f"The {x}?" if lang == "en" else f"{x}は？"
    mixed = f"The {x} or the violin?" if lang == "en" else f"{x}と果樹園は？"
    yield "absent", plain, (*common, w, noun), {6: "target"}
    yield "resident", action, (*common, w, noun), {6: "target"}
    yield "arrives", plain, (*common, action, noun), {6: "target"}
    yield "both", plain, (*common, action, noun, z, action), {6: "target", 8: "detour"}
    yield "aside", plain, (*common, action, z, extra, action), {8: "detour"}
    yield "switch", action, (*common, d, e), {6: "foil"}
    yield "verb_absent", plain, (*common, w, verb), {}
    yield "verb_resident", action, (*common, w, verb), {}
    yield "verb_arrives", plain, (*common, action, verb), {}
    yield "noun_tie", peer, (*common, w, noun), {}
    yield "bare", action, (*common, w, bare), {}
    yield "mixed", action, (*common, w, mixed), {}


def owners(branch, question):
    """Record which cache entries shared a word before turn six, without the word itself."""
    from core.associative_echo import _terms
    from core.intent_echo import parse_intent

    field = branch.controller.unconscious_field
    cue = field._weak_cue
    target = branch.traces["target"]
    ready = bool(cue and cue.identity == (target.seed_id, target.qid) and len(cue.terms) >= 2
                 and cue.strength >= 3)
    keys = {t.qid: k for k, t in branch.traces.items()} | {"turn-5": "fifth"}
    active = _terms(parse_intent(question).content)
    matches = [(keys.get(t.source_qid, "other"), active & _terms(parse_intent(t.question).content))
               for t in field._seed_cache]
    return dict(ready=ready, owners=sorted(k for k, overlap in matches if overlap),
                shared=len(set().union(*(overlap for _, overlap in matches))))


def schedules(s, data):
    for name, peer, questions, gold in probes(s, data):
        yield name, s["target"], peer, questions, gold


async def collect(study, data, capture, schedule):
    class Observed(study.Branch):
        async def ask(self, text):
            if self.turn == 5:
                self.sixth = owners(self, text)
            return await super().ask(text)

    for order in bench.retention.ORDERS:
        setup = bench.retention.bench.setup_order(study, order)
        rows = capture["orders"][order] = []
        refused = capture["refused"][order] = []
        for s in data["scenes"]:
            deposits = {}
            for name, target, peer, questions, gold in schedule(s, data):
                pair = target, peer
                if pair not in deposits:
                    try:
                        deposits[pair] = setup("intent", dict(target=target, foil=peer), False,
                                               [data["warmup"][s["language"]]], native=True)
                    except ValueError as exc:
                        if str(exc) != "Source deposit failed":
                            raise
                        deposits[pair] = None
                if deposits[pair] is None:
                    refused.append([s["id"], name])
                    continue
                field, traces, premature = deposits[pair]
                before = field.memory_state()
                branch = Observed(field.fork(), traces)
                trace = await bench.retention.observe_return(branch, questions)
                if field.memory_state() != before:
                    raise ValueError("Changed the shared history")
                rows.append(dict(bench.retention.metadata(s, name, questions, gold),
                                 **trace, warmup=premature, sixth=branch.sixth))


def main(panel, pins, *, schedule=schedules, inventory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    args = parser.parse_args()
    engine = args.engine_root.resolve()
    runtime = bench.retention.bench.runtime(engine)
    seed = os.environ.get("PYTHONHASHSEED")
    if seed not in bench.retention.bench.SEEDS or digest(runtime) not in pins.values():
        raise ValueError("Unpinned engine or seed")
    sys.path.insert(0, str(engine / "scripts"))
    import benchmark_unconscious_intent_echo as study

    if study.ROOT != engine or any(
        not Path(mod.__file__).resolve().is_relative_to(engine)
        for k, mod in sys.modules.items() if k.startswith("core.") and getattr(mod, "__file__", None)
    ):
        raise ValueError("Mixed controller checkouts")
    checksum, data = inventory or (INVENTORIES[panel][1], load(panel))
    record = dict(runtime=runtime, hash_seed=seed, fixture=checksum, complete=False, orders={},
                  refused={}, blocked_requests=None)
    with args.rows.open("x", encoding="utf-8") as file:
        try:
            with study.forbid_provider_network() as guard:
                asyncio.run(collect(study, data, record, schedule))
            record.update(complete=True, blocked_requests=guard.blocked_requests)
        finally:
            print(compact(record), file=file)


def dispatch(task, pins):
    if task == "recheck":
        bench.retention.bench.main(fingerprints=pins)
    elif task == "returns":
        bench.retention.main(pins=pins)
    elif task in ("roles", "transfer"):
        bench.main(pins=pins, arms=tuple(pins), fixture=previous if task == "transfer" else None)
    elif task == "word":
        main("same_word", pins)
    elif task == "new_words" and pins is not PINS:
        main(task, pins)
    else:
        raise SystemExit("Expected recheck, returns, roles, transfer, word or repair new_words")


if __name__ == "__main__":
    task = sys.argv.pop(1)
    if task == "repair":
        dispatch(sys.argv.pop(1), REPAIR_PINS)
    else:
        dispatch(task, PINS)
