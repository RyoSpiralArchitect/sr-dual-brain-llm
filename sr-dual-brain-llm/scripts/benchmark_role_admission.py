#!/usr/bin/env python3
"""Replay adaptive revisions and measure native storage on new role contrasts."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_cue_roles as bench
import cue_role_cases as cases

PINS = {
    "bound": bench.PINS["bound"],
    "intake": "d5929c7536e3275a7473b6dd6cfcafdb20cd2d305e92407d2c133bc57b89af1c",
    "clause": "2273c70409afe8acdbf02ffeee4fddc36afa59021f0261aac8eba0a847c7188f",
}

FIXTURE = Path(__file__).resolve().parents[1] / "examples/unconscious_role_admission.json"
SHA256 = "927a80b5b4c16a3c8b74a2d1165936508a5360e8d7c624786b803f50d3e3a87b"


def load():
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unpinned transfer stimuli")
    data = cases.validate(json.loads(raw), per_cell=4)
    pairs = data["pairs"]
    if (Counter(p["language"] for p in pairs) != {"en": 24, "ja": 24}
            or len({p["id"] for p in pairs}) != 48
            or len({p[k] for p in pairs for k in ("description", "control")}) != 96
            or any(p["disposition"] not in {"withdraw", "continue", "ambiguous"} for p in pairs)):
        raise ValueError("Incomplete intake contrasts")
    return data


def admit(study, question):
    """Observe the native deposit and disposition separately on an empty field."""
    from core.intent_echo import parse_intent

    field = study.echo.UnconsciousField(config=study.echo.PipelineConfig(seed=17), intent_echo=True)
    intent = parse_intent(question)
    try:
        trace = study.echo.deposit(field, question, "target", study.echo.DRAFT)
    except ValueError as exc:
        if str(exc) != "Source deposit failed" or field._seed_cache:
            raise
        stored = False
    else:
        seed, = field._seed_cache
        if (seed.seed_id, seed.source_qid, seed.question) != (trace.seed_id, trace.qid, question):
            raise ValueError("Mismatched intake identity")
        stored = True
    return dict(disposition=intent.disposition, stored=stored)


def observe_pairs(study, data):
    return [dict(id=p["id"], description=admit(study, p["description"]), control=admit(study, p["control"]))
            for p in data["pairs"]]


if __name__ == "__main__":
    task = sys.argv.pop(1)
    if task == "recheck":
        bench.retention.bench.main(fingerprints=PINS)
    elif task == "returns":
        bench.retention.main(pins=PINS)
    elif task in ("roles", "transfer"):
        bench.main(pins=PINS, arms=tuple(PINS), fixture=sys.modules[__name__] if task == "transfer" else None)
    else:
        raise SystemExit("Expected recheck, returns, roles or transfer")
