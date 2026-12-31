#!/usr/bin/env python3
"""Measure same-vocabulary episodes alone and in direct competition."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_same_word as word

PINS = {"repair": word.REPAIR_PINS["repair"],
        "direction": "1bf6a7334c71c28996016574a70d379d507a4fab91d12db831f99adc374b2c1d"}
COMPACT = {"direction": PINS["direction"],
           "compact": "926390226e943d18479452e25e9a9e4bcb87a5bd23ab8d7462db10b8acba2128"}
SHA256 = "feeafff2bbc64f9c5df4379182659e82aaff9d30d16acd2cf97e7221c89262f2"
FIXTURE = word.FIXTURE.with_name("unconscious_episode_direction.json")


def load():
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unpinned episode inventory")
    data = json.loads(raw)
    scenes = data["scenes"]
    if (Counter((s["language"], s["kind"]) for s in scenes) != {
            (lang, role): 4 for lang in ("en", "ja") for role in ("actors", "action")}
            or len({s["id"] for s in scenes}) != 16
            or len({s[k] for s in scenes for k in ("target", "foil", "forward", "inverse", "variant", "flipped")}) != 96):
        raise ValueError("Unpaired episode inventory")
    return data


def schedules(s, data):
    lang = s["language"]
    gaps = tuple(data["detours"][lang])
    neutral = data["neutral"][lang]
    a, b = s["target"], s["foil"]
    x, y = s["forward"], s["inverse"]
    fragment = s["fragment"]
    yield "only_a", a, neutral, gaps + (x,), {6: "target"}
    yield "only_b", neutral, b, gaps + (y,), {6: "foil"}
    yield "absent_b", a, neutral, gaps + (y,), {}
    yield "absent_a", neutral, b, gaps + (x,), {}
    yield "forward", a, b, gaps + (x,), {6: "target"}
    yield "inverse", a, b, gaps + (y,), {6: "foil"}
    yield "variant", a, b, gaps + (s["variant"],), {6: "target"}
    yield "flipped", a, b, gaps + (s["flipped"],), {6: "foil"}
    yield "exact_a", a, b, gaps + (a,), {6: "target"}
    yield "exact_b", a, b, gaps + (b,), {6: "foil"}
    yield "both_ab", a, b, gaps + (x, y), {6: "target", 7: "foil"}
    yield "both_ba", a, b, gaps + (y, x), {6: "foil", 7: "target"}
    yield "fragment", a, b, gaps + (fragment,), {}
    yield "choice", a, b, gaps + (s["choice"],), {}
    yield "spent_a", a, b, gaps + (x, fragment), {6: "target"}
    yield "spent_b", a, b, gaps + (y, fragment), {6: "foil"}


if __name__ == "__main__":
    task = sys.argv.pop(1)
    pins = PINS
    if task == "compact":
        pins = COMPACT
        task = sys.argv.pop(1)
    if task == "direction":
        word.main(task, pins, schedule=schedules, inventory=(SHA256, load()))
    else:
        word.dispatch(task, pins)
