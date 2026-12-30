"""Frozen bilingual role reversals, controls and full delivery schedules."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re


FIXTURE = Path(__file__).resolve().parents[1] / "examples/unconscious_cue_roles.json"
SHA256 = "5a955ea958e8be272ba87a78f998fcc30f51ef1a23294cdd40e0ca07b4ccd81e"
# Turn six is the planned word collision, independent of any actual delivery.
COLLISIONS = ("category", "referent", "authored", "both", "both_referent",
              "reversed", "reversed_referent", "coordinated", "fragment")


def tokens(text):
    return Counter(re.findall(r"[a-z]+|[一-鿿々]+|[ァ-ヺー]+|[ぁ-ん]+", text.casefold()))


def probes(s, data):
    lang = s["language"]
    a, b, d, e = s["clues"]
    u, v, w, z, extra, blank = data["detours"][lang]
    prefix = a, u, v, b
    h, k, q, inverse = (s[field] for field in ("aside", "related", "question", "reverse"))
    x, y = s["anchor"], s["word"]
    mixed = f"The {x} and the {y}?" if lang == "en" else f"{x}と{y}は？"
    reported = f"She asked “{q}”" if lang == "en" else f"彼女は「{q}」と聞いた。"
    fragment = f"{x} / {y}?"
    target = {6: "target"}
    yield "category", (*prefix, h, q), target
    yield "referent", (*prefix, k, q), target
    yield "authored", (*prefix, h, s["authored"]), target
    yield "neutral", (*prefix, w, q), target
    yield "delayed", (*prefix, h, z, extra, q), {8: "target"}
    yield "both", (*prefix, h, q, z, h), {**target, 8: "detour"}
    yield "both_referent", (*prefix, k, q, z, k), {**target, 8: "detour"}
    yield "aside", (*prefix, h, z, extra, h), {8: "detour"}
    yield "paraphrase", (*prefix, h, z, extra, s["paraphrase"]), {8: "detour"}
    yield "switch", (*prefix, d, e), {6: "foil"}
    yield "reversed", (*prefix, h, inverse), {}
    yield "reversed_referent", (*prefix, k, inverse), {}
    yield "coordinated", (*prefix, h, mixed), {}
    yield "fragment", (*prefix, h, fragment), {}
    yield "reported", (*prefix, h, reported), {}
    yield "missing_first", (blank, u, v, b, h, z, q), {}
    yield "missing_second", (a, u, v, blank, h, q), {}
    yield "withdraw", (*prefix, h, data["cancel"][lang], q), {}
    yield "displaced", (*prefix, d, q), {}
    yield "expired", (*prefix, h, w, z, extra, q), {}


def load():
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unpinned role histories")
    return validate(json.loads(raw), per_cell=8)


def validate(data, *, per_cell):
    scenes = data["scenes"]
    if (Counter((s["language"], s["focus"]) for s in scenes) != {
            (lang, frame): per_cell for lang in ("en", "ja") for frame in ("predicate", "property")}
            or any(len({s[k] for s in scenes}) != len(scenes) for k in
                   ("id", "anchor", "word", "target", "foil", "question", "reverse", "authored"))):
        raise ValueError("Unbalanced role inventory")
    for s in scenes:
        rows = list(probes(s, data))
        if (len(rows) != 20 or len({p for p, _, _ in rows}) != 20
                or len({t for _, t, _ in rows}) != 20 or sum(bool(g) for _, _, g in rows) != 10
                or tokens(s["question"]) != tokens(s["reverse"])
                or any(tokens(s[k])[w] != 1 for k in ("question", "reverse", "authored")
                       for w in (s["anchor"], s["word"]))
                or any(tokens(s[k])[s["word"]] != 1 for k in ("aside", "related"))):
            raise ValueError(f"Unpaired contrast in {s['id']}")
    return data
