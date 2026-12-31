"""Counterbalanced transfer. Only questions and the two deposits reach the field."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cue_dynamics_cases import Case

FIXTURE = Path(__file__).resolve().parents[1] / "examples/unconscious_cue_order.json"
SHA256 = "e85ee63d26fd3e6ac7e9559f08d5cd4c001344d8180e2a5abe6ae4fbf5cdb1f8"
CONTEXT = FIXTURE.with_name("unconscious_cue_context.json")
CONTEXT_SHA = "25f471e500c2683d522dace971943918b96a49af275823f91317a3c01cb24894"
PAIRS = (("before_keep", "before_drop"), ("nested_keep", "nested_drop"), ("keep_a", "keep_b"))
ORDERS = ("target_first", "foil_first")


def load(*, context=False):
    raw = (CONTEXT if context else FIXTURE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != (CONTEXT_SHA if context else SHA256):
        raise ValueError("Frozen deposit order fixture changed")
    return json.loads(raw)


def cases(s, data):
    lang = s["language"]
    x, y = s["focus"], s["rival"]
    sep = " " if lang == "en" else "の"
    hybrid = x.split(sep)[0] + sep + y.split(sep)[1]
    varied = ("before_keep", "before_drop", "nested_keep", "nested_drop", "reported_stop")
    lines = {**data["lines"][lang], **dict(zip(varied, data["frames"][lang][s["register"]], strict=True))}
    prompt = {k: v.format(x=x, y=y, shared=s["shared"], hybrid=hybrid) for k, v in lines.items()}
    rows = []
    for role, keys in (
        ("target", ("before_keep", "keep_a", "title")),
        ("foil", ("nested_keep", "keep_b", "countermand")),
        (None, ("before_drop", "nested_drop", "quotation", "report", "doubt", "refuse")),
    ):
        rows.extend(Case("speech", k, prompt[k], role) for k in keys)

    a, b, c, d, e = s["clues"]
    u, v, w, z, extra, blank = data["detours"][lang]
    stop = prompt["withdraw"]
    for key, final, role, history in (
        ("adjacent", b, "target", (a,)),
        ("reported", b, "target", (a, prompt["reported_stop"])),
        ("reinforced", c, "target", (a, u, v, b, w, z)),
        ("reverse", c, "target", (b, u, v, a, w, z, extra)),
        ("revive", prompt["revive"], "target", (a, stop)),
        ("rival", e, "foil", (d, u)),
        ("cancelled", b, None, (a, stop)),
        ("too_far", b, None, (a, u, v)),
        ("omit_first", c, None, (blank, u, v, b, w, z)),
        ("omit_second", c, None, (a, u, v, blank, w, z)),
        ("interrupt", c, None, (a, u, v, b, stop, z)),
        ("duplicate", a, None, (a, a)),
    ):
        rows.append(Case("time", key, final, role, history))
    rows.extend((
        Case("ordinary", "implicit", s["implicit"], "target"),
        Case("ordinary", "peer", s["peer"], "foil"),
        Case("ordinary", "shared", prompt["common"], None),
        Case("ordinary", "mixed", prompt["cross"], None),
    ))
    for k, role in (("story_a", "target"), ("story_b", "foil"), ("aside", None), ("refusal", None)):
        rows.append(Case("authored", k, s[k], role))
    index = {p.name: p for p in rows}
    if len(index) != 32 or len(rows) != len(index) or sum(p.expected is None for p in rows) != 16:
        raise ValueError("Unbalanced order study")
    for left, right in PAIRS:
        tokens = [Counter(re.findall(r"\w+", index[k].question.casefold())) for k in (left, right)]
        if tokens[0] != tokens[1] or index[left].expected == index[right].expected:
            raise ValueError(f"Unmatched speech contrast {s['id']} {left}")
    return rows
