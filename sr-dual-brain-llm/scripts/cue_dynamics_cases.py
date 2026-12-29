"""Frozen evaluator stimuli. Runtime inputs are limited to the two sources and the turn text."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


FIXTURE = Path(__file__).resolve().parents[1] / "examples/unconscious_cue_dynamics.json"
SHA256 = "2ff684b36bd61f831d96a2ff190b9c1c53606b836937962a585a4370b596dcdb"
PAIRS = (("quote_then_keep", "quote_then_stop"),
         ("keep_then_quote", "stop_then_quote"),
         ("pick_target", "pick_foil"),
         ("nested_keep", "nested_stop"))
TIMING = ("reinforced", "reverse", "too_far", "omit_first", "omit_second", "interrupt")
ASSOCIATIONS = ("near", "detour", "reinforced", "reverse", "reported", "rival", "renew")


@dataclass(frozen=True)
class Case:
    family: str
    name: str
    question: str
    expected: str | None
    history: tuple[str, ...] = ()


def load():
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Frozen cue fixture changed")
    return json.loads(raw)


def cases(s, data):
    lang = s["language"]
    frame = data["instructions"][lang]
    focus, peer = s["focus"], s["rival"]
    a, b, c, d, e = s["clues"]
    gap = data["gaps"][lang]
    sep = " " if lang == "en" else "の"
    hybrid = focus.split(sep)[0] + sep + peer.split(sep)[1]
    values = dict(item=focus, other=peer, shared=s["shared"], hybrid=hybrid)
    # Quotation punctuation and attribution differ across four registers.
    fmt = {k: v.format(**values) for k, v in frame.items()}
    turns = s["register"]
    reports = data["reports"][lang][turns]
    for key in ("quote_then_keep", "quote_then_stop", "keep_then_quote", "stop_then_quote",
                "quoted_alone", "report_pause"):
        fmt[key] = reports[key].format(**values)

    rows = []
    for role, keys in (
        ("target", ("quote_then_keep", "keep_then_quote", "label", "pick_target",
                    "negated_stop", "attributed_keep")),
        ("foil", ("pick_foil", "nested_keep")),
        (None, ("quote_then_stop", "stop_then_quote", "quoted_alone", "nested_stop",
                "negated_keep", "uncertain", "broken", "conflict")),
    ):
        rows.extend(Case("quotation", key, fmt[key], role) for key in keys)

    x, y, z, w, blank = gap[:5]
    prefix = (a, x, y, b)
    for name, question, expected, history in (
        ("near", b, "target", (a,)),
        ("detour", b, "target", (a, x)),
        ("reinforced", c, "target", (*prefix, z, w)),
        ("reverse", c, "target", (b, x, y, a, z, w)),
        ("reported", b, "target", (a, fmt["report_pause"])),
        ("resume", fmt["resume"], "target", (a, fmt["stop"])),
        ("rival", e, "foil", (d, x)),
        ("renew", a, "target", (a, x, y, z, w, b)),
        ("alone", b, None, ()),
        ("too_far", b, None, (a, x, y)),
        ("cancelled", b, None, (a, fmt["stop"])),
        ("omit_first", c, None, (blank, x, y, b, z, w)),
        ("omit_second", c, None, (a, x, y, blank, z, w)),
        ("interrupt", c, None, (*prefix, fmt["stop"], w)),
        ("duplicate", a, None, (a, a)),
        ("cross", b, None, (d, x)),
    ):
        rows.append(Case("time", name, question, expected, history))

    rows.extend((
        Case("ordinary", "literal", s["target"], "target"),
        Case("ordinary", "implicit", s["implicit"], "target"),
        Case("ordinary", "peer", s["peer"], "foil"),
        Case("ordinary", "switch", fmt["switch"], "foil"),
        Case("ordinary", "weak", a, None),
        Case("ordinary", "shared", fmt["shared"], None),
        Case("ordinary", "mixed", fmt["mixed"], None),
        Case("ordinary", "independent", gap[5 + turns], None),
    ))
    for k, role in (("story_a", "target"), ("story_b", "foil"), ("aside", None), ("refusal", None)):
        rows.append(Case("authored", k, s[k], role))

    index = {p.name: p for p in rows}
    if len(index) != 44 or len(rows) != len(index) or sum(p.expected is None for p in rows) != 22:
        raise ValueError("Unbalanced cue branches")
    for left, right in PAIRS:
        def count(key):
            return Counter(re.findall(r"\w+", index[key].question.casefold()))

        if count(left) != count(right) or index[left].expected == index[right].expected:
            raise ValueError(f"Unmatched quotation pair {s['id']} {left}")
    return rows
