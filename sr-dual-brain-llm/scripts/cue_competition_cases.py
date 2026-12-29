"""Frozen bilingual probes. No labels or branch identifiers enter the controller."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cue_dynamics_cases import Case

FIXTURE = Path(__file__).resolve().parents[1] / "examples/unconscious_cue_competition.json"
SHA256 = "f40d483b575784c9c6e3d953e0c559ffabfc6b4135d002bccfc72ed5c38c8e27"
# History index of the controlled detour, counting the first branch turn as one.
STORED = {"neutral": 5, "setting": 5, "polysemy": 5, "boundary": 6, "bare": 5, "switch": 5}


def load():
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Competition stimuli changed")
    data = json.loads(raw)
    scenes = data["scenes"]
    if (Counter(s["language"] for s in scenes) != {"en": 16, "ja": 16}
            or len({s["id"] for s in scenes}) != 32
            or len({s[k] for s in scenes for k in ("focus", "rival")}) != 64):
        raise ValueError("Repeated scene or topic")
    for s in scenes:
        for i, j in (("focus", "target"), ("rival", "foil")):
            if s[i] not in s[j].casefold() or s["place"] not in s[j].casefold():
                raise ValueError("Missing subject or setting")
    return data


def cases(s, data):
    lang = s["language"]
    x, y = s["focus"], s["rival"]
    sep, gap = (" ", " ") if lang == "en" else ("の", "")
    hybrid = x.split(sep)[0] + sep + y.split(sep)[1]
    args = dict(x=x, y=y, place=s["place"], hybrid=hybrid)
    lines = {k: v.format(**args) for k, v in data["lines"][lang].items()}
    keep, frame, peer, later, defer, close, quote, report = (
        v.format(**args, line="{line}") for v in data["frames"][lang][s["register"]])
    rows = [
        Case("focus", "plain_x", keep, "target"), Case("focus", "framed_x", frame, "target"),
        Case("focus", "plain_y", peer, "foil"), Case("focus", "framed_y", later, "foil"),
        Case("speech", "keep", quote.format(line=defer) + gap + keep, "target"),
        Case("speech", "stop", quote.format(line=keep) + gap + defer, None),
        Case("speech", "transfer", defer + gap + peer, "foil"),
        Case("speech", "defer", defer, None), Case("speech", "close", close, None),
        Case("speech", "reported", report, None), Case("speech", "mixed", lines["mixed"], None),
        Case("speech", "doubt", lines["doubt"], None),
        Case("authored", "request", s["request"], "target"),
        Case("authored", "question", s["question"], "foil"),
        Case("authored", "decline", s["decline"], None),
        Case("authored", "aside_only", s["aside_only"], None),
    ]
    a, b, c, d, e = s["clues"]
    u, v, w, z, extra, blank = data["detours"][lang]
    p, h, stop = s["aside"], s["homonym"], lines["stop"]
    prefix = (a, u, v, b)
    for probe, question, role, history in (
        ("near", b, "target", (a,)),
        ("attributed", b, "target", (a, quote.format(line=defer))),
        ("neutral", c, "target", (*prefix, w)),
        ("setting", c, "target", (*prefix, p)),
        ("polysemy", c, "target", (*prefix, h)),
        ("boundary", c, "target", (b, u, v, a, w, p, z)),
        ("switch", e, "foil", (*prefix, d)),
        ("restart", keep, "target", (a, stop)),
        ("missing_a", c, None, (blank, u, v, b, p)),
        ("missing_b", c, None, (a, u, v, blank, p)),
        ("expired", c, None, (*prefix, w, p, z, extra)),
        ("bare", c, None, (*prefix, lines["place"])),
        ("rival", c, None, (*prefix, d)),
        ("interrupt", c, None, (*prefix, defer)),
        ("cancelled", b, None, (a, stop)),
        ("duplicate", a, None, (a, a)),
    ):
        rows.append(Case("history", probe, question, role, history))
    if (len(rows) != 32 or len({p.name for p in rows}) != 32
            or sum(p.expected is None for p in rows) != 16
            or len({(p.history, p.question) for p in rows}) != 32):
        raise ValueError("Duplicate or unbalanced decision")
    left, right = (Counter(re.findall(r"\w+", p.question.casefold())) for p in rows[4:6])
    if left != right:
        raise ValueError("Different speech tokens in a quote pair")
    return rows
