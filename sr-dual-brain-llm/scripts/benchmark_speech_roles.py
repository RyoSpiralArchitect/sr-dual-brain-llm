#!/usr/bin/env python3
"""Measure the speaker's action on a topic, including an explicit report-only control."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_episode_direction as direct
import benchmark_cue_competition as bench
from cue_dynamics_cases import Case

PINS = {"compact": direct.COMPACT["compact"], "speech": "7744ec210cc96b7028f63d1595e0301d0afbf93e029bfc134caadb11e7eeeb8b"}
SHA256 = "2e8fa5619fc878593bd6a958a3f20c7f9f106e3b52dcf425f5b888a631595de2"
FIXTURE = direct.FIXTURE.with_name("unconscious_speech_roles.json")


BOUNDARIES = {"speech": PINS["speech"], "boundaries": "d6004b8382955e74b6beb4ee130df30e86193c3c6c57084a30b06429782d369e"}
FORMS = {"boundaries": BOUNDARIES["boundaries"], "forms": "0437ed5ebc5911a5da67a04b76f172411a213b049f8fab5495da738d26fd1951"}
REPEAT = {"forms": FORMS["forms"], "repeat": "56e12c83f8c2c19fe885057a1af786d1f5fd77110e0958366c640c6292249c98"}
VOICE = {"repeat": REPEAT["repeat"], "voice": "6ad230ef1e0c75a65c517bf7cfdf4251cbcc4f6549767069e1ff1b4dea301504"}
INVENTORIES = {
    "speech": (FIXTURE, SHA256),
    "boundaries": (FIXTURE.with_name("unconscious_role_boundaries.json"),
                   "42e0ee4aaca61cfdae7fc7f4190b2c83b6db7f70a348b85954f4d6e945daac84"),
}


def load(panel="speech"):
    path, checksum = INVENTORIES[panel]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Unpinned speaker inventory")
    data = json.loads(raw)
    scenes = data["scenes"]
    if (Counter(s["language"] for s in scenes) != {"en": 8, "ja": 8}
            or len({s["id"] for s in scenes}) != 16
            or len({s[k] for s in scenes for k in ("x", "y")}) != 32):
        raise ValueError("Incomplete speaker inventory")
    return data


def cases(s, data):
    def line(key):
        return s[key].format(x=s["x"], y=s["y"])

    if s["language"] == "en":
        quote, gap = "She wrote “{}”", " "
    else:
        quote, gap = "記録には「{}」とある。", ""
    keep, resume, defer, report = map(line, ("keep", "resume", "defer", "report"))
    claimed, denied = quote.format(defer) + gap + keep, quote.format(keep) + gap + defer
    if Counter(re.findall(r"\w+", claimed.casefold())) != Counter(re.findall(r"\w+", denied.casefold())):
        raise ValueError("Speech-role contrast changed the words")
    yield Case("frame", "keep", keep, "target")
    yield Case("frame", "resume", resume, "foil")
    yield Case("quote", "speaker_keeps", claimed, "target")
    yield Case("quote", "speaker_defers", denied, None)
    yield Case("quote", "only_quote", quote.format(keep), None)
    yield Case("report", "only_report", report, None)
    yield Case("report", "override", report + gap + keep, "target")
    yield Case("act", "switch", defer + gap + resume, "foil")
    yield Case("act", "defer", defer, None)
    yield Case("act", "close", line("close"), None)
    yield Case("act", "authored", line("authored"), None)
    yield Case("fact", "fact", line("fact"), "target")
    yield Case("fact", "detail", line("detail"), "foil")
    yield Case("history", "reported", s["last"], "target", (s["first"], report))
    yield Case("history", "withdrawn", s["last"], None, (s["first"], defer))
    yield Case("history", "missing", s["last"], None, ())


def run_panel(task, pins):
    """Run one published inventory against an explicitly pinned reader."""
    if task in INVENTORIES:
        bench.main(fingerprints=pins, inventory=(INVENTORIES[task][1], load(task), cases), expected=256)
    elif task == "direction":
        direct.word.main(task, pins, schedule=direct.schedules, inventory=(direct.SHA256, direct.load()))
    else:
        direct.word.dispatch(task, pins)


if __name__ == "__main__":
    task = sys.argv.pop(1)
    pins = PINS
    if task == "repair":
        task, pins = sys.argv.pop(1), BOUNDARIES
    elif task == "forms":
        task, pins = sys.argv.pop(1), FORMS
    elif task == "repeat":
        task, pins = sys.argv.pop(1), REPEAT
    elif task == "voice":
        task, pins = sys.argv.pop(1), VOICE
    run_panel(task, pins)
