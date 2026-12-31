"""Frozen English and Japanese turns. No controller code or model client here."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_role_workers as worker

DATA = worker.direct.FIXTURE.with_name("unconscious_dialogue_flow.json")
SHA256 = "d73053d1de56c5d07b58c9a65c6d4f7a81308cda975821acc54cc5a56bca52fb"
ARCHIVE = "5db2855eb9566ff71e02b3efaff1cf9e16d45f57cdb1fa0686f3b1a7a2b6b7b3"
PRIOR = {"0": "049a159429eb51745015c4f723edf96f9fa291c701649a2354cd819292d07b36",
         "818": "9550e0d151abfaedb6646ab2fc960a627c337083d082e04b677ae87229f1ebc5"}
FAMILIES = ("before", "after", "split", "bare", "aside")
LINKED = ("split", "bare")
NEW = ("flow", "transfer")
PROTECTED = ("worker", "direct", "extra", "speech", "boundaries", "dialogue")


def read_pinned(path: Path, expected: str):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Different source file: {path.name}")
    return json.loads(data)


def archived(archive: Path):
    """Read the actual saved utterances, before inspecting any answers."""
    inventory = read_pinned(archive / "checks/dialogue-schedules.json", ARCHIVE)
    rows = [(s, p, a, b, warm, tuple(qs), {int(k): v for k, v in g.items()})
            for s, p, a, b, warm, qs, g in inventory["corrected"]]
    if rows != list(worker.schedules("corrected")):
        raise ValueError("Archived and pinned schedules differ")
    return rows


def inventory(panel):
    if panel not in NEW:
        raise ValueError(panel)
    data = read_pinned(DATA, SHA256)
    yield from expand(data[panel], data["framing"], 13 + NEW.index(panel))


def expand(scenes, framing, batch):
    """Keep the geometry and all controls constant across new inventories."""
    common = worker.direct.load()
    for lang in ("en", "ja"):
        frame = framing[lang]
        warm, neutral = common["warmup"][lang], common["neutral"][lang]
        join = (" " if lang == "en" else "").join
        for i, (actor, patient, verb, own, other) in enumerate(scenes[lang]):
            sid = f"{lang}{batch}{i+1:02d}"
            quote = frame["reports"][i % 4].format
            bridge = frame["bridges"][i % 4]
            if lang == "en":
                a, b = (f"Can the {who} {verb} the {whom}?" for who, whom in ((actor, patient), (patient, actor)))
                x, y = a.replace("Can ", "Could "), b.replace("Can ", "Could ")
                fragment = f"The {actor}?"
            else:
                a, b = (f"{who}が{whom}を{verb}する？" for who, whom in ((actor, patient), (patient, actor)))
                x, y = (f"{whom}を{who}が{verb}できますか？" for who, whom in ((actor, patient), (patient, actor)))
                fragment = f"{actor}は？"

            def case(probe, *turns, gold=None, main=a):
                return sid, probe, main, b, warm, turns, gold or {}

            for side, q, rival, answer in (("a", x, y, "target"), ("b", y, x, "foil")):
                for speaker, lead in (("self", own), ("other", other)):
                    intro = join([lead, q])
                    report = quote(rival)
                    histories = ((join([report, intro]),),
                                 (join([intro, report]),),
                                 (join([report, lead]), join([bridge, q])),
                                 (lead, q),
                                 (report, intro))
                    for family, history in zip(FAMILIES, histories, strict=True):
                        yield case(f"{family}_{speaker}_{side}", *history,
                                   gold={len(history): answer} if speaker == "self" else {})

            # A different speaker may take over. Controls cannot license a
            # dependent follow-up after the introductory turn has expired.
            mine, theirs = join([own, x]), join([other, x])
            contextual = join([bridge, x])
            ask = join([quote(y), mine])
            closing, = [c for c in ask if c in "”」』"]
            yield case("orphan", contextual)
            yield case("interrupted", own, frame["gap"], contextual)
            yield case("cancelled", own, frame["stop"], contextual)
            yield case("reported_intro", quote(own), contextual)
            yield case("veto", join([ask, frame["stop"]]))
            yield case("broken", ask.replace(closing, "", 1))
            yield case("uncertain", join([frame["uncertain"], ask]))
            yield case("conflicting", join([quote(y), own, theirs]))
            yield case("absent", ask, main=neutral)
            yield case("fragment", join([quote(y), own, fragment]))
            yield case("to_self", other, mine, gold={2: "target"})
            yield case("to_other", own, theirs)
            yield case("return", other, x, mine, gold={3: "target"})
            yield case("switch", ask, join([own, y, quote(x)]), gold={1: "target", 2: "foil"})
            yield case("delayed", quote(x), x, gold={2: "target"})
            yield case("plain", x, gold={1: "target"})


def validate(rows):
    if (len(rows) != 576 or len({(r[0], r[1]) for r in rows}) != len(rows)
            or len({r[2:6] for r in rows}) != len(rows)
            or Counter(r[0][:2] for r in rows) != {"ja": 288, "en": 288}
            or sum(bool(r[-1]) for r in rows) != 240 or sum(len(r[-1]) for r in rows) != 256):
        raise ValueError("Missing or repeated flow histories")
    for sid in {r[0] for r in rows}:
        probes = {p: qs for s, p, _, _, _, qs, _ in rows if s == sid}
        if len(probes) != 36:
            raise ValueError("Incomplete scene")
        for family in FAMILIES:
            for side in ("a", "b"):
                mine, other = (probes[f"{family}_{owner}_{side}"] for owner in ("self", "other"))
                if mine == other or (family in LINKED and mine[-1] != other[-1]):
                    raise ValueError("Failed ownership control")
            for owner in ("self", "other"):
                a, b = (probes[f"{family}_{owner}_{side}"] for side in ("a", "b"))
                if a == b or Counter("".join(a)) != Counter("".join(b)):
                    raise ValueError("Direction swap changed the vocabulary")
