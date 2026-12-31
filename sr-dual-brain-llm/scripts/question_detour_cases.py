"""Frozen owner pairs with prefix-matched, non-repeating social detours."""
from __future__ import annotations

from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dialogue_flow_cases as prior

DATA = prior.DATA.with_name("unconscious_question_detours.json")
SOURCE = "5d9461cd082a92f4f0497262dc51d57ca461db87b3a12bccd6b7017082dd3cdf"
SMALLTALK = "7e4e1e4cf512e805dcd208469346e79945d8800a60aab5d98c633b0a467cd058"
EXTRA = ("composed", "ambient", "interrupt")
FOLLOW_UP = "further", "reminder"
RETURNS = "717741529717c8a9541e154f4880b7f93ad628fa43eaa2c8a9d7978e7031e004"
CHAT_GAPS = (0, 1, 3, 6, 12, 13)
TRIAL = (0, 1, 4, 5, 12, 13, 24, 25)
FRESH = (0, 1, 2, 4, 8, 12, 16, 24, 25, 32)
RESTATED = (24, 25, 32)
FIT = ("trial", "breaks")
TEST = ("distance", "sparse", "restated", "boundaries")
PAIRED = ("trial", "distance", "sparse", "composed", "ambient", *FOLLOW_UP)
LENGTHS = dict(trial=TRIAL, distance=FRESH, sparse=FRESH, restated=RESTATED,
               composed=CHAT_GAPS, ambient=CHAT_GAPS[1:], further=(0, 2, 12, 13), reminder=CHAT_GAPS[2:])
PINS = {
    "trial": "6ff58d73a0fa3bb802072cfa887a7bc6c3b22d6eb26d70d26b13f93656e9e1cd",
    "breaks": "88e1a235e1222ffed20c2ed33b52ceb04466e63576ba4bc903eadae5797f454f",
    "distance": "ce5db6440cc552a26642b4730f568b95789457600e0f415f679abe70694fc087",
    "sparse": "bd1d9adc21e4815602438c4c4c6db26a52d977688657911128e700e305bfddec",
    "restated": "ba3a852092d77b2fac99eb1df221fe97b79573f6afb5706a07b57e552984340b",
    "boundaries": "8b2ef989a2862efef3963b942208290de71a30126148da8e402f21fdc5288a68",
    "composed": "3c3a3f6b4ba5f095c91c2feedd75a7e176710450fadfc88e2f2b4c76a5c5fa27",
    "ambient": "087ec2d8a9f3acc084befda6e960e0c4b80f35eb0f6e6b6850baabb1af0f8844",
    "interrupt": "33b5b20b2712805c1a52c6ceac09ca7061a87ef0f8df6564111668e222fc2487",
    "further": "167f920ad778a15f4f2a6da0b9a3694b94e2264aadfa9a3218bdcdf57ae3583b",
    "reminder": "7e094ca973dd4199cdcfce43d9fd1594bd124b604a571ef40fcd255f3072b123",
}


def _histories(panel):
    data = prior.read_pinned(DATA, SOURCE)
    framing = prior.read_pinned(prior.DATA, prior.SHA256)["framing"]
    common = prior.worker.direct.load()
    stage = "fit" if panel in FIT else "fresh"
    rows = list(prior.expand(data[stage], framing, 17 if panel in FIT else 18))
    turns = {(s, p): qs for s, p, a, b, warm, qs, gold in rows}
    for s, p, a, b, warm, _, _ in rows:
        if p != "bare_self_a":
            continue
        lang, i = s[:2], int(s[-2:]) - 1
        deck = data["aside"][stage][lang]
        offset = 7 * i % len(deck)
        aside = tuple(deck[offset:] + deck[:offset])
        if len(set(aside)) != len(aside) or len(aside) < max(TRIAL if panel in FIT else FRESH):
            raise ValueError("Repeated or truncated detour")
        neutral = common["neutral"][lang]
        own, guest = (turns[s, f"bare_{who}_a"][0] for who in ("self", "other"))
        for side, expected in (("a", "target"), ("b", "foil")):
            if panel in FIT and side != ("a" if i % 2 == 0 else "b"):
                continue
            x, y = a, b
            if panel == "sparse" or (panel == "trial" and i >= 2):
                if side == "a":
                    y = neutral
                else:
                    x = neutral
            bare = turns[s, "bare_self_" + side][1]
            bridge = turns[s, "split_self_" + side][1]
            resume = data["resumption"][lang][i % 4] + bare

            def case(probe, history, answer=False):
                return s, probe + "_" + side, x, y, warm, history, {len(history): expected} if answer else {}

            if panel not in LENGTHS:
                for k, stop in enumerate(data["stop"][lang]):
                    yield case(f"break{k}", (own, *aside[:2], stop, aside[2], bridge))
                # Both the new lead and a genuine new topic override a prior owner.
                yield case("takeover", (guest, *aside[:2], own, aside[2], bridge), True)
                yield case("forward", (own, *aside[:2], guest, aside[2], bare))
                yield case("orphan", (*aside[:2], bridge))
                yield case("unbound", (*aside[:2], resume))
                yield case("new", (guest, *aside[:2], framing[lang]["gap"], bare), True)
                yield case("quoted", (own, *aside[:2], framing[lang]["reports"][i % 4].format(guest), bridge))
                continue

            for gap in LENGTHS[panel]:
                if panel == "restated":
                    yield case(f"{gap}_again_self", (guest, *aside[:gap], own, bare), True)
                    yield case(f"{gap}_again_other", (own, *aside[:gap], guest, bare))
                    continue
                for kind, q in (("bare", bare), ("bridge", bridge), ("resume", resume)):
                    yield case(f"{gap}_{kind}_self", (own, *aside[:gap], q), True)
                    yield case(f"{gap}_{kind}_other", (guest, *aside[:gap], q))


def _smalltalk(panel):
    data = prior.read_pinned(DATA.with_name("unconscious_question_smalltalk.json"), SMALLTALK)
    framing = prior.read_pinned(prior.DATA, prior.SHA256)["framing"]
    original = prior.read_pinned(DATA, SOURCE)
    if panel == "further":
        scenes = prior.read_pinned(DATA.with_name("unconscious_question_returns.json"), RETURNS)
        rows = list(prior.expand(scenes, framing, 20))
    else:
        rows = list(prior.expand(data["scenes"], framing, 19))
    turns = {(s, p): qs for s, p, a, b, warm, qs, gold in rows}
    for s, p, a, b, warm, _, _ in rows:
        lang, i = s[:2], int(s[-2:]) - 1
        side, expected = ("a", "target") if i % 2 == 0 else ("b", "foil")
        if p != "bare_self_" + side:
            continue
        own, bare = turns[s, p]
        guest, _ = turns[s, "bare_other_" + side]
        bridge = turns[s, "split_self_" + side][1]
        resume = original["resumption"][lang][i] + bare
        deck = data["composed"][lang]
        off = (3 * i + (2 if panel == "further" else 0)) % len(deck)
        chat = deck[off:] + deck[:off]
        if panel in ("ambient", "reminder"):
            chat[0] = data["ambient"][lang][i]

        def case(probe, history, answer=False):
            return s, probe + "_" + side, a, b, warm, history, {len(history): expected} if answer else {}

        if panel == "interrupt":
            for k, stop in enumerate(data["breaks"][lang]):
                yield case(f"break{k}", (own, chat[0], stop, chat[1], bridge))
            yield case("takeover", (guest, chat[0], own, chat[1], resume), True)
            yield case("forward", (own, chat[0], guest, chat[1], bare))
            yield case("new", (guest, chat[0], framing[lang]["gap"], bare), True)
            yield case("independent", (guest, chat[0], framing[lang]["gap"], own, bare), True)
            continue
        for n in LENGTHS[panel]:
            for kind, q in (("bare", bare), ("bridge", bridge), ("resume", resume)):
                for label, lead in (("self", own), ("other", guest)):
                    prefix = (*chat[:n-1], lead) if panel == "reminder" else chat[:n]
                    yield case(f"{n}_{kind}_{label}", (lead, *prefix, q), label == "self")


def pairs(rows, *, reminder=False):
    def suffix(history):
        if not reminder:
            return history[1:]
        if history[-2] != history[0]:
            raise ValueError("The restated lead must be identical")
        return (*history[1:-2], history[-1])

    for mine, guest in zip(rows[::2], rows[1::2], strict=True):
        if (mine[0] != guest[0] or mine[1].replace("_self_", "_other_") != guest[1]
                or mine[2:5] != guest[2:5] or mine[5][0] == guest[5][0]
                or suffix(mine[5]) != suffix(guest[5]) or guest[6]
                or mine[6] != {len(mine[5]): "target" if mine[1].endswith("_a") else "foil"}):
            raise ValueError("Unmatched owner pair")
        yield mine, guest


def scheduled(panel):
    rows = list(_smalltalk(panel) if panel in (*EXTRA, *FOLLOW_UP) else _histories(panel))
    if (len({r[2:6] for r in rows}) != len(rows)
            or Counter(r[0][:2] for r in rows) != {"ja": len(rows)//2, "en": len(rows)//2}
            or prior.worker.bench.digest(rows) != PINS[panel]):
        raise ValueError(f"Different or incomplete detour inventory for {panel}")
    if panel in PAIRED:
        list(pairs(rows, reminder=panel == "reminder"))
    return rows
