"""An unmarked observation, a social cue and a complete event are separate turns."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_question_detours as primary

cases, worker = primary.cases, primary.worker
SOURCE = "1012c5004eb39fe0454770bcc8ceae70bf0e6045f3c9671a8f20c208aff5b81c"
GAPS = (0, 1, 2, 4, 8, 12, 13)
PINS = {
    "returning": "6e862a6a89675d395beaf4269582a4fda7ffcdff5d1cff73e0ecaf3802ce8ab9",
    "removed": "1e2a2dd2394826aed0f60ddd1ece4a2b3ca0b982eb22076cc55cc9fc4f2d7866",
    "interruption": "1c346c6a5bfcc65aab702d6bc00e26f9c21c7fb76939a3570c31a50b7e77d501",
}
ENGINES = {
    "closing": primary.ENGINES["closing"],
    "number": "dbb1067e93472a132abc4cdfa1f1d86fb3b4645bdf92de3ae58acf672b8005fc",
    "dormant": "7a29ffedd061cd129fe4d0aa2fc2b556a456c4472dcc90f93ff6b954781a2b6a",
}


def expand(panel):
    read = cases.prior.read_pinned
    data = read(cases.DATA.with_name("unconscious_question_recovery.json"), SOURCE)
    frame = read(cases.prior.DATA, cases.prior.SHA256)["framing"]
    resume = read(cases.DATA, cases.SOURCE)["resumption"]
    inventory = list(cases.prior.expand(data["scenes"], frame, 21))
    index = {(s, p): qs for s, p, a, b, warm, qs, gold in inventory}
    for s, p, a, b, warm, _, _ in inventory:
        lang, i = s[:2], int(s[-2:]) - 1
        side, answer = ("a", "target") if i % 2 == 0 else ("b", "foil")
        if p != "bare_self_" + side:
            continue
        own, bare = index[s, p]
        guest = index[s, "bare_other_" + side][0]
        bridge = index[s, "split_self_" + side][1]
        back = resume[lang][i % 4] + bare
        remarks, chat = data["remarks"][lang], data["social"][lang]
        off = 2 * i
        aside = (remarks[i], *chat[off:], *chat[:off])

        def row(label, seq, wanted=False):
            return s, label + "_" + side, a, b, warm, seq, {len(seq): answer} if wanted else {}

        if panel == "interruption":
            for k, stop in enumerate(data["stop"][lang]):
                # Test both return forms after an interrupt, in separate sessions.
                for label, cue in (("bridge", bridge), ("resume", back)):
                    yield row(f"stop{k}_{label}", (own, *aside[:2], stop, aside[2], cue))
            yield row("takeover", (guest, *aside[:2], own, aside[2], back), True)
            yield row("forward", (own, *aside[:2], guest, aside[2], bare))
            yield row("independent", (guest, *aside[:2], frame[lang]["gap"], bare), True)
            yield row("orphan", (*aside[:2], bridge))
            continue
        if panel == "removed":
            aside = (remarks[i], remarks[(i+1) % len(remarks)])
        for n in ((2,) if panel == "removed" else GAPS):
            for label, end in (("bare", bare), ("bridge", bridge), ("resume", back)):
                for who, lead in (("self", own), ("other", guest)):
                    yield row(f"{n}_{label}_{who}", (lead, *aside[:n], end), who == "self")


def scheduled(panel):
    rows = list(expand(panel))
    if (worker.bench.digest(rows) != PINS[panel]
            or len({r[2:6] for r in rows}) != len(rows)):
        raise ValueError(f"Unpinned or duplicated recovery cases in {panel}")
    if panel != "interruption":
        list(cases.pairs(rows))
    return rows


def snapshot(session, sources):
    before = primary.snapshot(session, sources)
    link = session.unconscious._question_link
    before["stage"] = getattr(link, "stage", "direct") if link and link.personal else "none"
    return before


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PINS)
    parser.add_argument("arm", choices=ENGINES)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.rows = args.directory / f"{args.panel}{args.arm}{os.environ['PYTHONHASHSEED']}.json"
    worker.run_worker(args, {ENGINES[args.arm]}, PINS[args.panel], inventory=scheduled(args.panel), snapshot=snapshot)
