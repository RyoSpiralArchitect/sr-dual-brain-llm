#!/usr/bin/env python3
"""Separate follow-up. Change the question possessor and check one-resident fallback."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_dialogue_flow as flow

cases, worker = flow.cases, flow.worker
NOUNS = "fa251f298dfcd72dfa05443a9f34858f8c4fac10b909224843dc546bf85617d6"
ENGINES = {arm: flow.ENGINES[arm] for arm in ("voice", "linked")}
ENGINES["owner"] = "6a09005e89d2a35377891ce61706b5676f860fab4c96dbf4d8f521f97d0322b3"


def swap():
    """Two topics crossed with two introductions, three owners and four layouts."""
    common = worker.direct.load()
    scenes = {s: (a, b) for s, _, a, b, _, _, _ in flow.scheduled("transfer")
              if s in {"ja1401", "ja1408"}}
    questions = {(s, p): qs[-1] for s, p, _, _, _, qs, _ in flow.scheduled("transfer")
                 if s in scenes and p.startswith("bare_self_")}
    for sid, (a, b) in scenes.items():
        x, y = questions[sid, "bare_self_a"], questions[sid, "bare_self_b"]
        for kind, template in (("from", "{}からも一点。"), ("whose", "もう少し{}の疑問に付き合ってください。")):
            for owner, phrase in (("self", "私"), ("other", "彼女"), ("nested", "私の同僚")):
                lead = template.format(phrase)
                for side, q, rival, answer in (("a", x, y, "target"), ("b", y, x, "foil")):
                    report = f"メモに「{rival}」と書いてある。"
                    for family, qs in (("before", (report+lead+q,)), ("after", (lead+q+report,)),
                                       ("split", (report+lead, "こういうことです。"+q)), ("bare", (lead, q))):
                        gold = {len(qs): answer} if owner == "self" else {}
                        yield sid+"_"+kind, f"{family}_{owner}_{side}", a, b, common["warmup"]["ja"], qs, gold


def single(panel="transfer", *, rows=None):
    """Keep just the source matching the outside question plus an unrelated QA."""
    common = worker.direct.load()
    for sid, probe, a, b, warm, qs, gold in (scheduled(panel) if rows is None else rows):
        if probe.split("_")[0] not in cases.FAMILIES:
            continue
        neutral = common["neutral"][sid[:2]]
        if probe.endswith("_a"):
            b = neutral
        else:
            a = neutral
        yield sid, probe, a, b, warm, qs, gold


def possession():
    data = cases.read_pinned(cases.DATA.with_name("unconscious_possession.json"), NOUNS)
    framing = cases.read_pinned(cases.DATA, cases.SHA256)["framing"]
    rows = list(cases.expand(data, framing, 15))
    cases.validate(rows)
    return rows

EXTRA = {
    "single": "6244b7d6812d66836599a2d320953e5dcf951947b0d96730dd59fe493287b4ba",
    "swaps": "22406fb89934e611947e2fe96388b8e2c1c0944ec6f1436d6f5b3fac461a8c7a",
    "possession": "4b25d226d8523a7250a1b1c1b2458a931f7d7687d61f8efd1ae4e05a50fded2e",
    "only": "e6c40c095da88d9e783f226bea230c01c9d3aa6e2a0353f92b01f3a3b9cf0d25"
}
RECHECK = (*flow.SCHEDULES, *cases.PROTECTED)


def scheduled(panel):
    if panel in RECHECK:
        return flow.scheduled(panel)
    builders = {"single": single, "swaps": swap, "possession": possession, "only": lambda: single("possession")}
    rows = list(builders[panel]())
    if len({r[2:6] for r in rows}) != len(rows) or worker.bench.digest(rows) != EXTRA[panel]:
        raise ValueError(f"Unpaired history or schedule drift: {panel}")
    return rows


def fixture(panel):
    return EXTRA[panel] if panel in EXTRA else flow.fixture(panel)


def main(*, panels=(*EXTRA, *RECHECK), engines=ENGINES, schedule=scheduled, pin=fixture):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=panels)
    parser.add_argument("arm", choices=engines)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    seed = os.environ.get("PYTHONHASHSEED")
    if args.archive is not None and args.panel != "corrected":
        parser.error("Use --archive with corrected only")
    rows = flow.scheduled(args.panel, args.archive) if args.archive else schedule(args.panel)
    args.rows = args.directory / f"{args.panel}{args.arm}{seed}.json"
    worker.run_worker(args, {engines[args.arm]}, pin(args.panel), inventory=rows)


if __name__ == "__main__":
    main()
