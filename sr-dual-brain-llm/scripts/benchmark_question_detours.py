"""Observe pending ownership and source availability. Never expose them to the model."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_quoted_owner as quoted
import question_detour_cases as cases

worker = cases.prior.worker
CUT_FROM = "twelve"
ENGINES = {
    "closing": "e4afde3301d22736a129f85ca6b66ee562344485b083152ac6d76f1e10703ac3",
    "mixed": "4a47869fb06596a7135d7bbb7f6695285ef095108112da713ccc6837e038500c",
    "cut": "3d5f6a663be5e6b823cc61c753f78c7810928bc210834018b3e93f7ed9338947",
    "adjacent": "a0623d87a29e431e26500c62ede0abfbb152a95b8a2d96cc42b3f7970fefa098",
    "four": "61799217291297dd4c3b4253987880400033400abda57636d1f7d86c01ec6a36",
    "twelve": "b20a6df05b3d70f5f1265205ed3284c030c36fbcb1e3d81728535755d2cf7b38",
    "wide": "5bd26141af1db4b6d3406e511b804bd2eecfe48db1aa3548b436d58a9e0b0243",
}

# The previous study recorded these complete observation arrays for both seeds.
REFERENCE = {
    "corrected": "266950e9a849cf9e5c06225c8a6111e139ebe8de5e9b1d3d16fba18420270d30",
    "courtesy": "0c5d793797cfeb5afd1ecfa099dc9fe661cbae288d1fd8f951e4010ef8cae937",
    "quote": "082582fb49d19a5a3fe5d167b18639fdffa9082cf58bab7967936a2aae141b8a",
}


def inventory(panel):
    if panel == "quote":
        return quoted.scheduled(panel), quoted.PIN
    if panel in REFERENCE:
        return quoted.study.scheduled(panel), quoted.study.fixture(panel)
    return cases.scheduled(panel), cases.PINS[panel]


def snapshot(session, sources):
    """Read-only. Only categorical status for the two original deposits."""
    field = session.unconscious
    link = field._question_link
    if link is None:
        owner = "none"
    elif link.repeat is not None:
        owner = "repeat"
    elif link.personal is None:
        owner = "expired"
    else:
        owner = "self" if link.personal else "other"
    available = {(t.seed_id, t.qid) for t in session.memory.past_qas}
    cached = {(seed.seed_id, seed.source_qid): seed for seed in field._seed_cache}
    status = {}
    for role, record in sources.items():
        key = record.seed_id, record.qid
        if key not in available or key not in cached:
            status[role] = "absent"
        elif not cached[key].salient or not cached[key].incubated:
            status[role] = "weak"
        else:
            status[role] = "present"
    return dict(owner=owner, gap=getattr(link, "gap", 0), **status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=(*cases.PINS, *REFERENCE))
    parser.add_argument("arm", choices=ENGINES)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.rows = args.directory / f"{args.panel}{args.arm}{os.environ['PYTHONHASHSEED']}.json"
    schedule, pin = inventory(args.panel)
    worker.run_worker(args, {ENGINES[args.arm]}, pin, inventory=schedule,
                      snapshot=None if args.panel in REFERENCE else snapshot)
