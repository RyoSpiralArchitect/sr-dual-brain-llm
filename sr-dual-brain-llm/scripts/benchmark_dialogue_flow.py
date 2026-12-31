#!/usr/bin/env python3
"""Replay archived questions or cross the speaker and the event in a real local worker."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dialogue_flow_cases as cases

worker = cases.worker
ENGINES = {
    "reset": "afcdaba3ad82c41816c257b8f0e57e4b0f9e2c7301c525836a8000e379c46bb8",
    "linked": "e0d0fd3feeb72d2917aa41bc694cd9fb609267430cd5a9e3c1ef1ab3ddda6e65",
    "local": "ac9ff9b9768a2678ba4ef169040a4006fb3161a404ff143ad50460d85af58038",
    "voice": worker.ENGINES["voice"],
    "noun": "798f026c9169b64b44eec69d9a24c9c3a25831f75ef301eb8be8bb21e43ad187",
}
SCHEDULES = {
    "corrected": "159c313876eb728da28e8fc9356f062d21d8adb7b8c04b9ec503a8cc3c110d03",
    "flow": "8076cf557c1ebda26a68b0cdfb3e3268c99ba9a879c3f020bbf5c0c921d2d115",
    "transfer": "ae9775d96735d1cc9af7651ce58c97e4139d80605ed8f7408d3f720171526894",
}
PANELS = (*SCHEDULES, *cases.PROTECTED)


def scheduled(panel, archive=None):
    if panel == "corrected" and archive is not None:
        rows = cases.archived(archive)
    elif panel in cases.NEW:
        rows = list(cases.inventory(panel))
        cases.validate(rows)
    elif panel in PANELS:
        rows = list(worker.schedules(panel))
    else:
        raise ValueError(panel)
    if panel in SCHEDULES and worker.bench.digest(rows) != SCHEDULES[panel]:
        raise ValueError(f"Unpinned inputs for {panel}")
    return rows


def fixture(panel):
    return SCHEDULES[panel] if panel in SCHEDULES else worker.FIXTURES[panel]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("arm", choices=ENGINES)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Extracted field-roles-v1 to supply stored utterances")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    seed = os.environ.get("PYTHONHASHSEED")
    if args.archive is not None and args.panel != "corrected":
        parser.error("The archive supplies the corrected panel only")
    if args.panel in cases.PROTECTED and args.arm not in ("voice", "linked"):
        parser.error("Protection compares voice and linked")
    if args.arm == "noun" and args.panel != "flow":
        parser.error("The isolated noun control applies only to the development inventory")
    rows = scheduled(args.panel, args.archive)
    args.rows = args.directory / f"{args.panel}{args.arm}{seed}.json"
    worker.run_worker(args, {ENGINES[args.arm]}, fixture(args.panel), inventory=rows)


if __name__ == "__main__":
    main()
