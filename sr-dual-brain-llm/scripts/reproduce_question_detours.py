#!/usr/bin/env python3
"""Replay the bilingual detours with isolated Git exports and no provider calls."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reproduce_dialogue_flow as prior
import score_question_detours as score

study = score.study
ROOT = Path(__file__).resolve().parents[2]
ADJACENT = "375c7a29950438b82c1162aaf08347fb6f8ae2ed"
PENDING = "dc667346559f40c6bf9dd7a6004d5434f7fb7657"
MIXED = "d808235ea407c1da0756265a3c696265e449e645"
CLOSING = "7ef17037ded83de0785ba6a1a15dda818c9ac042"
RECEIPT = ROOT / "docs/benchmarks/unconscious-question-detours.metrics.json"


def export(directory, arm):
    """Only one constant differs between candidates. Always check every runtime file."""
    base = directory / arm
    base.mkdir()
    revision = {score.BASE: ADJACENT, "mixed": MIXED, "closing": CLOSING}.get(arm, PENDING)
    with tempfile.TemporaryFile() as tmp:
        subprocess.run(["git", "archive", revision, "sr-dual-brain-llm"], cwd=ROOT, stdout=tmp, check=True)
        tmp.seek(0)
        subprocess.run(["tar", "-xf", "-"], cwd=base, stdin=tmp, check=True)
    engine = base / "sr-dual-brain-llm"
    horizon = study.CUT_FROM if arm == "cut" else arm
    if horizon in score.LIMITS:
        path = engine / "core/question_ownership.py"
        raw = path.read_bytes()
        line = b"MAX_PAUSE_TURNS = 24\n"
        if raw.count(line) != 1:
            raise ValueError("No unique pause horizon")
        path.write_bytes(raw.replace(line, f"MAX_PAUSE_TURNS = {score.LIMITS[horizon]}\n".encode()))
    if arm == "cut":
        path = engine / "core/intent_echo.py"
        source = path.read_bytes()
        target = b"next_question=previous.paused()"
        if source.count(target) != 1:
            raise ValueError("The social pause branch is no longer unique")
        path.write_bytes(source.replace(target, b"next_question=None"))
    observed = study.worker.bench.retention.bench.runtime(engine)
    if study.worker.bench.digest(observed) != study.ENGINES[arm]:
        raise ValueError(f"Unpinned runtime for {arm}")
    return engine


def tasks(phase, selected=None):
    if phase == "development":
        panels = ((panel, (score.BASE, *score.LIMITS)) for panel in score.cases.FIT)
    elif phase == "fresh":
        panels = ((panel, (score.BASE, selected)) for panel in score.cases.TEST)
    elif phase == "control":
        panels = [("distance", ("cut",))]
    elif phase == "history":
        panels = ((panel, (selected,)) for panel in study.REFERENCE)
    elif phase == "smalltalk":
        panels = ((panel, (selected, "mixed")) for panel in score.cases.EXTRA)
    elif phase == "repair":
        panels = [(panel, ("closing",)) for panel in (*score.cases.EXTRA, *score.cases.FOLLOW_UP)]
        panels.append(("further", ("mixed",)))
    elif phase in ("stability", "confirmation"):
        revision = "mixed" if phase == "stability" else "closing"
        panels = ((panel, (revision,)) for panel in (*score.cases.TEST, *score.cases.FIT, *study.REFERENCE))
    else:
        raise ValueError(phase)
    return [(panel, arm, seed) for panel, arms in panels for seed in score.grade.SEEDS for arm in arms]


def collect(rows, engines, jobs, processes, work):
    def run(item):
        panel, arm, seed = item
        prior.python(seed, study.__file__, panel, arm, "--engine-root", engines[arm], "--directory", rows,
                     "--jobs", jobs)
        print("Observed", panel, arm, seed, flush=True)

    with ThreadPoolExecutor(max_workers=processes) as pool:
        list(pool.map(run, work))


def receipt(reports):
    output = dict(engines=study.ENGINES, fixtures=study.cases.PINS, reports={},
                  selection=reports["development"]["selection"])
    for name, result in reports.items():
        output["reports"][name] = dict(passed=result["passed"], sha256=sha256(score.render(result)).hexdigest())
    if "fresh" in reports:
        columns = ["assigned", "clean", "wanted", "delivered", "missed", "wrong", "guest",
                   "guest_triggered", "extra", "owner_at_return", "expired", "source_weak", "source_absent"]
        output["columns"] = ["panel", "arm", "gap", *columns, "clean_pairs"]
        output["observations"] = []
        panels = {k: v.copy() for k, v in reports["fresh"]["panels"].items()}
        if "control" in reports:
            panels["distance"]["cut"] = reports["control"]["control"]
        if "smalltalk" in reports:
            panels.update((k, v.copy()) for k, v in reports["smalltalk"]["panels"].items())
        if "repair" in reports:
            for name, group in reports["repair"]["panels"].items():
                panels.setdefault(name, {}).update(group)
            panels["reminder"] = {"closing": reports["repair"]["reminder"]}
        for panel, group in sorted(panels.items()):
            for arm, result in sorted(group.items()):
                steps = sorted(result.get("by_gap", {}).items(), key=lambda pair: int(pair[0]))
                for label, item in (("all", result), *steps):
                    pairs = item["pairs"]
                    output["observations"].append([panel, arm, label, *(item["counts"][k] for k in columns),
                                                   pairs["clean"] if pairs else None])
    return output


def verify(reports):
    recorded = json.loads(RECEIPT.read_bytes())
    actual = receipt(reports)
    if "fresh" not in reports:
        for key in ("columns", "observations"):
            recorded.pop(key, None)
        recorded["reports"] = {"development": recorded["reports"]["development"]}
    if actual != recorded:
        raise ValueError("Detour measurements differ from the pinned receipt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Also run the fresh and historical checks")
    parser.add_argument("--rescore", type=Path, help="Read archived worker files from a rows directory")
    parser.add_argument("--jobs", type=int, default=28, help="Concurrent independent sessions per process")
    parser.add_argument("--processes", type=int, default=4, help="Simultaneous worker processes")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 32 or not 1 <= args.processes <= 8:
        parser.error("--jobs must be 1..32 and --processes 1..8")
    root = Path(tempfile.mkdtemp(prefix="sr-detours-"))
    print("Writing results to", root, flush=True)
    rows = args.rescore or root / "rows"
    engines = {}
    if not args.rescore:
        rows.mkdir()
        engines = {arm: export(root, arm) for arm in study.ENGINES}
    reports = {}
    choice = None
    phases = ("development", "fresh", "control", "history", "smalltalk", "stability", "repair", "confirmation")
    for phase in (phases if args.all else phases[:1]):
        if not args.rescore:
            collect(rows, engines, args.jobs, args.processes, tasks(phase, choice))
        if phase == "development":
            result = score.development(rows)
            choice = result["selection"]
        else:
            result = getattr(score, phase)(rows, choice)
        reports[phase] = result
        (root / f"{phase}.json").write_bytes(score.render(result))
        print(phase, "passed", result["passed"], "selected", choice, flush=True)
        if choice != study.CUT_FROM:
            raise ValueError("Development did not recover the selected horizon. Fresh evaluation withheld.")
    verify(reports)
    print("Verified complete scores against the receipt.")


if __name__ == "__main__":
    main()
