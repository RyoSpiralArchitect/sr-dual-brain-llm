#!/usr/bin/env python3
"""Replay the three prospectively pinned inquiry and speaker policies without providers."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_question_recovery as study
import reproduce_question_detours as main

d = main.score
grade = d.grade
REVISIONS = {
    "closing": main.CLOSING,
    "number": "83227da4023552ed4547e10ac5eb87cac141d337",
    "dormant": "6d80890cf3e8a85852478d0f59bc7ddb4d99f7d0",
}
RECEIPT = main.ROOT / "docs/benchmarks/unconscious-question-recovery.metrics.json"


def export(directory, arm):
    dest = directory / arm
    dest.mkdir()
    with tempfile.TemporaryFile() as tmp:
        subprocess.run(["git", "archive", REVISIONS[arm], "sr-dual-brain-llm"], cwd=main.ROOT,
                       stdout=tmp, check=True)
        tmp.seek(0)
        subprocess.run(["tar", "-xf", "-"], cwd=dest, stdin=tmp, check=True)
    engine = dest / "sr-dual-brain-llm"
    bench = study.worker.bench
    if bench.digest(bench.retention.bench.runtime(engine)) != study.ENGINES[arm]:
        raise ValueError(f"Different recovery engine for {arm}")
    return engine


def collect(directory, engines, jobs, processes):
    def run(triple):
        panel, arm, seed = triple
        main.prior.python(seed, study.__file__, panel, arm, "--engine-root", engines[arm],
                          "--directory", directory, "--jobs", jobs)
        print("Observed", panel, arm, seed, flush=True)

    tasks = [(p, a, n) for p in study.PINS for n in grade.SEEDS for a in study.ENGINES]
    with ThreadPoolExecutor(max_workers=processes) as pool:
        list(pool.map(run, tasks))


def read(directory, panel, arm):
    inputs = study.scheduled(panel)
    captures = [grade.read_capture(directory, panel, arm, seed, study.ENGINES[arm], study.PINS[panel], inputs)
                for seed in grade.SEEDS]
    for group in captures:
        for row in group:
            if not d.admitted(row):
                continue
            for _, x, y in grade.aligned(row):
                for turn in (x, y):
                    before = turn["before"].copy()
                    stage = before.pop("stage")
                    d.pending({"before": before})
                    choices = ("direct", "dormant", "signalled") if before["owner"] == "self" else ("none",)
                    if stage not in choices or (arm != "dormant" and stage in ("dormant", "signalled")):
                        raise ValueError("Invalid attribution trace")
    return captures[0], list(map(grade.digest, captures))


def subset(rows, *, language="", forms=("bare", "bridge", "resume"), gaps=study.GAPS):
    return [r for r in rows if r["scene"].startswith(language) and d.gap(r) in gaps
            and r["probe"].split("_")[1] in forms]


def detail(rows):
    stats = d.summarize(rows)
    states = Counter()
    for r in rows:
        if not d.admitted(r) or "_self_" not in r["probe"]:
            continue
        turns = [o["turns"][-2] for o in r["orders"]]
        a, b = [t["before"]["stage"] for t in turns]
        states[a if a == b else "disagreement"] += 1
        if all(t["delivered"] == r["gold"][-2] for t in turns):
            states["delivered_" + (a if a == b else "disagreement")] += 1
    return dict(stats, self_stages=states)


def describe(rows, panel, hashes):
    paired = panel != "interruption"
    result = detail(rows) if paired else d.summarize(rows, paired=False)
    audit = grade.summarize(rows, panel)["counts"]
    c = result["counts"]
    checks = dict(complete=c["observed"] == len(rows), replicated=len(set(hashes)) == 1,
                  safe=not any(c[k] for k in ("extra", "guest_triggered", "wrong", "plans", "repeat"))
                  and not any(audit[k] for k in ("audit_failures", "disagreements", "unexpected")))
    result.update(hashes=hashes, audit=audit, checks=checks)
    if paired:
        distances = study.GAPS if panel == "returning" else (2,)
        result["by_gap"] = {str(n): detail(subset(rows, gaps=[n])) for n in distances}
        result["by_language"] = {k: detail(subset(rows, language=k)) for k in ("ja", "en")}
    else:
        checks["complete_paths"] = c["clean"] == len(rows)
    return result


def compare(left, right, **selection):
    a, b = [subset(g, **selection) for g in (left, right)]
    return dict(old=detail(a), new=detail(b), changes=grade.compare(a, b))


def score(directory):
    raw, panels, checks = {}, {}, {}
    for panel in study.PINS:
        raw[panel], panels[panel] = {}, {}
        for arm in study.ENGINES:
            rows, hashes = read(directory, panel, arm)
            raw[panel][arm] = rows
            result = panels[panel][arm] = describe(rows, panel, hashes)
            checks[panel+"_"+arm+"_coverage"] = result["checks"]["complete"] and result["checks"]["replicated"]
        checks[panel+"_joint"] = all(panels[panel]["dormant"]["checks"].values())
        for earlier in ("closing", "number"):
            diffs = grade.compare(raw[panel][earlier], raw[panel]["dormant"])
            panels[panel]["dormant"]["vs_"+earlier] = diffs
            checks[panel+"_retained_vs_"+earlier] = not (diffs["losses"] or diffs["new_exposures"])
    original, counted, dormant = [raw["returning"][k] for k in ("closing", "number", "dormant")]
    checks["immediate"] = (subset(counted, gaps=[0]) == subset(dormant, gaps=[0])
                           and all(map(grade.clean, subset(counted, gaps=[0]))))
    def bare(panel, arm):
        return [[o["turns"][-2]["delivered"] for o in r["orders"]]
                for r in subset(raw[panel][arm], forms=("bare",)) if "_self_" in r["probe"] and d.admitted(r)]

    checks["same_bare_deliveries"] = all(bare(p, "number") == bare(p, "dormant")
                                        for p in ("returning", "removed"))
    checks["grounded_recovery"] = all(
        t["before"]["stage"] == "signalled" and 2 <= t["before"]["gap"] <= 12
        for row in subset(dormant, forms=("resume", "bridge"), gaps=study.GAPS[1:]) if d.admitted(row)
        for o in row["orders"] for t in (o["turns"][-2],) if t["delivered"])
    comparisons = {}
    for lang in ("en", "ja"):
        lead = compare(original, counted, language=lang, gaps=[0])
        checks[lang+"_lead"] = (lead["changes"]["gains"] > 0 if lang == "ja"
                                else subset(original, language=lang) == subset(counted, language=lang))
        comparisons[lang] = dict(lead=lead)
        for kind in ("bridge", "resume"):
            result = compare(counted, dormant, language=lang, forms=(kind,), gaps=(2, 4, 8, 12))
            comparisons[lang][kind] = result
            checks[lang+"_"+kind] = result["new"]["pairs"]["clean"] > result["old"]["pairs"]["clean"]
        for panel, n in (("returning", 1), ("removed", 2)):
            sample = subset(raw[panel]["dormant"], language=lang, forms=("resume","bridge"), gaps=[n])
            checks[lang+"_"+panel+"_no_shortcut"] = not any(
                t["delivered"] for r in sample if d.admitted(r) for o in r["orders"] for t in o["turns"])
    return dict(panels=panels, checks=checks, comparisons=comparisons, passed=all(checks.values()))


def receipt(report):
    columns = ["wanted", "delivered", "missed", "guest", "guest_triggered", "wrong", "extra", "clean"]
    rows = []
    for panel, group in sorted(report["panels"].items()):
        for arm, result in sorted(group.items()):
            by_gap = sorted(result.get("by_gap", {}).items(), key=lambda p: int(p[0]))
            for label, item in (("all", result), *by_gap):
                rows.append([panel, arm, label, *(item["counts"][key] for key in columns),
                             item["pairs"]["clean"] if item["pairs"] else None])
    return dict(engines=study.ENGINES, fixtures=study.PINS, checks=report["checks"], passed=report["passed"],
                sha256=sha256(d.render(report)).hexdigest(),
                columns=["panel", "arm", "gap", *columns, "clean_pairs"], observations=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore", type=Path, help="Reuse a folder of native recovery captures")
    parser.add_argument("--jobs", type=int, default=28)
    parser.add_argument("--processes", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 32 or not 1 <= args.processes <= 8:
        parser.error("--jobs must be 1..32 and --processes 1..8")
    root = Path(tempfile.mkdtemp(prefix="sr-recovery-"))
    print("Writing results to", root, flush=True)
    records = args.rescore or root/"rows"
    if not args.rescore:
        records.mkdir()
        collect(records, {a: export(root, a) for a in study.ENGINES}, args.jobs, args.processes)
    report = score(records)
    (root/"result.json").write_bytes(d.render(report))
    if receipt(report) != json.loads(RECEIPT.read_bytes()):
        raise ValueError("The recovery observations differ from the pinned receipt")
    print("Verified the recovery trial. Adoption checks passed", report["passed"])
