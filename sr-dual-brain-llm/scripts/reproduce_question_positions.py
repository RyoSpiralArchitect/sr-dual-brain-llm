"""Reproduce the supplemental length, word-order and final-reader comparisons locally."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_question_positions as study
import reproduce_question_recovery as trial

d, grade = trial.d, trial.grade
RECEIPT = trial.RECEIPT.with_name("unconscious-question-positions.metrics.json")


def work(full):
    for panel in (*study.ORIGINAL, *(study.HISTORY if full else ())):
        for arm in (study.ORIGINAL.get(panel, "closing"), "dormant"):
            for seed in grade.SEEDS:
                yield panel, arm, seed


def collect(root, jobs, processes, full):
    tasks = list(work(full))
    engines = {}
    for panel, arm, _ in tasks:
        if arm not in engines:
            export = trial.main.export if arm == "adjacent" else trial.export
            engines[arm] = export(root, arm)
        (root / study.location(panel, arm) / "rows").mkdir(parents=True, exist_ok=True)

    def run(task):
        panel, arm, seed = task
        trial.main.prior.python(
            seed,
            study.__file__,
            panel,
            arm,
            "--engine-root",
            engines[arm],
            "--directory",
            root,
            "--jobs",
            jobs,
        )
        print("Observed", panel, arm, seed, flush=True)

    with ThreadPoolExecutor(max_workers=processes) as pool:
        list(pool.map(run, tasks))


def read(folder, panel, arm, inputs, pin):
    rows = folder / study.location(panel, arm) / "rows"
    if panel == "returning":
        return trial.read(rows, panel, arm)
    captures = [
        grade.read_capture(rows, panel, arm, seed, study.ENGINES[arm], pin, inputs) for seed in grade.SEEDS
    ]
    return captures[0], list(map(grade.digest, captures))


def counts(rows):
    x = d.summarize(rows)
    return dict(
        pairs=x["pairs"]["clean"],
        **{
            k: x["counts"][k]
            for k in (
                "wanted",
                "delivered",
                "missed",
                "guest",
                "guest_triggered",
                "wrong",
                "extra",
                "expired",
            )
        },
    )


def compare(folder, panel):
    inputs, pin = study.inventory(panel)
    arm = study.ORIGINAL.get(panel, "closing")
    left, before = read(folder, panel, arm, inputs, pin)
    right, after = read(folder, panel, "dormant", inputs, pin)
    old, new = [grade.summarize(rows, panel)["counts"] for rows in (left, right)]
    delta = grade.compare(left, right)
    checks = dict(
        observed=all(map(d.admitted, left + right)),
        replicated=len(set(before)) == len(set(after)) == 1,
        protected=not (delta["new_exposures"] or new["audit_failures"] or new["repeat"])
        and new["disagreements"] <= old["disagreements"],
    )
    result = dict(
        reader=arm,
        fixture=pin,
        before=before,
        after=after,
        assigned=len(right),
        old=old["clean"],
        new=new["clean"],
        gains=delta["gains"],
        losses=delta["losses"],
        disagreements=new["disagreements"],
        checks=checks,
    )
    if panel in (*study.cases.FIT, *study.cases.TEST, *study.first.REFERENCE):
        checks["identical"] = left == right
        if panel in study.first.REFERENCE:
            checks["original"] = after[0] == study.first.REFERENCE[panel]
    if panel in (*study.ORIGINAL, *study.cases.PAIRED):
        filtered = [[r for r in group if d.gap(r) <= 12] for group in (left, right)]
        checks["retained"] = not grade.compare(*filtered)["losses"]
        c = d.summarize(right)["counts"]
        checks["precise"] = not any(c[k] for k in ("extra", "wrong", "guest_triggered", "plans"))
        result["final"] = counts(right)
    elif panel not in study.first.REFERENCE:
        checks["retained"] = not delta["losses"]
    if panel in study.EXTRA:
        result["gaps"] = {
            str(n): [counts([r for r in group if d.gap(r) == n]) for group in (left, right)]
            for n in sorted(set(map(d.gap, right)))
        }
    if panel == "interval":
        for lang in ("en", "ja"):
            checks[lang] = counts([r for r in filtered[1] if r["scene"].startswith(lang)])["pairs"] == 336
        expired = result["gaps"]["13"][1]
        checks["expiry"] = expired["expired"] == 192 and expired["missed"] == 96
    return result, (left, right)


def chronology(early, late):
    result = {}
    for arm, original, changed in zip(("number", "dormant"), early, late, strict=True):
        pair = [trial.subset(group, gaps=study.ORDER) for group in (original, changed)]
        for a, b in zip(*pair, strict=True):
            if any(a[k] != b[k] for k in ("scene", "probe", "gold")):
                raise ValueError("Unmatched order controls")
        links = {}
        for lang in ("en", "ja"):
            links[lang] = [
                counts(trial.subset(rows, language=lang, forms=("resume", "bridge"))) for rows in pair
            ]
        result[arm] = dict(early=counts(pair[0]), late=counts(pair[1]), references=links)
    return result


def score(folder, full):
    report = {}
    matched = {}
    for panel in (*study.ORIGINAL, *(study.HISTORY if full else ())):
        measured, groups = compare(folder, panel)
        if panel in ("permuted", "returning"):
            matched[panel] = groups
        report[panel] = measured
        del groups
    order = chronology(matched["returning"], matched["permuted"])
    check = report["permuted"]["checks"]
    for lang, (early, late) in order["dormant"]["references"].items():
        check[lang + "_sequence"] = early["pairs"] > late["pairs"] and not late["delivered"]
    return dict(panels=report, chronology=order)


def verify(result, full):
    reference = json.loads(RECEIPT.read_bytes())
    if not full:
        reference["panels"] = {p: reference["panels"][p] for p in study.ORIGINAL}
    if reference != result:
        raise ValueError("Supplementary measurements differ from the pinned receipt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Repeat the 14 prior panels under both readers")
    parser.add_argument("--rescore", type=Path, help="Reuse a capture root containing the study directories")
    parser.add_argument("--jobs", type=int, default=28)
    parser.add_argument("--processes", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 32 or not 1 <= args.processes <= 8:
        parser.error("--jobs must be 1..32 and --processes 1..8")
    root = Path(tempfile.mkdtemp(prefix="sr-positions-"))
    print("Writing results to", root, flush=True)
    if not args.rescore:
        collect(root, args.jobs, args.processes, args.all)
    result = score(args.rescore or root, args.all)
    (root / "result.json").write_bytes(d.render(result))
    verify(result, args.all)
    print(
        "Verified supplementary scores. All checks passed",
        all(all(v["checks"].values()) for v in result["panels"].values()),
    )
