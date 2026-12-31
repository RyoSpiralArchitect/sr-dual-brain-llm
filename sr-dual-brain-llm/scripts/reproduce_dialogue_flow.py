#!/usr/bin/env python3
"""Replay the 128 saved paths, or repeat all three frozen offline studies."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dialogue_reset as reset
import benchmark_quoted_owner as quoted
import score_question_boundary as final

SCRIPTS = Path(__file__).resolve().parent
study, prior, flow = final.study, final.prior, final.flow
REVISIONS = {
    "voice": "d8495d7e0e8fbc2203547816157a6535c7305692",
    "clause": "1cb1226270f96c041fa3a0c9d937021fc7f660f9",
    "linked": "306e60a633eb913f45f12d303d5092b6e9a5ab74",
    "owner": "b24838a1c67dfbd5720c53f117cb2fb06626b5e7",
    "noun": "fb5b32d30c76c943f350f1fc5b31e3e262c069a5",
    "local": "64c6235f3f9da58c123fd8cfd88c71530085e210",
    "original": "83388af93aa8f53add5251675e32389185053584",
}
GUARDED = ("linked", "owner", "clause")
SEEDS = final.grade.SEEDS
RECEIPT = SCRIPTS.parents[1] / "docs/benchmarks/unconscious-dialogue-flow.metrics.json"


def extract(folder, arm):
    """Export a pinned tree, never changing a checkout."""
    root = folder / arm
    root.mkdir()
    with tempfile.TemporaryFile() as out:
        subprocess.run(["git", "archive", REVISIONS[arm], SCRIPTS.parent.name],
                       cwd=SCRIPTS.parents[1], stdout=out, check=True)
        out.seek(0)
        subprocess.run(["tar", "-xf", "-"], cwd=root, stdin=out, check=True)
    return root / SCRIPTS.parent.name


def python(seed, script, *args, output=None, expected=0):
    options = ["-B", "-S"] if sys.flags.no_site else ["-B"]
    command = [sys.executable, *options, script, *map(str, args)]
    env = dict(os.environ, PYTHONHASHSEED=seed)
    result = subprocess.run(command, env=env, stdout=subprocess.PIPE)
    if output:
        output.write_bytes(result.stdout)
    if result.returncode != expected:
        raise subprocess.CalledProcessError(result.returncode, command, result.stdout)


def plans(full):
    if not full:
        return [("corrected", arm) for arm in ("voice", "clause")]
    tasks = [(p, a) for p in (*prior.PANELS, *study.EXTRA) for a in final.arms(p)]
    tasks.extend((p, a) for p in flow.study.SCHEDULES for a in ("local", "reset"))
    tasks.append(("flow", "noun"))
    tasks.extend((p, a) for p in study.cases.PROTECTED for a in GUARDED)
    return tasks


def replay(archive, rows):
    old, new = {}, {}
    for arm, collection in (("voice", old), ("clause", new)):
        group, digests = flow.captures(rows, "corrected", arm, experiment=study)
        if len(set(digests)) != 1:
            raise ValueError(f"Different seeds for {arm}")
        collection.update({(x["scene"], x["probe"]): x for x in group})
    if archive:
        for seed in SEEDS:
            original = study.cases.read_pinned(archive / "study/dialogues" / f"correctedvoice{seed}.json",
                                               study.cases.PRIOR[seed])
            if original["rows"] != list(old.values()):
                raise ValueError("Archived and observed rows differ")
    changes = final.grade.compare(list(old.values()), list(new.values()))
    before, after = (final.grade.summarize(list(x.values()), "corrected") for x in (old, new))
    if (final.grade.digest(list(old.values())) != flow.ARCHIVED_ROWS["corrected"]
            or before["counts"]["clean"] != 116 or after["counts"]["clean"] != 128
            or changes["gains"] != 12 or not final.grade.protected(after, changes)
            or flow.tally(list(new.values()))["unwanted_plans"]):
        raise ValueError("Archived recovery failed")
    return dict(changes=changes, before=before, after=after,
                recovered=[list(key) for key in old if not final.grade.clean(old[key])])


def history(folder, archive, engines, arm):
    """Run all earlier scripted controls with the same collectors."""
    root = folder / ("history-" + arm)
    root.mkdir()
    saved = root / "saved"
    saved.mkdir()
    if archive:
        # Copy only the three named, checksum-verified prior files.
        source = archive / "study/saved/archived"
        (saved / "archived").mkdir()
        for name, digest in prior.saved.replay.FROZEN.items():
            study.cases.read_pinned(source / name, digest)
            shutil.copyfile(source / name, saved / "archived" / name)
    for seed in SEEDS:
        for panel in (*prior.scripted.PANELS, "speech", "boundaries"):
            (root / panel).mkdir(exist_ok=True)
            python(seed, study.__file__, "--historical-panel", panel, arm,
                   "--engine-root", engines[arm], "--rows", root / panel / f"{arm}.{seed}.json")
        restore = () if archive or seed != "0" else ("--restore-from-rows", folder / "old.rows.json")
        python(seed, SCRIPTS / "replay_unconscious_quoted.py", saved / "archived", *restore,
               "--engine-root", engines[arm], "--rows", saved / f"{arm}.{seed}.rows.json",
               output=saved / f"{arm}.{seed}.json")
    return root


def report(folder, name, data):
    raw = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    (folder / (name + ".json")).write_bytes(raw)
    print(name, sha256(raw).hexdigest(), "passed", data.get("passed", True), flush=True)


def receipt(folder):
    """Pin the complete score files and keep a small, readable comparison in Git."""
    reports, data = {}, {}
    for name in ("first", "second", "third"):
        raw = (folder / (name + ".json")).read_bytes()
        data[name] = json.loads(raw)
        reports[name] = dict(passed=data[name]["passed"], sha256=sha256(raw).hexdigest())
    end = data["third"]
    observations = []
    for panel in end["panels"]:
        for arm, totals in end["panels"][panel]["summary"].items():
            counts, turns, roles = totals["counts"], totals["scheduled"], totals["attribution"]
            observations.append([panel, arm, totals["assigned"], totals["observed"], counts["clean"],
                                 turns["wanted"], turns["delivered"], roles["missing_deliveries"],
                                 roles["other_questions"], roles["other_questions_triggered"],
                                 counts["unexpected"], counts["consults"]])
    return dict(reports=reports, runtimes=end["runtimes"], schedules=end["fixtures"],
                failed_checks={k: {p: [i for i, ok in v["checks"].items() if not ok]
                                   for p, v in report["panels"].items() if not v["passed"]}
                               for k, report in data.items()},
                punctuation=end["punctuation"], identical_last={
                    k: v["identical_last"] for k, v in end["panels"]["courtesy"]["summary"].items()},
                columns=["panel", "arm", "assigned", "observed", "clean", "wanted", "delivered",
                         "missed", "guest", "guest_triggered", "unexpected_paths", "consults"],
                observations=observations)


def verify(folder):
    """A first-run failure must recur for the same reasons, never via an exception."""
    main = json.loads(RECEIPT.read_bytes())
    del main["quote"]
    if receipt(folder) != main:
        raise ValueError("Different report or observations")
    print("All frozen scores reproduced, including both failed gates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Extracted field-roles-v1 or the matching source subset")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Include the three predeclared studies and their controls")
    mode.add_argument("--quote-swap", action="store_true", help="Separate diagnostic with matched vocabulary")
    parser.add_argument("--jobs", type=int, default=1, help="Independent sessions per worker, 1..32")
    parser.add_argument("--processes", type=int, default=1, help="Independent worker processes, 1..8")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 32 or not 1 <= args.processes <= 8:
        parser.error("--jobs must be 1..32, --processes 1..8")
    if args.archive and args.quote_swap:
        parser.error("--archive only supplies earlier replays")
    if args.archive:
        study.cases.archived(args.archive)
    folder = Path(tempfile.mkdtemp(prefix="sr-dialogue-"))
    print(f"Writing observations to {folder}", flush=True)
    rows = folder / "rows"
    rows.mkdir()
    tasks = [("quote", a) for a in quoted.ARMS] if args.quote_swap else plans(args.all)
    engines = {a: extract(folder, a) for a in sorted({a for _, a in tasks}) if a in REVISIONS}
    for original, arm in (("linked", "reset"), ("clause", "isolated")):
        if any(a == arm for _, a in tasks):
            engines[arm] = folder / arm / SCRIPTS.parent.name
            reset.build(engines[original], engines[arm], clause=original == "clause")
    if args.all and not args.archive:
        source = extract(folder, "original")
        python("0", source / "scripts/benchmark_unconscious_intent_echo.py", "--native", "--transfer",
               "--rows", folder / "old.rows.json", output=folder / "old.json", expected=1)
        if json.loads((folder / "old.json").read_bytes())["passed"] is not False:
            raise ValueError("Unexpected original result")

    def worker(item):
        panel, arm = item
        script = study if arm in study.ENGINES else flow.study
        if panel == "quote":
            script = quoted
        extra = ["--archive", args.archive] if args.archive and panel == "corrected" else []
        for seed in SEEDS:
            python(seed, script.__file__, panel, arm, "--engine-root", engines[arm], "--directory", rows,
                   "--jobs", args.jobs, *extra)
        print("Observed", panel, arm, flush=True)

    with ThreadPoolExecutor(max_workers=args.processes) as pool:
        controls = {a: pool.submit(history, folder, args.archive, engines, a) for a in GUARDED if args.all}
        pending = [*controls.values(), *(pool.submit(worker, item) for item in tasks)]
        try:
            for task in as_completed(pending):
                task.result()
        finally:
            for task in pending:
                task.cancel()
        if args.quote_swap:
            report(folder, "quote", quoted.score(rows))
            if sha256((folder / "quote.json").read_bytes()).hexdigest() != json.loads(RECEIPT.read_bytes())["quote"]:
                raise ValueError("Different quote swap observations")
            return
        report(folder, "replay", replay(args.archive, rows))
        if not args.all:
            return
        roots = {arm: task.result() for arm, task in controls.items()}
    old = prior.historical(roots["linked"], "linked")
    if {p for p, values in old.items() if not values["match"]} != {"roles", "transfer"}:
        raise ValueError("The original historical failures changed")
    report(folder, "first", flow.score(rows))
    report(folder, "second", prior.score(rows, roots["owner"]))
    report(folder, "third", final.score(rows, rows, roots["clause"]))
    verify(folder)


if __name__ == "__main__":
    main()
