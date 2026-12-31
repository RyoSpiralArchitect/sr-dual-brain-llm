#!/usr/bin/env python3
"""Grade native consultation separately from planning and activation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_role_workers as study
from benchmark_unconscious_cue_dynamics import digest

SEEDS = ("0", "818")
LAYERS = ("planned", "emerged", "delivered")


def read(directory, panel, arm, seed, *, first_captures=None):
    return read_capture(directory, panel, arm, seed, study.ENGINES[arm], study.FIXTURES[panel],
                        study.schedules(panel), first_captures=first_captures)


def read_capture(directory, panel, arm, seed, runtime, fixture, inventory, *, first_captures=None):
    """Validate labels, transport and turns against an independently pinned inventory."""
    name = f"{panel}{arm}{seed}.json"
    data = json.loads((directory / name).read_bytes())
    run = data.pop("run")
    if (run["panel"] != panel or run["hash_seed"] != seed or type(run["parallel_paths"]) is not int
            or not 1 <= run["parallel_paths"] <= 32):
        raise ValueError("Worker run does not match its label")
    if first_captures is not None:
        # A few later serial processes already recorded the run envelope.
        # Never backfill it in the first captures. Match the rest byte for byte.
        original = (first_captures / name).read_bytes()
        expected = data
        if "run" in json.loads(original):
            expected = dict(data, run=dict(run, parallel_paths=1))
        if (study.bench.compact(expected) + "\n").encode() != original:
            raise ValueError(f"Different serial capture for {name}")
    if (data["complete"] is not True or type(data["blocked"]) is not int or data["blocked"] != 0
            or data["fixture"] != fixture or data["runtime"] != runtime):
        raise ValueError("Invalid worker capture")
    for row, (s, name, _, _, _, questions, gold) in zip(data["rows"], inventory, strict=True):
        if (row["scene"], row["probe"], row["gold"]) != (s, name, study.gold_steps(questions, gold)):
            raise ValueError("Mismatched worker schedule")
        a, b = row["orders"]
        if type(a["refused"]) is not bool or a["refused"] is not b["refused"]:
            raise ValueError("Unpaired source coverage")
        if a["refused"]:
            if any(set(order) != {"refused"} for order in (a, b)):
                raise ValueError("A refused deposit cannot include observations")
            continue
        for obs in (a, b):
            if len(obs["turns"]) != len(row["gold"]):
                raise ValueError("Truncated worker return")
            if panel == "worker":
                flags = obs["sixth"]
                if (set(flags) != {"distinct", "fresh", "isolated", "pending"} or
                        not all(type(v) is bool for v in flags.values())):
                    raise ValueError("Incomplete competition flags")
            elif obs["sixth"] is not None:
                raise ValueError("Unexpected turn-six observation")
            for t in obs["turns"]:
                if (type(t["consults"]) is not int or t["consults"] < 0
                        or any(type(t[k]) is not bool for k in ("draft", "leaked"))
                        or any(type(t[k]) is not list for k in (*LAYERS, "markers", "reasons"))
                        or (t["delivered"] and not t["consults"])):
                    raise ValueError("Invalid worker observation")
    return data["rows"]


def aligned(row):
    a, b = row["orders"]
    return zip(row["gold"], a["turns"], b["turns"], strict=True)


def clean(row, layer="delivered"):
    return all(x[layer] == y[layer] == g for g, x, y in aligned(row))


def exposures(row):
    return {(i, j, key, v) for i, (g, x, y) in enumerate(aligned(row)) for j, t in enumerate((x, y))
            for key in ("delivered", "emerged", "markers") for v in set(t[key]) - set(g)}


def compare(left, right):
    delta = Counter(gains=0, losses=0, new_exposures=0, changed_plans=0, after_divergence=0, dropped=0)
    for old, new in zip(left, right, strict=True):
        if old["orders"][0]["refused"] or new["orders"][0]["refused"]:
            delta["dropped"] += 1
            continue
        delta["gains"] += clean(new) and not clean(old)
        delta["losses"] += clean(old) and not clean(new)
        delta["new_exposures"] += len(exposures(new) - exposures(old))
        for a, b in zip(old["orders"], new["orders"], strict=True):
            diverged = False
            for x, y in zip(a["turns"], b["turns"], strict=True):
                if x["planned"] != y["planned"]:
                    delta["after_divergence" if diverged else "changed_plans"] += 1
                diverged |= x["delivered"] != y["delivered"]
    return dict(delta)


def summarize(rows, panel):
    covered = [r for r in rows if not r["orders"][0]["refused"]]
    total = Counter(clean=0, unexpected=0, disagreements=0, audit_failures=0, repeat=0)
    tasks, failures, hits = Counter(), Counter(), Counter()
    for r in covered:
        hits[r["probe"]] += clean(r)
        total["negative"] += not any(r["gold"])
        total["unexpected"] += bool(exposures(r))
        total["repeat"] += any(o["turns"][-1]["delivered"] for o in r["orders"])
        for layer in LAYERS:
            total["clean" if layer == "delivered" else layer + "_clean"] += clean(r, layer)
        for g, a, b in aligned(r):
            total["disagreements"] += a["delivered"] != b["delivered"]
            for t in (a, b):
                total["turns"] += 1
                total["consults"] += t["consults"]
                total["audit_failures"] += bool(
                    t["draft"] or t["leaked"] or set(t["markers"]) != set(t["delivered"]) & {"target", "foil"}
                    or t["emerged"] != t["delivered"]
                    or (t["delivered"] and t["delivered"] != t["planned"]))
            if not g:
                continue
            tasks["wanted"] += 1
            for key in LAYERS:
                tasks[key] += a[key] == b[key] == g
            if a["delivered"] != g or b["delivered"] != g:
                why = ("not_selected" if a["planned"] != g or b["planned"] != g else
                       "/".join(sorted(set(a["reasons"] + b["reasons"]))) or "not_delivered")
                failures[g[0] + "_" + why] += 1
    summary = dict(assigned=len(rows), observed=len(covered), counts=total, scheduled=tasks,
                   failures=failures, clean_by_probe=hits, languages={})
    for lang in ("en", "ja"):
        group = [r for r in covered if r["scene"].startswith(lang)]
        summary["languages"][lang] = dict(observed=len(group), clean=sum(map(clean, group)),
            scheduled=sum(bool(g) for r in group for g in r["gold"]),
            delivered=sum(a["delivered"] == b["delivered"] == g for r in group for g, a, b in aligned(r) if g))
    if panel == "worker":
        pairs = []
        for scene in sorted({r["scene"] for r in covered}):
            index = {r["probe"]: r for r in covered if r["scene"] == scene}
            for keys in (("category", "reversed"), ("referent", "reversed_referent")):
                pairs.append([index[k] for k in keys])
        live = [p for p in pairs if all(all(o["sixth"].values()) for r in p for o in r["orders"])]
        summary["reversals"] = dict(available=len(pairs), live=len(live), **{
            k: sum(all(clean(r, k) for r in p) for p in live) for k in LAYERS})
    return summary


def protected(arm, revision):
    return (not any(arm["counts"][k] for k in ("audit_failures", "disagreements", "repeat"))
            and not any(revision[k] for k in ("losses", "dropped", "new_exposures")))


def score(directory, *, first_captures=None):
    panels = {}
    checks = {}
    for panel, engines in study.PANELS.items():
        obs, summary = {}, {}
        for arm in engines:
            a, b = [read(directory, panel, arm, seed, first_captures=first_captures) for seed in SEEDS]
            summary[arm] = dict(summarize(a, panel), repeatable=a == b, digests=[digest(a), digest(b)])
            obs[arm] = a
        revision = compare(obs["speech"], obs["boundaries"])
        forms = compare(obs["boundaries"], obs["forms"])
        repeat = compare(obs["forms"], obs["repeat"])
        panels[panel] = dict(summary=summary, speech_to_boundaries=revision, boundaries_to_forms=forms,
                             forms_to_repeat=repeat)
        checks[panel + "_repeat"] = protected(summary["repeat"], repeat)
        checks[panel + "_forms"] = protected(summary["forms"], forms)
        checks[panel + "_seeds"] = all(v["repeatable"] for v in summary.values())
        if "direction" in obs:
            delta = compare(obs["direction"], obs["compact"])
            panels[panel]["direction_to_compact"] = delta
            totals = summary["compact"]["counts"]
            checks[panel + "_length"] = (
                not any(totals[k] for k in ("audit_failures", "disagreements", "repeat"))
                and (delta["gains"] > 0 or panel == "extra")
                and not any(delta[k] for k in ("losses", "dropped", "new_exposures", "changed_plans")))
        if "compact" in obs:
            change = compare(obs["compact"], obs["speech"])
            panels[panel]["compact_to_speech"] = change
            checks[panel + "_speaker"] = protected(summary["speech"], change)
        checks[panel + "_boundaries"] = protected(summary["boundaries"], revision)
    return dict(panels=panels, checks=checks, workers_pass=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--first-captures", type=Path, help="Also verify the original serial files byte for byte")
    args = parser.parse_args()
    result = score(args.directory, first_captures=args.first_captures)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["workers_pass"] else 1)
