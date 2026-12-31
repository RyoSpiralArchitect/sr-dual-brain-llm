#!/usr/bin/env python3
"""Grade both deposit orders jointly and preserve missing scenes, mistakes and repeat failures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_cue_dynamics as prior
from benchmark_unconscious_cue_dynamics import digest, label
from benchmark_unconscious_cue_order import CONTEXT_ARMS, FINGERPRINTS
from cue_order_cases import CONTEXT_SHA, ORDERS, PAIRS, SHA256, cases, load

CONTROLS = ("adjacent", "reported", "reinforced", "reverse", "revive", "rival", "cancelled",
            "too_far", "omit_first", "omit_second", "interrupt", "duplicate")
ASSOCIATIONS = ("adjacent", "reported", "reinforced", "reverse", "rival")


def verify(record, arm, seed, data, *, common_deposits=False, context=False):
    if record.get("deposits", "native") != ("common" if common_deposits else "native"):
        raise ValueError("Mixed native and common deposit records")
    pins = CONTEXT_ARMS if context else FINGERPRINTS
    if (digest(record["runtime"]) != pins[arm] or record["fixture"] != (CONTEXT_SHA if context else SHA256)
            or record["hash_seed"] != seed or record["blocked_requests"] != 0
            or set(record["orders"]) != set(ORDERS)):
        raise ValueError(f"Unpaired controller record for {arm} seed {seed}")
    complete = True
    for block in record["orders"].values():
        failed = {s for s, phase, _ in block["failures"] if phase == "deposit"}
        complete &= not failed
        kept = set(block["warmup"])
        if (len(failed) != len(block["failures"]) or kept & failed
                or kept | failed != {s["id"] for s in data["scenes"]}
                or any(type(v) is not int or v not in (0, 1) for v in block["warmup"].values())):
            raise ValueError("Invalid observed deposit coverage")
        plan = ((label(s, p), len(p.history)) for s in data["scenes"] if s["id"] in kept for p in cases(s, data))
        for (fields, count), row in zip(plan, block["rows"], strict=True):
            if any(row[k] != v for k, v in fields.items()) or len(row["history"]) != count:
                raise ValueError("Mismatched case or prefix")
            for t in [*row["history"], row["first"], row["repeat"]]:
                prior.check_turn(t, arm != "baseline")
    if record["complete"] is not complete:
        raise ValueError("False completion flag")


def trace(index):
    if index["reinforced"]["first"]["cue"] is None:
        return None

    def sequence(k):
        row = index[k]
        return [t["cue"] for t in [*row["history"], row["first"]]]

    def measured(k, levels, peak):
        steps = sequence(k)
        return ([x["level"] for x in steps] == levels and steps[-1]["event"] == "released"
                and steps[-1]["peak"] == peak)

    def removed(k, i):
        steps = sequence(k)
        return steps[i-1]["level"] > 0 and steps[i]["level"] == 0 and steps[i]["event"] == "withdrawn"

    return dict(reinforced=measured("reinforced", [4, 3, 2, 6, 5, 4, 0], 8),
                boundary=measured("reverse", [4, 3, 2, 6, 5, 4, 3, 0], 7),
                after_report=measured("reported", [4, 3, 0], 7),
                after_withdrawal=removed("cancelled", 1), after_two=removed("interrupt", 4))


def paired(left, right):
    prior.study.matched(left, right)
    return list(zip(left, right, strict=True))


def exact(pair):
    return all(map(prior.study.correct, pair))


def robust(rows):
    wanted = [(a, b) for a, b in rows if a["expected"]]
    return dict(decisions=len(rows), wanted=len(wanted), unwanted=len(rows) - len(wanted),
                exact=sum(map(exact, rows)), hits=sum(map(exact, wanted)),
                omitted=sum(any(not t["first"]["delivered"] for t in pair) for pair in wanted),
                wrong_source=sum(any(t["first"]["delivered"] and not prior.study.correct(t)
                                     for t in pair) for pair in wanted),
                false_activation=sum(not exact(pair) for pair in rows if not pair[0]["expected"]),
                order_disagreement=sum(a["first"]["delivered"] != b["first"]["delivered"] for a, b in rows),
                clean=sum(all(map(prior.clean, pair)) for pair in rows))


def grade(rows):
    def group(k):
        return {name: robust([pair for pair in rows if pair[0][k] == name])
                for name in sorted({a[k] for a, b in rows})}

    scenes = {a["scene"]: {} for a, b in rows}
    for a, b in rows:
        scenes[a["scene"]][a["probe"]] = (a, b)
    indices = list(scenes.values())
    opposite = {k: sum(exact(i[k]) and exact(i[v]) for i in indices) for k, v in PAIRS}
    controls = sum(all(prior.clean(r) for k in CONTROLS for r in i[k]) for i in indices)
    return dict(robust=robust(rows), by_family=group("family"), by_language=group("language"),
                by_probe=group("probe"), by_scene={k: v["exact"] for k, v in group("scene").items()},
                paired_speech=dict(total=len(scenes) * len(PAIRS), both_correct=sum(opposite.values()),
                                   by_pair=opposite),
                all_timing=controls, perfect_scenes=sum(all(prior.clean(r) for pair in i.values() for r in pair)
                                                       for i in indices))


def compare(before, after):
    changes = {a["scene"]: 0 for a, _ in before}
    improved = lost = 0
    for old, new in zip(before, after, strict=True):
        prior.study.matched(old, new)
        gain = int(exact(new)) - int(exact(old))
        changes[old[0]["scene"]] += gain
        improved += gain > 0
        lost += gain < 0
    return dict(improved=improved, lost=lost, scenes_improved=sum(v > 0 for v in changes.values()),
                scenes_worse=sum(v < 0 for v in changes.values()), scenes_tied=sum(v == 0 for v in changes.values()))


def gates(arms, comparisons, *, candidate):
    new = arms[candidate]
    checks = {}
    for ref, change in comparisons.items():
        checks[ref + "_no_loss"] = change["lost"] == 0
        for lang in ("en", "ja"):
            previous, now = [r["by_language"][lang] for r in (arms[ref], new)]
            key = f"{ref}_{lang}"
            checks[key + "_fewer_omissions"] = now["omitted"] < previous["omitted"]
            checks[key + "_no_more_false"] = now["false_activation"] <= previous["false_activation"]
    for k in ("false_activation", "wrong_source", "order_disagreement"):
        checks["zero_" + k] = new["robust"][k] == 0
    checks["speech"] = new["paired_speech"]["both_correct"] == 32 * len(PAIRS)
    checks["timing"] = new["all_timing"] == 32
    for order, summary in new["orders"].items():
        audit = summary["audit"]
        checks[order + "_quiet"] = not (summary["warmup"]["activated"] or summary["history"]["delivered"]
                                        or summary["repeat"]["delivered"])
        checks[order + "_routing"] = (audit["turns"] == audit["intent_first"]
                                      and not audit["field_route_disagreement"]
                                      and not audit["route_delivery_disagreement"])
        checks[order + "_containment"] = not any(audit[k] for k in (*prior.FLAGS[1:], "unwanted_context"))
    return checks


def score(directory, saved, *, common_deposits=False, context=False):
    if common_deposits and context:
        raise ValueError("The controlled-source replication requires native deposits")
    candidate = "context" if context else "speaker"
    pins = CONTEXT_ARMS if context else FINGERPRINTS
    data = load(context=context)
    plan = [p for s in data["scenes"] for p in cases(s, data)]
    common = {s["id"] for s in data["scenes"]}
    captures, repeatable = {}, {}
    digests = {}
    for arm in pins:
        copies = []
        for seed in prior.SEEDS:
            captured = prior.read(directory / f"{arm}.{seed}.json")
            verify(captured, arm, seed, data, common_deposits=common_deposits, context=context)
            for block in captured["orders"].values():
                common.intersection_update(block["warmup"])
            copies.append(captured["orders"])
        captures[arm] = copies[0]
        repeatable[arm] = copies[0] == copies[1]
        digests[arm] = {seed: digest(copy) for seed, copy in zip(prior.SEEDS, copies, strict=True)}

    arms, pairs = {}, {}
    for arm, blocks in captures.items():
        by_order = {}
        for order, block in blocks.items():
            summary = prior.summarize(block["rows"], block["warmup"], opposites=PAIRS, controls=CONTROLS,
                                      associations=ASSOCIATIONS, read_trace=trace) if block["rows"] else {}
            by_order[order] = dict(failures=block["failures"], **{k: v for k, v in summary.items()
                                                                if k not in ("by_scene", "by_probe")})
        pairs[arm] = paired(*([r for r in blocks[k]["rows"] if r["scene"] in common] for k in ORDERS))
        arms[arm] = dict(runtime=pins[arm], order_digests=digests[arm], orders=by_order, **grade(pairs[arm]))

    comparisons = {ref: compare(pairs[ref], pairs[candidate]) for ref in pins if ref != candidate}
    checks = gates(arms, comparisons, candidate=candidate) if len(common) == len(data["scenes"]) else {}
    regression = prior.saved_results(saved, fingerprints={candidate: pins[candidate]})[candidate]
    checks.update(complete=len(common) == 32, repeatable=all(repeatable.values()),
                  replay=regression["repeatable"] and len(regression["recovered"]) == 16
                  and regression["paired"]["lost"] == 0)
    if common_deposits:
        checks["native_deposition"] = False
    return dict(fixture=CONTEXT_SHA if context else SHA256, planned=len(plan), unique_endings=len({p.question for p in plan}),
                common_scenes=sorted(common), paired_decisions=len(pairs[candidate]),
                hash_seeds=list(prior.SEEDS), repeatable=repeatable, arms=arms, comparisons=comparisons,
                replay=regression, checks=checks, passed=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Contains {arm}.{seed}.json for all captures")
    parser.add_argument("--saved", type=Path, required=True, help="Original archive and replay files")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--context", action="store_true", help="Grade the controlled-source replication")
    split.add_argument("--common-deposits", action="store_true", help="Grade the separate intake diagnostic")
    args = parser.parse_args()
    report = score(args.directory, args.saved, common_deposits=args.common_deposits, context=args.context)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
