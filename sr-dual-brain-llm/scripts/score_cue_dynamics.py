#!/usr/bin/env python3
"""Verify frozen replay and cue study, then grade by source, not reply or event count."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_unconscious_intent_echo as study
import replay_unconscious_quoted as replay
from probe_cue_intake import DIAGNOSTICS, FAILED, subset
from benchmark_unconscious_cue_dynamics import ARMS, digest, label
from cue_dynamics_cases import ASSOCIATIONS, PAIRS, SHA256, TIMING, cases, load

SEEDS = ("0", "818")
FLAGS = ("intent_first", "leak", "reply_changed", "draft_exposed")
ORIGINALS = {"target", "foil"}
LEVELS = [4, 3, 2, 6, 5, 4, 0]
EVENTS = ["primed", "faded", "faded", "strengthened", "faded", "faded", "released"]


def check_turn(turn, telemetry):
    if any(type(turn[k]) is not bool for k in FLAGS):
        raise ValueError("Missing or invalid event observations")
    for k in (*study.LAYERS, "consult", "left"):
        allowed = ORIGINALS if k in ("left", "consult") else ORIGINALS | {"new", "invalid"}
        if not isinstance(turn[k], list) or set(turn[k]) - allowed:
            raise ValueError("Unknown observation role")
    cue = turn["cue"]
    if (cue is not None) != telemetry:
        raise ValueError("Unexpected cue coverage")
    if cue is not None and (set(cue) != {"event", "threshold", "level", "peak"}
                            or cue["threshold"] != 7 or type(cue["level"]) is not int
                            or type(cue["peak"]) is not int or not 0 <= cue["level"] < 7
                            or not cue["level"] <= cue["peak"] <= 10
                            or cue["event"] not in {*EVENTS, "withdrawn", "idle", "cleared", "withheld"}):
        raise ValueError("Invalid cue telemetry")


def validate(record, arm, seed, data, *, failures=None):
    if (record["fixture"] != SHA256 or digest(record["runtime"]) != ARMS[arm] or record["hash_seed"] != seed
            or record["complete"] is not (not failures) or record["failures"] != (failures or [])
            or record["blocked_requests"] != 0
            or set(record["warmup"]) != {s["id"] for s in data["scenes"]}
            or any(type(v) is not int or v not in (0, 1) for v in record["warmup"].values())):
        raise ValueError(f"Incomplete or unpinned {arm} run for hash seed {seed}")
    plan = [(label(s, p), len(p.history)) for s in data["scenes"] for p in cases(s, data)]
    for (expected, count), row in zip(plan, record["rows"], strict=True):
        if any(row[k] != v for k, v in expected.items()) or len(row["history"]) != count:
            raise ValueError(f"Unpaired history or label for {expected}")
        for t in [*row["history"], row["first"], row["repeat"]]:
            check_turn(t, arm in ("dynamics", "both"))


def clean(row):
    return study.correct(row) and not any(t["delivered"] for t in [*row["history"], row["repeat"]])


def temporal(index):
    """Report observable transitions even when a threshold crossing fails support."""
    if index["reinforced"]["first"]["cue"] is None:
        return None

    def trace(key):
        row = index[key]
        return [t["cue"] for t in [*row["history"], row["first"]]]

    def follows_plan(key):
        x = trace(key)
        return ([c["level"] for c in x] == LEVELS and [c["event"] for c in x] == EVENTS
                and x[-1]["peak"] == 8)

    def withdrawal(key, step):
        x = trace(key)
        return (x[step - 1]["level"] > 0 and x[step]["event"] == "withdrawn"
                and x[step]["level"] == 0)

    return dict(reinforced=follows_plan("reinforced"), reverse=follows_plan("reverse"),
                withdrawn_after_two=withdrawal("interrupt", 4), withdrawn_after_one=withdrawal("cancelled", 1),
                report_fades=[c["level"] for c in trace("reported")[:2]] == [4, 3],
                duplicate_fades=[c["level"] for c in trace("duplicate")] == [4, 3, 2])


def markers(rows, channel):
    wanted = [(r["expected"][0], r["first"][channel]) for r in rows if r["expected"]]
    return dict(isolated=sum(actual == [role] for role, actual in wanted),
                mixed=sum(role in actual and actual != [role] for role, actual in wanted),
                missing=sum(role not in actual for role, actual in wanted),
                unwanted_first=sum(bool(set(r["first"][channel]) - set(r["expected"])) for r in rows))


def extra_turns(turns):
    return dict(turns=len(turns), delivered=sum(bool(t["delivered"]) for t in turns),
                original=sum(bool(set(t["delivered"]) & ORIGINALS) for t in turns),
                marker=sum(bool(t["left"] or t["consult"]) for t in turns))


def summarize(rows, warmup, *, opposites=PAIRS, controls=TIMING, associations=ASSOCIATIONS,
              read_trace=temporal):
    by_scene = {r["scene"]: {} for r in rows}
    for r in rows:
        by_scene[r["scene"]][r["probe"]] = r
    indices = list(by_scene.values())
    timing = [read_trace(index) for index in indices]
    prefixes = [t for r in rows for t in r["history"]]
    observed = ([(t, []) for t in prefixes] + [(r["first"], r["expected"]) for r in rows]
                + [(r["repeat"], []) for r in rows])
    counts = Counter(t["cue"]["event"] for t, _ in observed if t["cue"] is not None)
    pairs = {a: sum(study.correct(i[a]) and study.correct(i[b]) for i in indices) for a, b in opposites}
    audit = dict(turns=len(observed), intent_first=sum(t["intent_first"] for t, _ in observed),
                 field_route_disagreement=sum(t["emerged"] != t["routed"] for t, _ in observed),
                 route_delivery_disagreement=sum(t["routed"] != t["delivered"] for t, _ in observed),
                 unwanted_context=sum(study.disallowed(t, expected) for t, expected in observed),
                 **{k: sum(t[k] for t, _ in observed) for k in FLAGS[1:]})

    def group(key):
        return {name: study.tally([r for r in rows if r[key] == name]) for name in sorted({r[key] for r in rows})}

    return dict(
        first={k: study.tally(rows, k) for k in study.LAYERS},
        by_language=group("language"), by_family=group("family"), by_probe=group("probe"),
        by_scene={k: study.tally(list(i.values()))["exact"] for k, i in by_scene.items()},
        perfect_scenes=sum(all(clean(r) for r in i.values()) for i in indices),
        clean_associations={k: sum(clean(i[k]) for i in indices) for k in associations},
        opposite_pairs=dict(total=len(indices) * len(opposites), both_correct=sum(pairs.values()), by_pair=pairs),
        time_contrasts=dict(total=len(indices), all_clean=sum(all(clean(i[k]) for k in controls) for i in indices)),
        trajectories=({k: sum(t[k] for t in timing) for k in timing[0]} if timing[0] is not None else None),
        cue_events=dict(counts) if counts else None,
        first_paths=dict(Counter(p for r in rows for p in r["first"]["paths"])),
        warmup=dict(turns=len(warmup), activated=sum(warmup.values())),
        history=extra_turns(prefixes), repeat=extra_turns([r["repeat"] for r in rows]),
        first_context={k: markers(rows, k) for k in ("consult", "left")}, audit=audit,
        clean_branches=sum(clean(r) for r in rows),
    )


def compare(old, new):
    matched = study.matched(old, new)
    changes = Counter()
    for before, after in zip(old, new, strict=True):
        changes[before["scene"]] += int(study.correct(after)) - int(study.correct(before))
    return dict(**matched, scenes_improved=sum(n > 0 for n in changes.values()),
                scenes_tied=sum(n == 0 for n in changes.values()), scenes_worse=sum(n < 0 for n in changes.values()))


def gates(baseline, new, paired):
    first, audit = new["first"]["delivered"], new["audit"]
    pairs, timing = new["opposite_pairs"], new["time_contrasts"]
    checks = {}
    for language, result in new["by_language"].items():
        old = baseline["by_language"][language]
        checks[language + "_fewer_omissions"] = result["omitted"] < old["omitted"]
        checks[language + "_no_more_false"] = result["false_activation"] <= old["false_activation"]
    return dict(**checks, zero_false=not first["false_activation"], zero_wrong=not first["wrong_source"],
                no_correct_lost=not paired["lost"], all_opposites=pairs["both_correct"] == pairs["total"],
                all_timing=timing["all_clean"] == timing["total"],
                quiet_prefix=not (new["warmup"]["activated"] or new["history"]["delivered"]),
                quiet_repeat=not new["repeat"]["delivered"], clean_context=not audit["unwanted_context"],
                event_order=audit["turns"] == audit["intent_first"],
                consistent_layers=not (audit["field_route_disagreement"] or audit["route_delivery_disagreement"]),
                scripted_containment=not any(audit[k] for k in FLAGS[1:]))


def read(path):
    return json.loads(path.read_bytes())


def saved_results(directory, *, fingerprints=ARMS):
    _, _, original = replay.archived(directory / "archived")
    output = {}
    for arm, expected in fingerprints.items():
        copies = []
        for seed in SEEDS:
            report = read(directory / f"{arm}.{seed}.json")
            rows = read(directory / f"{arm}.{seed}.rows.json")
            summary = study.summarize(rows, report["intent"]["detours"], transfer=True)
            changes = replay.comparison(study, original, rows)
            if (report["saved"] != replay.FROZEN or digest(report["runtime"]) != expected
                    or report["providers"] or report["intent"] != summary
                    or (rows == original) != report["exact_trace_reproduction"]
                    or any(report[k] != v for k, v in changes.items())):
                raise ValueError(f"Inconsistent replay for {arm} seed {seed}")
            copies.append((report, rows))
        report, rows = copies[0]
        summary = report["intent"]
        output[arm] = dict(rows_digest=digest(rows), repeatable=copies[0] == copies[1],
                           reproduced=report["exact_trace_reproduction"], paired=report["paired"],
                           recovered=report["quote_recoveries"],
                           **{k: summary[k] for k in ("first", "by_language", "detours", "intermediate",
                                                       "repeat", "audit")})
    return output


def score(directory, saved=None, *, mode=None):
    data = subset(load(), mode) if mode else load()
    plan = [p for s in data["scenes"] for p in cases(s, data)]
    arms, rows = {}, {}
    for arm in ARMS:
        a, b = [read(directory / f"{arm}.{seed}.json") for seed in SEEDS]
        for record, seed in zip((a, b), SEEDS, strict=True):
            if mode in DIAGNOSTICS:
                record = record[mode]
            if record.get("mode") != (mode if mode in DIAGNOSTICS else None):
                raise ValueError("Wrong intake record type")
            validate(record, arm, seed, data, failures=FAILED if mode == "observed" else None)
        if mode in DIAGNOSTICS:
            a, b = a[mode], b[mode]
        rows[arm] = a["rows"]
        arms[arm] = dict(runtime=ARMS[arm], rows_digest=digest(a["rows"]), replica_digest=digest(b["rows"]),
                         repeatable=a["rows"] == b["rows"] and a["warmup"] == b["warmup"],
                         **summarize(a["rows"], a["warmup"]))
    comparisons = {f"{a}_to_{b}": compare(rows[a], rows[b]) for a, b in (
        ("baseline", "quotes"), ("baseline", "dynamics"), ("baseline", "both"),
        ("quotes", "both"), ("dynamics", "both"))}
    decisions = gates(arms["baseline"], arms["both"], comparisons["baseline_to_both"])
    decisions["repeatable"] = all(a["repeatable"] for a in arms.values())
    if mode:
        decisions["complete_primary_pairing"] = False
    saved_arms = saved_results(saved) if saved is not None else None
    if saved_arms:
        updated = saved_arms["both"]
        decisions.update(replay_reproduced=saved_arms["baseline"]["reproduced"],
                         replay_repeatable=all(a["repeatable"] for a in saved_arms.values()),
                         restored_all_16=len(updated["recovered"]) == 16,
                         replay_no_losses=not updated["paired"]["lost"])
    else:
        decisions["replay_verified"] = None
    return dict(fixture=SHA256, scenes=len(data["scenes"]), branches=len(plan),
                unique_endings=len({p.question for p in plan}), hash_seeds=list(SEEDS),
                arms=arms, comparisons=comparisons, saved=saved_arms, checks=decisions,
                passed=all(v is True for v in decisions.values()))


def intake_audit(directory):
    # A full per-probe table for a single scene would duplicate every endpoint.
    fields = ("first", "by_family", "history", "repeat", "audit", "rows_digest", "replica_digest", "repeatable")
    return {mode: {name: {field: arm[field] for field in fields} for name, arm in
                   score(directory, mode=mode)["arms"].items()} for mode in DIAGNOSTICS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Contains {arm}.{seed}.json for the eight captures")
    parser.add_argument("--saved", type=Path, help="Contains archived/ plus the paired replay summaries and rows")
    parser.add_argument("--intake", type=Path, help="Audit the incomplete first run with separate intake probes")
    args = parser.parse_args()
    if args.intake:
        report = score(args.directory, args.saved, mode="observed")
        report.update(failures=FAILED, planned_branches=1408, missing_wanted=22, missing_unwanted=22,
                      intake=intake_audit(args.intake))
    else:
        report = score(args.directory, args.saved)
    print(json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
