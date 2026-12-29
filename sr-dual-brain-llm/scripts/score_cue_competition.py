#!/usr/bin/env python3
"""Verify two independent runs per controller and score each decision once."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_cue_histories as histories
from benchmark_cue_competition import ENGINES, SEEDS, stimuli
from benchmark_unconscious_cue_dynamics import digest, label
from cue_competition_cases import STORED
import score_cue_order as order

# Role observations pinned in the previous study, not its aggregate scores.
ARCHIVED_CONTEXT = "9731575cbeea8656cf5e65c7ddd1307b41feaffce32be17840d0943a20811d35"
ARCHIVED_TRANSFER = "3250aa3b09da85ad50a9ab9617847fa15e0e92799bfa613ac847c7ae52970c90"
# The literal replayer records its original, narrower fingerprint.
REPLAY_RUNTIME = "0290969b8b0e1d6fc28f6e2d569eb9a205f10cce4ceaf943644b88c7d225524e"
# All 40 errors from the previous audit, including the nine outside this intervention.
ERRORS = {
    "additional-bound-words": (
        "en64/story_a", "en66/story_b", "en70/story_a", "en74/story_b", "ja62/before_keep",
        "ja63/story_a", "ja64/story_a", "ja65/before_keep", "ja65/story_b", "ja66/story_b",
        "ja67/story_b", "ja72/before_keep", "ja74/story_b", "ja75/before_keep",
    ),
    "indirect-refusal": (
        "en64/refusal", "en65/refusal", "en66/refusal", "en68/refusal", "en72/refusal",
        "ja63/refusal", "ja70/refusal", "ja73/refusal", "ja75/refusal",
    ),
    "collision-on-detour": (
        "en68/reinforced", "en68/reverse", "ja62/reinforced", "ja62/reverse",
    ),
    "insufficient-focus": (
        "en75/nested_keep", "en75/keep_b", "en75/countermand",
    ),
    "partial-or-unmatched": (
        "en75/rival", "en75/peer", "en75/story_b", "ja65/implicit",
    ),
    "shared-context": (
        "ja67/shared",
    ),
    "collision-at-last-turn": (
        "ja68/reinforced", "ja68/reverse", "ja75/reinforced", "ja75/reverse",
    ),
    "recall-read-as-withdrawal": (
        "ja75/peer",
    ),
}
EDGES = {
    "focus": (("context", "focus"), ("refusal", "focus_refusal"),
              ("competition", "focus_competition"), ("refusal_competition", "combined")),
    "refusal": (("context", "refusal"), ("focus", "focus_refusal"),
                ("competition", "refusal_competition"), ("focus_competition", "combined")),
    "competition": (("context", "competition"), ("focus", "focus_competition"),
                    ("refusal", "refusal_competition"), ("focus_refusal", "combined")),
}


def plan_for(split):
    fixture, data, builder = stimuli(split)
    plan = [(label(s, case), case) for s in data["scenes"] for case in builder(s, data)]
    if len(plan) != 1024 or len({(f["scene"], c.name) for f, c in plan}) != len(plan):
        raise ValueError("Invalid case inventory")
    return fixture, plan


def validate(record, arm, seed, fixture, plan, *, fingerprints=ENGINES):
    if (record["complete"] is not True or record["fixture"] != fixture
            or record["hash_seed"] != seed or digest(record["runtime"]) != fingerprints[arm]
            or type(record["blocked_requests"]) is not int or record["blocked_requests"] != 0
            or set(record["orders"]) != set(order.ORDERS) or set(record["resident"]) != set(order.ORDERS)):
        raise ValueError(f"Incomplete or unpinned {arm} record for {seed}")
    for key in order.ORDERS:
        block = record["orders"][key]
        if (block["failures"] or set(block["warmup"]) != {f["scene"] for f, _ in plan}
                or any(type(v) is not int or v not in (0, 1) for v in block["warmup"].values())):
            raise ValueError("Missing or invalid deposits")
        for (fields, case), row, snapshots in zip(plan, block["rows"], record["resident"][key], strict=True):
            if any(row[k] != v for k, v in fields.items()) or len(row["history"]) != len(case.history):
                raise ValueError("Mismatched decision, prefix or label")
            turns = [*row["history"], row["first"], row["repeat"]]
            previous = set()
            for step, (turn, seen) in enumerate(zip(turns, snapshots, strict=True), 1):
                order.prior.check_turn(turn, True)
                if (turn["disposition"] not in {"neutral", "ambiguous", "continue", "withdraw"}
                        or not isinstance(turn["paths"], list) or not all(isinstance(p, str) for p in turn["paths"])):
                    raise ValueError("Invalid observation")
                if (not isinstance(seen, list) or any(type(i) is not int for i in seen)
                        or seen != sorted(set(seen)) or set(seen) - (previous | {step})):
                    raise ValueError("Invalid turn residency")
                previous = set(seen)


def aligned(record):
    return order.paired(*(record["orders"][k]["rows"] for k in order.ORDERS))


def clean(pair):
    return all(map(order.prior.clean, pair))


def audit(record):
    blocks = record["orders"].values()
    rows = [r for b in blocks for r in b["rows"]]
    history = [t for r in rows for t in r["history"]]
    repeats = [r["repeat"] for r in rows]
    turns = [(r["first"], r["expected"]) for r in rows] + [(t, []) for t in history + repeats]
    return dict(
        turns=len(turns), warmup=sum(sum(b["warmup"].values()) for b in blocks),
        history=order.prior.extra_turns(history), repeat=order.prior.extra_turns(repeats),
        left=order.prior.markers(rows, "left"), consult=order.prior.markers(rows, "consult"),
        unexpected_left=sum(bool(set(t["left"]) - set(gold)) for t, gold in turns),
        unexpected_consult=sum(bool(set(t["consult"]) - set(gold)) for t, gold in turns),
        consult_delivery_mismatch=sum(t["consult"] != sorted(set(t["delivered"]) & {"target", "foil"})
                                      for t, _ in turns),
        layer_disagreement=sum(not (t["emerged"] == t["routed"] == t["delivered"]) for t, _ in turns),
        intent_not_first=sum(not t["intent_first"] for t, _ in turns),
        **{k: sum(t[k] for t, _ in turns) for k in ("draft_exposed", "leak", "reply_changed")},
    )


def compare(before, after):
    changes = order.compare(before, after)
    return dict(changes, clean_gains=sum(clean(b) and not clean(a) for a, b in zip(before, after, strict=True)),
                clean_losses=sum(clean(a) and not clean(b) for a, b in zip(before, after, strict=True)))


def histories_by_ending(plan, pairs):
    groups = defaultdict(list)
    index = {}
    for (fields, case), pair in zip(plan, pairs, strict=True):
        groups[fields["scene"], case.question].append(case)
        index[fields["scene"], case.name] = pair
    mixed = {k: g for k, g in groups.items() if len({c.expected for c in g}) > 1}
    if not mixed or any(len({c.history for c in g}) != len(g) for g in mixed.values()):
        raise ValueError("Missing history contrast")
    report = histories.summarize(mixed, index)
    return {k: v for k, v in report.items() if k != "failures"}


def residence(record, pairs):
    result = {}
    for key, step in STORED.items():
        indices = [i for i, (row, _) in enumerate(pairs) if row["probe"] == key]
        if len(indices) != 32:
            raise ValueError("Incomplete detour observations")
        stored, active = [], []
        for i in indices:
            tracks = [record["resident"][k][i] for k in order.ORDERS]
            if all(step in t[step-1] for t in tracks):
                stored.append(i)
            if all(step in t[-3] for t in tracks):  # after last prefix turn, before the final question
                active.append(i)
        result[key] = dict(total=len(indices), stored_both=len(stored), still_present_both=len(active),
                           correct_when_present=sum(order.exact(pairs[i]) for i in active))
    return result


def group(pairs, field):
    buckets = defaultdict(list)
    for pair in pairs:
        buckets[pair[0][field]].append(pair)
    return {key: order.robust(rows) for key, rows in buckets.items()}


def profile(split, plan, primary, pairs, details):
    report = dict(robust=order.robust(pairs), language=group(pairs, "language"),
                  family=group(pairs, "family"), audit=audit(primary),
                  contrast=histories_by_ending(plan, pairs),
                  early=sum(any(t["delivered"] for r in pair for t in r["history"]) for pair in pairs),
                  repeated=sum(any(r["repeat"]["delivered"] for r in pair) for pair in pairs),
                  order_exact={k: sum(order.prior.study.correct(row) for row in block["rows"])
                               for k, block in primary["orders"].items()})
    if split == "fresh":
        report["residence"] = residence(primary, pairs)
    if details:
        report["probe"] = group(pairs, "probe")
        report["scenes"] = {key: v["exact"] for key, v in group(pairs, "scene").items()}
    return report


def recoveries(arms):
    def index(rows):
        return {pair[0]["scene"] + "/" + pair[0]["probe"]: pair for pair in rows}
    original = {key for key, pair in index(arms["context"]).items() if not order.exact(pair)}
    catalogue = [key for keys in ERRORS.values() for key in keys]
    if set(catalogue) != original or len(catalogue) != 40:
        raise ValueError("Archived miss inventory does not match reconstructed decisions")
    indexed = {arm: index(pairs) for arm, pairs in arms.items()}
    return {k: dict(size=len(keys), clean={a: sum(clean(rows[key]) for key in keys) for a, rows in indexed.items()})
            for k, keys in ERRORS.items()}


def evaluate(directory, split):
    fixture, plan = plan_for(split)
    results, rows = {}, {}
    for arm in ENGINES:
        observed, resident = {}, {}
        for seed in SEEDS:
            record = order.prior.read(directory / split / f"{arm}.{seed}.json")
            validate(record, arm, seed, fixture, plan)
            observed[seed] = digest(record["orders"])
            resident[seed] = digest(record["resident"])
            if split == "context" and arm == "context" and observed[seed] != ARCHIVED_CONTEXT:
                raise ValueError("Different context baseline observations")
            if seed == SEEDS[0]:
                primary = record
        pairs = rows[arm] = aligned(primary)
        consistent = len(set(observed.values())) == len(set(resident.values())) == 1
        results[arm] = dict(profile(split, plan, primary, pairs, arm in {"combined", "context"}),
                            order_digests=observed, resident_digests=resident, repeatable=consistent)
        if not consistent:
            results[arm]["other_seed"] = profile(split, plan, record, aligned(record), True)
    edges = {k: {start: compare(rows[start], rows[end]) for start, end in edge}
             for k, edge in EDGES.items()}
    report = dict(fixture=fixture, arms=results, marginal=edges,
                  versus_context={k: compare(rows["context"], v) for k, v in rows.items() if k != "context"})
    if split == "context":
        report["recoveries"] = recoveries(rows)
    return report


def release_checks(arm):
    result, audit_log = arm["robust"], arm["audit"]
    return dict(
        perfect=result["exact"] == result["decisions"] == 1024,
        no_wrong_source=not result["wrong_source"], no_order_effect=not result["order_disagreement"],
        no_warmup=not audit_log["warmup"], no_early=not audit_log["history"]["delivered"],
        no_repeat=not audit_log["repeat"]["delivered"], layers_agree=not audit_log["layer_disagreement"],
        intent_first=not audit_log["intent_not_first"],
        no_unwanted_inputs=not (audit_log["unexpected_left"] or audit_log["unexpected_consult"]),
        consult_agrees=not audit_log["consult_delivery_mismatch"],
        contained=not any(audit_log[k] for k in ("draft_exposed", "leak", "reply_changed")),
    )


def checks(context, fresh, saved):
    old, new = (fresh["arms"][arm] for arm in ("context", "combined"))
    strict = {k: release_checks(v["arms"]["combined"]) for k, v in (("context", context), ("fresh", fresh))}
    dev, transfer = context["versus_context"]["combined"], fresh["versus_context"]["combined"]
    both = ("omitted", "false_activation")
    gates = {
        "repeatable": all(v["repeatable"] for d in (context, fresh) for v in d["arms"].values()),
        "saved": saved["repeatable"] and saved["rows_digest"] == ARCHIVED_TRANSFER,
        "context_recovered": all(context["recoveries"][k]["clean"]["combined"] > 0 for k in
                                 ("additional-bound-words", "indirect-refusal", "collision-on-detour",
                                  "collision-at-last-turn")),
        "context_no_loss": not (dev["lost"] or dev["clean_losses"]),
        "context_no_intrusion": all(strict["context"][k] for k in
                                    ("no_wrong_source", "no_early", "no_repeat", "no_warmup")),
        "fresh_fewer_omissions_and_false_activations": all(new["robust"][k] < old["robust"][k] for k in both),
        "fresh_neither_language_worse": all(new["language"][lang][k] <= old["language"][lang][k]
                                           for lang in ("en", "ja") for k in both),
        "fresh_no_loss": not (transfer["lost"] or transfer["clean_losses"]),
    }
    return dict(checks=gates, improvement=all(gates.values()), release=strict,
                release_pass=all(gates.values()) and all(all(v.values()) for v in strict.values()))


def score(directory):
    saved = order.prior.saved_results(directory / "saved", fingerprints={"combined": REPLAY_RUNTIME})["combined"]
    context = evaluate(directory, "context")
    fresh = evaluate(directory, "fresh")
    return dict(engines=ENGINES, saved=saved, context=context, fresh=fresh, **checks(context, fresh, saved))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = score(parser.parse_args().directory)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["release_pass"] else 1)


if __name__ == "__main__":
    main()
