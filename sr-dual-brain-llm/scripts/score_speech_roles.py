#!/usr/bin/env python3
"""Speech-role decisions, retained episodes and protected evidence traces."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_speech_roles as experiment
import score_compact_episode as compact
import score_episode_direction as direct
import score_cue_competition as competition
from benchmark_unconscious_cue_dynamics import digest

first, previous, word = direct.first, direct.previous, direct.word
PINS = experiment.PINS
LITERAL = {"compact": compact.LITERAL["compact"],
           "speech": "5631c443b90f124941bbbbdbf47c4e5d570c69f75492b0adaa6240cdcf5bc752"}
BOUNDARY_LITERAL = {"speech": LITERAL["speech"],
                    "boundaries": "a0b297dc112df8b92ae7e161f0f4158a1671c58144c0e367f587284b166f032b"}


def reversals(rows, left, right):
    ix = {(a["scene"], a["probe"]): (a, b) for a, b in rows}
    return sum(competition.clean(ix[s, left]) and competition.clean(ix[s, right]) for s in {k[0] for k in ix})


def primary(directory, panel="speech", pins=PINS):
    data = experiment.load(panel)
    plan = [(competition.label(s, p), p) for s in data["scenes"] for p in experiment.cases(s, data)]
    if len(plan) != 256 or len({(f["scene"], c.name) for f, c in plan}) != 256:
        raise ValueError("Invalid speaker panel")
    arms, paired = {}, {}
    for arm in pins:
        observations = {}
        for seed in first.SEEDS:
            record = word.grade.read(directory / panel / f"{arm}.{seed}.json")
            competition.validate(record, arm, seed, experiment.INVENTORIES[panel][1], plan, fingerprints=pins)
            observations[seed] = digest([record["orders"], record["resident"]])
            if seed == first.SEEDS[0]:
                paired[arm] = rows = competition.aligned(record)
                audit = competition.audit(record)
        arms[arm] = dict(
            summary=competition.order.robust(rows), audit=audit, observations=observations,
            repeatable=len(set(observations.values())) == 1,
            languages={k: competition.order.robust([p for p in rows if p[0]["language"] == k]) for k in ("en", "ja")},
            by_probe={k: sum(competition.clean(p) for p in rows if p[0]["probe"] == k)
                      for k in sorted({p[0]["probe"] for p in rows})},
            paired_quotes=reversals(rows, "speaker_keeps", "speaker_defers"),
            paired_history=reversals(rows, "reported", "withdrawn"),
            remaining=[[p[0]["scene"], p[0]["probe"]] for p in rows if not competition.clean(p)])
    left, right = (paired[k] for k in pins)
    return dict(arms=arms, delta=dict(competition.compare(left, right),
                new_exposures=len(first.unexpected(right) - first.unexpected(left))))


def score(directory):
    archive = first.ARCHIVE.with_name("unconscious-cue-roles-compact.metrics.json")
    if compact.score(directory) != word.grade.read(archive):
        raise ValueError("Earlier compact study changed")
    return compare(directory, "speech", PINS, LITERAL)


def compare(directory, panel, pins, literal):
    before, after = pins
    edges = ((before, after),)
    old, saved = previous.regressions(directory, engines=pins, literal=literal, compare_to=before)
    protected = {k: previous.study(directory, k, pins=pins, edges=edges) for k in ("roles", "transfer")}
    for k in word.experiment.INVENTORIES:
        protected[k] = word.primary(directory, panel=k, pins=pins, edges=edges)
    protected["direction"] = word.primary(
        directory, panel="direction", pins=pins, edges=edges, schedule=direct.experiment.schedules,
        inventory=(direct.experiment.SHA256, direct.experiment.load()), describe=direct.describe)
    experiment_result = primary(directory, panel, pins)
    source, result = (experiment_result["arms"][k] for k in pins)
    earlier = {k: v["versus_" + before][after] for k, v in old.items()}
    changes = {k: p["paired"][before + "_to_" + after] for k, p in protected.items()}
    comparisons = [experiment_result["delta"], *earlier.values()]
    checks = {
        "complete_deposits": all(not v["refused"] for p in protected.values() for v in p["arms"].values()),
        "gains_en_and_ja": all(result["languages"][l]["clean"] > source["languages"][l]["clean"]
                               for l in ("en", "ja")),
        "fewer_false_returns": result["summary"]["false_activation"] < source["summary"]["false_activation"],
        "no_lost_paths": not any(v["lost"] or v.get("clean_losses") for v in comparisons)
                         and not any(v["lost"] or v["dropped"] or v.get("pairs_lost") for v in changes.values()),
        "no_new_exposures": not any(v["new_exposures"] for v in comparisons)
                            and not any(v["new_unwanted"] or v["new_path_exposures"] or v["common_exposures"]
                                        for v in changes.values()),
        "no_wrong_or_repeat": not result["summary"]["wrong_source"] and not result["summary"]["order_disagreement"]
                              and not result["audit"]["repeat"]["delivered"],
        "contained": not any(result["audit"][k] for k in ("warmup", "unexpected_left", "unexpected_consult",
            "consult_delivery_mismatch", "layer_disagreement", "intent_not_first", "draft_exposed", "leak", "reply_changed")),
        "protected_intake": not protected["transfer"]["arms"][after]["intake"]["false_storage"],
        "literal_traces": all(v["rows_digest"] == first.prior.ARCHIVED_TRANSFER and v["repeatable"]
                              for v in saved.values()),
        "repeatable": all(v["repeatable"] for d in [experiment_result, *protected.values(), *old.values()]
                          for v in d["arms"].values()),
    }
    return dict(engines=pins, fixture=experiment.INVENTORIES[panel][1], **{panel: experiment_result},
                protected={k: v["arms"][after]["summary"] for k, v in (protected | old).items()},
                observations={k: v["arms"][after].get("observations", v["arms"][after].get("order_digests"))
                              for k, v in (protected | old).items()},
                previous=earlier, paired=changes, literal=saved, checks=checks, **{panel + "_pass": all(checks.values())})


def repair(directory):
    archive = first.ARCHIVE.with_name("unconscious-cue-roles-speech.metrics.json")
    original = word.grade.read(archive)
    if score(directory) != original:
        raise ValueError("Earlier speaker study changed")
    result = compare(directory, "boundaries", experiment.BOUNDARIES, BOUNDARY_LITERAL)
    adapted = primary(directory, "speech", experiment.BOUNDARIES)
    result["adapted"] = adapted
    change = adapted["delta"]
    checks = result["checks"]
    checks["adapted_complete"] = (
        adapted["arms"]["boundaries"]["summary"]["clean"] == 256
        and not any(change[k] for k in ("lost", "clean_losses", "new_exposures"))
        and all(v["repeatable"] for v in adapted["arms"].values()))
    earlier = result["protected"]["context"]
    checks["context_improved"] = (
        earlier["clean"] > original["protected"]["context"]["clean"]
        and earlier["false_activation"] < original["protected"]["context"]["false_activation"])
    result["boundaries_pass"] = all(checks.values())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    result = repair(args.directory) if args.repair else score(args.directory)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    raise SystemExit(0 if result["boundaries_pass" if args.repair else "speech_pass"] else 1)
