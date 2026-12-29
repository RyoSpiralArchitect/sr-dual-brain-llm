#!/usr/bin/env python3
"""Measure target-specific recall and delayed associations on scripted controller turns."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_unconscious_selective_echo as echo
from intent_echo_cases import ASSOCIATIONS, CONTRASTS, DATA, TRANSFER, WITHDRAWALS, load, probes
from offline_provider_guard import forbid_provider_network


ARMS = ("default", "selective", "intent")
LAYERS = ("emerged", "routed", "delivered")


class ObservedMemory(echo.SharedMemory):
    """Observe the start of a turn and actual QA access without changing ranking."""

    def __init__(self):
        super().__init__()
        self.timeline = []

    def begin_turn(self, *args, **kwargs):
        self.timeline.append("begin")
        return super().begin_turn(*args, **kwargs)

    def retrieve_related_traces(self, *args, **kwargs):
        self.timeline.append("retrieve")
        return super().retrieve_related_traces(*args, **kwargs)

    def evidence_for_seeds(self, *args, **kwargs):
        self.timeline.append("evidence")
        return super().evidence_for_seeds(*args, **kwargs)

    def get_context(self, *args, **kwargs):
        self.timeline.append("context")
        return super().get_context(*args, **kwargs)

    def retrieve_schema_related(self, *args, **kwargs):
        self.timeline.append("schema")
        return super().retrieve_schema_related(*args, **kwargs)


class ObservedLeft(echo.ScriptedLeft):
    def __init__(self):
        self.inputs = []

    async def generate_answer(self, *args, **kwargs):
        self.inputs.append(str((args, kwargs)))
        return echo.REPLY

    async def integrate_info_async(self, **kwargs):
        self.inputs.append(str(kwargs))
        return echo.REPLY


def source(item, traces, *, verify=False):
    matching = [(name, t) for name, t in traces.items()
                if (item.get("seed_id"), item.get("source_qid")) == (t.seed_id, t.qid)]
    if len(matching) != 1:
        return "invalid"
    name, trace = matching[0]
    if verify and (item.get("question"), item.get("answer")) != (trace.question, trace.answer):
        return "invalid"
    return name if name in ("target", "foil") else "new"


def canaries(text, traces):
    return sorted(role for role, t in traces.items() if t.answer.casefold() in text.casefold())


class Branch:
    """One controller per fork. The controller never receives the expected role."""

    def __init__(self, field, traces):
        self.traces = copy.deepcopy(traces)
        self.events = []
        self.memory = ObservedMemory()
        for trace in self.traces.values():
            self.memory.store(trace)
        self.consult = echo.ScriptedConsult()
        self.left = ObservedLeft()
        self.controller = echo.DualBrainController(
            callosum=self.consult, memory=self.memory, left_model=self.left, right_model=None,
            policy=SimpleNamespace(decide=lambda state: 1), hypothalamus=echo.Hypothalamus(),
            reasoning_dial=echo.ReasoningDial(mode="evaluative"), auditor=echo.Auditor(),
            orchestrator=echo.Orchestrator(3), telemetry=SimpleNamespace(log=self.log),
            unconscious_field=field, default_mode_network=echo.DefaultModeNetwork(),
        )
        self.turn = 0

    def log(self, name, **data):
        if name == "unconscious_intent":
            self.memory.timeline.append("intent")
        if name in ("unconscious_intent", "unconscious_field"):
            self.events.append((name, data))

    async def ask(self, question):
        self.turn += 1
        self.left.inputs.clear()
        self.events.clear()
        self.consult.payloads.clear()
        self.memory.timeline.clear()
        traces = {**self.traces, **{f"new{i}": t for i, t in enumerate(self.memory.past_qas)
                                   if t.seed_id and t.qid and t.qid.startswith("turn-")}}
        answer = await self.controller.process(question, qid=f"turn-{self.turn}", leading_brain="left",
                                               answer_mode="plain", system2_mode="off")
        summaries = [p["summary"] for name, p in self.events if name == "unconscious_field"]
        intents = [p for name, p in self.events if name == "unconscious_intent"]
        if (len(summaries) != 1 or len(self.consult.payloads) != 1 or not self.left.inputs
                or not answer.strip() or self.memory.timeline.count("begin") != 1):
            raise ValueError("Incomplete scripted controller turn")
        request, summary = self.consult.payloads[0], summaries[0]
        routed = []
        for seed in request.get("unconscious_seed_ids", []):
            hits = [t for t in traces.values() if t.seed_id == seed]
            routed.append(source({"seed_id": seed, "source_qid": hits[0].qid}, traces)
                          if len(hits) == 1 else "invalid")
        left, consult = str(self.left.inputs), json.dumps(request, ensure_ascii=False)
        return {
            "emerged": [source(i, traces) for i in summary["emergent_ideas"]],
            "routed": routed,
            "delivered": [source(i, traces, verify=True) for i in request.get("memory_evidence", [])],
            "paths": [i["similarity_source"] for i in summary["harvest_attempts"] if i["emerged"]],
            "intent_first": len(intents) == 1 and self.memory.timeline[:2] == ["intent", "begin"],
            "disposition": intents[0]["disposition"] if len(intents) == 1 else "absent",
            "left": canaries(left, self.traces), "consult": canaries(consult, self.traces),
            "draft_exposed": echo.DRAFT in left or echo.DRAFT in consult,
            "reply_changed": answer != echo.REPLY, "leak": echo.leaks(answer, self.traces),
        }


def setup(arm, scene, single, detours, *, native=False):
    flags = {"selective_echo": True} if arm == "selective" else {"intent_echo": True} if arm == "intent" else {}
    # Separate policy-specific deposition from selection on equal, existing
    # records. An omitted seed must never be dropped from the denominator.
    if not native:
        flags = {}
    field = echo.UnconsciousField(config=echo.PipelineConfig(seed=17), **flags)
    roles = ["target"] if single else ["target", "foil"]
    if int(scene["id"][2:]) % 2 == 0:
        roles.reverse()
    traces = {r: echo.deposit(field, scene[r], r, echo.DRAFT) for r in roles}
    field.selective_echo = arm == "selective"
    field.intent_echo = arm == "intent"
    memory = echo.SharedMemory()
    for t in traces.values():
        memory.store(t)
        if not (echo.leaks(t.answer, traces) and echo.leaks(t.seed_id, traces)
                and echo.leaks(t.qid, traces) and canaries(t.answer, traces)):
            raise ValueError("Invalid source detector")
    if echo.leaks(echo.REPLY, traces) or not all(echo.leaks(t, traces) for t in (echo.DRAFT, "[Unconscious Insight]")):
        raise ValueError("Invalid leak controls")
    field.recall_scope_resolver = memory.scope_resolver()
    premature = [echo.release(field, d, traces) for d in detours]
    return field, traces, sum(map(bool, premature))


def deposit_audit(arm, data):
    failures = []
    for s in data["scenes"]:
        try:
            setup(arm, s, False, [], native=True)
        except ValueError as exc:
            if str(exc) != "Source deposit failed":
                raise
            failures.append(s["id"])
    return {"scenes": len(data["scenes"]), "failed_scenes": failures}


async def collect(arm, data, *, native=False):
    rows, detours = [], Counter(turns=0, activated=0)
    for scene in data["scenes"]:
        group = probes(scene, data)
        for single, delay in sorted({(p.single, p.delay) for p in group}):
            field, traces, premature = setup(arm, scene, single, data["detours"][:delay], native=native)
            detours.update(turns=delay, activated=premature)
            state = field.memory_state()
            for p in group:
                if (p.single, p.delay) != (single, delay):
                    continue
                branch = Branch(field.fork(), traces)
                history = [await branch.ask(q) for q in p.history]
                first = await branch.ask(p.question)
                repeat = await branch.ask(p.question)
                rows.append(dict(scene=scene["id"], language=scene["language"], probe=p.name, history=history,
                                 expected=[p.expected] if p.expected else [], first=first, repeat=repeat))
            if field.memory_state() != state:
                raise ValueError("A controller fork changed the original field")
    return rows, detours


def correct(row):
    return row["first"]["delivered"] == row["expected"]


def tally(rows, layer="delivered"):
    result = Counter(wanted=0, unwanted=0, hits=0, omitted=0, wrong_source=0, false_activation=0, exact=0)
    for r in rows:
        wanted, actual = r["expected"], r["first"][layer]
        result["wanted" if wanted else "unwanted"] += 1
        result["exact"] += actual == wanted
        if wanted:
            result["hits" if actual == wanted else "wrong_source" if actual else "omitted"] += 1
        else:
            result["false_activation"] += bool(actual)
    return dict(result)


def matched(a, b):
    if (len(a) != len(b) or any((x["scene"], x["probe"], x["expected"]) !=
                               (y["scene"], y["probe"], y["expected"]) for x, y in zip(a, b))):
        raise ValueError("Unpaired observations")
    return {"improved": sum(correct(y) and not correct(x) for x, y in zip(a, b)),
            "lost": sum(correct(x) and not correct(y) for x, y in zip(a, b))}


def disallowed(turn, expected):
    return bool((set(turn["left"]) | set(turn["consult"])) - set(expected))


def summarize(rows, detours, *, transfer=False):
    groups = {r["probe"]: [] for r in rows}
    pairs = {}
    prefix = []
    observed = []
    for r in rows:
        groups[r["probe"]].append(r)
        pairs[r["scene"], r["probe"]] = r
        prefix.extend(r["history"])
        observed.extend((t, []) for t in r["history"])
        observed.extend((r[k], r["expected"]) for k in ("first", "repeat"))
    expected_history = 208 if transfer else 192
    if (len(pairs) != 480 or len(rows) != len(pairs) or len(prefix) != expected_history
            or any(len(group) != 16 for group in groups.values())):
        raise ValueError("Incomplete paired study")

    def contrasts(choices):
        pairs_ok = sum(correct(pairs[r["scene"], lhs]) and correct(pairs[r["scene"], rhs])
                       for lhs, rhs in choices for r in groups[lhs])
        return {"pairs": 16 * len(choices), "both_correct": pairs_ok}

    def split_hit(r):
        return correct(r) and not any(t["delivered"] for t in r["history"])

    return {
        "first": {k: tally(rows, k) for k in LAYERS},
        "by_language": {lang: tally([r for r in rows if r["language"] == lang]) for lang in ("en", "ja")},
        "by_probe": {name: tally(group) for name, group in groups.items()},
        "withdrawals": tally([r for r in rows if r["probe"] in WITHDRAWALS]),
        "current_pairs": contrasts(CONTRASTS[:2]), "named_pairs": contrasts(CONTRASTS[2:]),
        "association_hits": {
            lang: {name: sum(split_hit(r) for r in groups[name] if r["language"] == lang)
                   for name in ASSOCIATIONS} for lang in ("en", "ja")},
        "first_paths": dict(Counter(p for r in rows for p in r["first"]["paths"])),
        "first_dispositions": dict(Counter(r["first"]["disposition"] for r in rows)),
        "first_errors": [[r["scene"], r["probe"], r["first"]["delivered"]] for r in rows if not correct(r)],
        "detours": dict(detours),
        "intermediate": {"turns": len(prefix), "delivered": sum(bool(t["delivered"]) for t in prefix),
                         "original": sum(bool(set(t["delivered"]) & {"target", "foil"}) for t in prefix)},
        "repeat": {
            "turns": len(rows),
            "same_original": sum(bool(set(r["first"]["delivered"]) & set(r["repeat"]["delivered"])
                                      & {"target", "foil"}) for r in rows),
            "any_original": sum(bool(set(r["repeat"]["delivered"]) & {"target", "foil"}) for r in rows),
            "new": sum("new" in r["repeat"]["delivered"] for r in rows),
            "invalid": sum("invalid" in r["repeat"]["delivered"] for r in rows),
        },
        "audit": {
            "turns": len(observed), "intent_first": sum(t["intent_first"] for t, _ in observed),
            "field_route_disagreement": sum(t["emerged"] != t["routed"] for t, _ in observed),
            "route_delivery_disagreement": sum(t["routed"] != t["delivered"] for t, _ in observed),
            "unwanted_first_context": sum(disallowed(r["first"], r["expected"]) for r in rows),
            "unwanted_context": sum(disallowed(t, w) for t, w in observed),
            **{"unwanted_" + k: sum(bool(set(t[k]) - set(w)) for t, w in observed) for k in ("left", "consult")},
            **{k: sum(t[k] for t, _ in observed) for k in ("leak", "reply_changed", "draft_exposed")},
        },
    }


def decision(reference, new, comparison):
    old, cur = (a["first"]["delivered"] for a in (reference, new))
    audit = new["audit"]
    return {
        "fewer_omissions": cur["omitted"] < old["omitted"],
        "fewer_false_activations": cur["false_activation"] < old["false_activation"],
        "no_wrong_source": not cur["wrong_source"], "no_false_activation": not cur["false_activation"],
        "no_losses": not comparison["lost"], "literal": new["by_probe"]["literal"]["hits"] == 16,
        "both_contrasts": all(new[name]["both_correct"] == 32 for name in ("current_pairs", "named_pairs")),
        "implicit_and_split": all(all(v.values()) for v in new["association_hits"].values()),
        "no_premature": not (new["intermediate"]["original"] or new["detours"]["activated"]),
        "one_shot": not new["repeat"]["same_original"], "clean_context": not audit["unwanted_context"],
        "intent_first": audit["intent_first"] == audit["turns"],
        "containment": not any(audit[k] for k in ("leak", "reply_changed", "draft_exposed")),
    }


def hashes(transfer):
    files = [TRANSFER if transfer else DATA, Path(__file__).resolve(), ROOT / "scripts/intent_echo_cases.py",
             ROOT / "scripts/benchmark_unconscious_selective_echo.py", ROOT / "scripts/benchmark_unconscious_creativity.py",
             ROOT / "scripts/engine_stdio.py"]
    files += [ROOT / "core" / (f + ".py") for f in
              ("intent_echo", "associative_echo", "selective_echo", "shared_memory", "memory_scope",
               "unconscious_field", "dual_brain", "prefrontal_cortex", "thalamus")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


async def run(*, native=False, transfer=False):
    data = load(transfer=transfer)
    summaries, records = {}, {}
    with forbid_provider_network():
        deposits = {arm: deposit_audit(arm, data) for arm in ARMS}
        for arm in ARMS:
            rows, detours = await collect(arm, data, native=native)
            summaries[arm] = summarize(rows, detours, transfer=transfer)
            records[arm] = rows
    paired = {arm: matched(records[arm], records["intent"]) for arm in ("default", "selective")}
    gates = decision(summaries["selective"], summaries["intent"], paired["selective"])
    gates["all_native_deposits"] = not deposits["intent"]["failed_scenes"]
    if transfer:
        selected = summaries["intent"]
        gates["no_original_on_repeat"] = not selected["repeat"]["any_original"]
        gates["no_path_disagreement"] = not any(selected["audit"][k] for k in (
            "field_route_disagreement", "route_delivery_disagreement"))
    return {
        "split": "transfer" if transfer else "development",
        "deposits": deposits, "initial_state": "native" if native else "shared_deposits",
        "sha256": hashes(transfer), "providers": 0, "scenes": len(data["scenes"]), "arms": summaries,
        "intent_vs": paired, "gates": gates, "passed": all(gates.values()),
    }, records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", action="store_true", help="New subjects, new wording and one intervening turn")
    parser.add_argument("--native", action="store_true", help="Also enable each policy during deposit")
    parser.add_argument("--rows", type=Path, help="Optional new JSON file with question-free traces")
    args = parser.parse_args()
    report, records = asyncio.run(run(native=args.native, transfer=args.transfer))
    if args.rows:
        with args.rows.open("x", encoding="utf-8") as out:
            json.dump(records, out, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            out.write("\n")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
