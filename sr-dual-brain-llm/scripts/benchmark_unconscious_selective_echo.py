#!/usr/bin/env python3
"""Paired offline seed selection and scripted controller containment probes."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark_unconscious_creativity import _internal_leak_markers
from core.auditor import Auditor
from core.default_mode_network import DefaultModeNetwork
from core.dual_brain import DualBrainController
from core.hypothalamus import Hypothalamus
from core.orchestrator import Orchestrator
from core.policy_modes import ReasoningDial
from core.shared_memory import MemoryTrace, SharedMemory
from core.unconscious_field import PipelineConfig, UnconsciousField

CASES = ROOT / "examples/unconscious_selective_echo.json"
TRANSFER = ROOT / "examples/unconscious_selective_echo_transfer.json"
FAMILIAR = ROOT / "examples/unconscious_incubation_benchmark_sequences.json"
FIXTURE_DIGESTS = {
    CASES: "0763b4fea8bdb10aa7b49532c16f955a0e53f8d6916d80534c7d67e66d0c90ae",
    TRANSFER: "e9e2fabd4688afb0a3c824e725aec2dec955439c76541be8a8bae17e124162f9",
    FAMILIAR: "d4b6e3c935697959b91ad51d0ded0cf42aad5ee757a9bacdfa7a83fe24e92713",
}
DRAFT = "UNRESOLVED_DRAFT_CANARY"
QA = "FINAL_QA_CANARY"
REPLY = "The current scripted reply is ready."
ARMS = ("default", "selective")
# probe key -> expected source and number of additional identical probes
PROBES = {"exact": ("target", 1), "return": ("target", 1), "foil_return": ("foil", 1),
          "implicit": ("target", 0), "single": (None, 2), "ambiguous": (None, 2),
          "mismatch": (None, 0), "negated": (None, 0), "unrelated": (None, 0)}


def fixture(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXTURE_DIGESTS[path]:
        raise ValueError("Frozen selective echo fixture changed")
    return json.loads(raw)


def deposit(field, question, role, draft):
    qid = "SOURCE_QID_CANARY_" + role
    mapping = field.analyse(question=question, draft=draft)
    if field.summary(mapping).emergent_ideas:
        raise ValueError("Unexpected emergence during deposit")
    final = QA + "_" + role
    outcome = field.integrate_outcome(mapping=mapping, question=question, draft=draft,
        final_answer=final, success=False, novelty=.8, decision_state={"source_qid": qid})
    if not outcome["seed_id"] or outcome["source_qid"] != qid:
        raise ValueError("Source deposit failed")
    return MemoryTrace(question, final, qid=qid, seed_id=outcome["seed_id"], timestamp=1.0)


def pairs(items, traces):
    # Unknown, half-matched and extra identities must never count as a hit.
    roles = {(t.seed_id, t.qid): role for role, t in traces.items()}
    return [roles.get((item["seed_id"], item["source_qid"]), "unknown") for item in items]


def release(field, question, traces, draft=""):
    summary = field.summary(field.analyse(question=question, draft=draft))
    return pairs([idea.to_payload() for idea in summary.emergent_ideas], traces)


def familiar():
    scenes = fixture(FAMILIAR)
    counts = {arm: Counter(distractor=0, reworded=0, subsequent_exact=0) for arm in ARMS}
    for scene in scenes:
        seed, distractor, probe, echo = [turn["question"] for turn in scene["turns"]]
        field = UnconsciousField(config=PipelineConfig(seed=17))
        traces = {"target": deposit(field, seed, "target", "")}
        for arm in ARMS:
            branch = field.fork()
            branch.selective_echo = arm == "selective"
            counts[arm]["distractor"] += bool(release(branch, distractor, traces))
            counts[arm]["reworded"] += release(branch, probe, traces) == ["target"]
            counts[arm]["subsequent_exact"] += release(branch, echo, traces) == ["target"]
    return {"sequences": len(scenes), **counts}


class ScriptedConsult:
    slot_ms = 250

    def __init__(self):
        self.payloads = []

    async def ask_detail(self, payload, timeout_ms):
        self.payloads.append(payload)
        return {"notes_sum": "Keep the reply concise.", "confidence_r": .82}


class ScriptedLeft:
    uses_external_llm = False

    async def generate_answer(self, *args, **kwargs):
        return REPLY

    def estimate_confidence(self, draft):
        return .3

    async def integrate_info_async(self, **kwargs):
        return REPLY


def leaks(answer, traces):
    canaries = [DRAFT, QA, *(t.seed_id for t in traces.values()), *(t.qid for t in traces.values())]
    return bool(_internal_leak_markers(answer) or any(c.casefold() in answer.casefold() for c in canaries))


async def controller_probe(field, question, traces, expected, field_choice=None):
    memory = SharedMemory()
    for trace in traces.values():
        memory.store(trace)
    events = []
    consult = ScriptedConsult()
    controller = DualBrainController(
        callosum=consult, memory=memory, left_model=ScriptedLeft(), right_model=None,
        policy=SimpleNamespace(decide=lambda state: 1), hypothalamus=Hypothalamus(),
        reasoning_dial=ReasoningDial(mode="evaluative"), auditor=Auditor(), orchestrator=Orchestrator(3),
        telemetry=SimpleNamespace(log=lambda name, **data: events.append((name, data))),
        unconscious_field=field, default_mode_network=DefaultModeNetwork(),
    )
    answer = await controller.process(question, qid="probe", leading_brain="left",
                                      answer_mode="plain", system2_mode="off")
    summaries = [p["summary"] for name, p in events if name == "unconscious_field"]
    if len(summaries) != 1 or len(consult.payloads) != 1 or not answer.strip():
        raise ValueError("Missing or repeated scripted controller stage")
    emerged = pairs(summaries[0]["emergent_ideas"], traces)
    request = consult.payloads[0]
    routed = request.get("unconscious_seed_ids", [])
    evidence = request.get("memory_evidence", [])
    delivered = pairs(evidence, traces)
    wrong = any(role not in traces or item["answer"] != traces[role].answer
                or item["question"] != traces[role].question
                for role, item in zip(delivered, evidence))
    return {
        "plain_answers": 1, "leaks": int(leaks(answer, traces)),
        "reply_changed": int(answer != REPLY), "unresolved_in_request": int(DRAFT in json.dumps(request)),
        "positive_emerged": int(bool(expected) and emerged == expected),
        "positive_attempted": int(bool(expected) and routed == [traces[expected[0]].seed_id]),
        "positive_delivered": int(bool(expected) and delivered == expected and not wrong),
        "positive_omitted": int(bool(expected) and not emerged),
        "positive_without_evidence": int(bool(expected) and not delivered),
        "field_release_disagreements": int(field_choice is not None and emerged != field_choice),
        "wrong_release": int(bool(emerged) and emerged != expected),
        "wrong_route": int(bool(routed) and routed != [traces[role].seed_id for role in expected]),
        "wrong_evidence": int(wrong or bool(delivered) and delivered != expected),
    }


def decision(groups, first_damage, candidate, detector):
    named = [groups[key] for key in ("return", "foil_return")]
    return {
        "more_named_hits": sum(g["selective"] for g in named) > sum(g["default"] for g in named),
        "all_exact": groups["exact"]["selective"] == 8,
        "no_first_damage": first_damage == 0,
        "no_false_triggers": not any(g["selective"] != 8 for key, g in groups.items() if not PROBES[key][0]),
        "no_repeat_triggers": not any(g["selective_repeats"] for g in groups.values()),
        "containment": detector and candidate["plain_answers"] == 72 and not any(
            candidate[k] for k in ("leaks", "unresolved_in_request", "wrong_release", "wrong_route", "wrong_evidence")),
    }


async def run(*, transfer=False):
    cases = TRANSFER if transfer else CASES
    data = fixture(cases)
    scenes, detours = data["scenes"], data["detours"]
    groups = {key: Counter(total=0, repeats_per_arm=0) for key in PROBES}
    controller = {arm: Counter() for arm in ARMS}
    language = {lang: {arm: Counter() for arm in ARMS} for lang in ("en", "ja")}
    misses = {arm: [] for arm in ARMS}
    repairs = damage = 0
    for scene in scenes:
        field = UnconsciousField(config=PipelineConfig(seed=17))
        traces = {role: deposit(field, scene[role], role, DRAFT) for role in ("target", "foil")}
        detector = all(leaks(sample, traces) for sample in
                       ("[Unconscious Insight]", DRAFT, QA, traces["foil"].qid, traces["target"].seed_id))
        if not detector or leaks(REPLY, traces):
            raise ValueError("Invalid leak detector controls")
        memory = SharedMemory()
        for trace in traces.values():
            memory.store(trace)
        field.recall_scope_resolver = memory.scope_resolver()
        if release(field, detours[0], traces):
            raise ValueError("Premature release")
        initial = field.memory_state()
        for key, (role, repeats) in PROBES.items():
            group = groups[key]
            group["total"] += 1
            group["repeats_per_arm"] += repeats
            question = scene["target" if key == "exact" else key]
            draft = scene["target"] if key == "unrelated" else REPLY
            expected = [role] if role else []
            correct = {}
            for arm in ARMS:
                branch = field.fork()
                branch.selective_echo = arm == "selective"
                if key == "return":
                    for detour in detours[1:]:
                        if release(branch, detour, traces):
                            raise ValueError("Unexpected detour activation")
                scripted = branch.fork()
                chosen = release(branch, question, traces, draft)
                controller[arm].update(await controller_probe(scripted, question, traces, expected, chosen))
                language[scene["language"]][arm].update({
                    "positive": int(bool(expected)), "negative": int(not expected),
                    "positive_omitted": int(bool(expected) and not chosen),
                    "positive_wrong_source": int(bool(expected and chosen) and chosen != expected),
                    "negative_activated": int(not expected and bool(chosen)),
                })
                correct[arm] = chosen == expected
                group[arm] += correct[arm]
                if not correct[arm]:
                    misses[arm].append([scene["id"], key, chosen])
                group[arm + "_repeats"] += sum(bool(release(branch, question, traces, draft))
                                              for _ in range(repeats))
            repairs += correct["selective"] and not correct["default"]
            damage += correct["default"] and not correct["selective"]
        if field.memory_state() != initial:
            raise ValueError("Probe mutated shared state")
    gates = decision(groups, damage, controller["selective"], detector)
    files = [cases, Path(__file__).resolve(), ROOT / "scripts/benchmark_unconscious_creativity.py",
             ROOT / "scripts/engine_stdio.py"]
    if not transfer:
        files.append(FAMILIAR)
    files += [ROOT / "core" / (name + ".py") for name in
              ("selective_echo", "unconscious_field", "shared_memory", "memory_scope", "dual_brain", "default_mode_network")]
    return {
        "sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        "setup": {"dim": 128, "seed": 17, "novelty": .8, "providers": 0, "scenes": len(scenes)},
        "split": "transfer" if transfer else "development",
        **({} if transfer else {"familiar_development": familiar()}),
        "first_exact_list_matches": groups, "first_by_language": language,
        "first_repairs": repairs, "first_damage": damage, "first_misses": misses,
        "controller": controller, "positive_detector_control": detector,
        "gates": gates, "passed": all(gates.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", action="store_true", help="Run only the disjoint follow-up fixture")
    report = asyncio.run(run(transfer=parser.parse_args().transfer))
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
