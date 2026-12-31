#!/usr/bin/env python3
"""Real local worker paths, measured without a scripted answer or forced consult."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, OrderedDict
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_episode_direction as direct
import benchmark_role_admission as experiment
import benchmark_speech_roles as speech

bench = experiment.bench
PROBES = ("category", "referent", "authored", "reversed", "reversed_referent",
          "both", "both_referent", "aside", "withdraw", "switch")
ENGINES = {"baseline": bench.PINS["baseline"], **direct.word.REPAIR_PINS, **direct.COMPACT,
           **speech.BOUNDARIES, **speech.REPEAT}
SHA256 = "f97ea7166eb76e1e7e9d1f2dbbbe170ba8bb07d529673f2ba0ff8b83cb623ef6"
FIXTURES = {"worker": experiment.SHA256, "direct": direct.SHA256, "extra": SHA256,
            **{name: v[1] for name, v in speech.INVENTORIES.items()}}
REVISIONS = ("speech", "boundaries", *speech.REPEAT)
PANELS = {"worker": tuple(ENGINES), "direct": ("repair", "direction", "compact", *REVISIONS),
          "extra": ("direction", "compact", *REVISIONS),
          "speech": ("compact", *REVISIONS), "boundaries": REVISIONS}


ENGINES.update(speech.VOICE)
DIALOGUE = {
    "dialogue": ("unconscious_dialogue_roles.json", "46661d27d9e44017c17cc79ee9adfdc48602e41fc1e15789dc99fc735467842d"),
    "voices": ("unconscious_dialogue_transfer.json", "99f023bf8eae822ffa1da4851f3133ddfecec2fd6d77f8b21b9bbaea9ea6090a"),
}
DIALOGUE["corrected"] = DIALOGUE["voices"]
FIXTURES.update({name: spec[1] for name, spec in DIALOGUE.items()})


def dialogue_schedules(panel):
    name, checksum = DIALOGUE[panel]
    raw = direct.FIXTURE.with_name(name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Unpinned dialogue inventory")
    data = json.loads(raw)
    common = direct.load()
    if (Counter(s["language"] for s in data["scenes"]) != {"en": 4, "ja": 4}
            or len({s["id"] for s in data["scenes"]}) != 8):
        raise ValueError("Incomplete dialogue scenes")
    for s in data["scenes"]:
        sid, lang, a, b = s["id"], s["language"], s["target"], s["foil"]
        warm, neutral = common["warmup"][lang], common["neutral"][lang]
        frame = data["frames"][s["frame"]]
        join = (" " if lang == "en" else "").join
        x, y = s["forward"], s["inverse"]
        quoted, own = frame["report"].format, frame["ask"].format
        ax, by = join([quoted(y), own(x)]), join([quoted(x), own(y)])
        xa, yb = join([own(x), quoted(y)]), join([own(y), quoted(x)])
        if any(Counter(line) != Counter(ax) for line in (by, xa, yb)):
            raise ValueError("Speaker swap changed the inventory")
        # Reproduce the original transfer even where the closing glyph was
        # misidentified. The paired correction is checked independently.
        if panel == "voices":
            broken = ax.replace("”" if lang == "en" else "」", "", 1)
        else:
            closing, = [c for c in ax if c in "”」』"]
            broken = ax.replace(closing, "", 1)

        def case(probe, qs, gold=None, main=a, other=b):
            return sid, probe, main, other, warm, qs, gold or {}

        for probe, left, right in (("plain", x, y), ("first_report", ax, by), ("last_report", xa, yb)):
            yield case(probe + "_a", (left,), {1: "target"})
            yield case(probe + "_b", (right,), {1: "foil"})
        yield case("switch_ab", (ax, yb), {1: "target", 2: "foil"})
        yield case("switch_ba", (by, xa), {1: "foil", 2: "target"})
        yield case("report", (quoted(x),))
        yield case("third_party", (join([quoted(y), frame["other"].format(x)]),))
        yield case("absent_a", (ax,), main=neutral)
        yield case("absent_b", (by,), other=neutral)
        yield case("broken", (broken,))
        yield case("veto", (join([ax, frame["stop"]]),))
        yield case("choice", (join([frame["choice"], by]),))
        yield case("delayed", (quoted(x), x), {2: "target"})


def extra():
    raw = direct.FIXTURE.with_name("unconscious_compact_episode.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unpinned worker inventory")
    data = json.loads(raw)
    if Counter(s["language"] for s in data["scenes"]) != {"en": 4, "ja": 4}:
        raise ValueError("Incomplete short questions")
    return data


def schedules(panel):
    if panel in DIALOGUE:
        yield from dialogue_schedules(panel)
    elif panel == "worker":
        data = experiment.load()
        for scene in data["scenes"]:
            for name, qs, gold in experiment.cases.probes(scene, data):
                if name in PROBES:
                    yield (scene["id"], name, scene["target"], scene["foil"],
                           data["warmup"][scene["language"]], qs, gold)
    elif panel == "direct":
        data = direct.load()
        for s in data["scenes"]:
            for name, a, b, qs, gold in direct.schedules(s, data):
                # Isolate direct competition from any effects of the five
                # unrelated gaps. Keep the warm-up and immediate repeat.
                yield s["id"], name, a, b, data["warmup"][s["language"]], qs[5:], {i-5: v for i, v in gold.items()}
    elif panel in speech.INVENTORIES:
        data = speech.load(panel)
        for s in data["scenes"]:
            for case in speech.cases(s, data):
                qs = (*case.history, case.question)
                gold = {len(qs): case.expected} if case.expected else {}
                yield s["id"], case.name, s["target"], s["foil"], data["warmup"][s["language"]], qs, gold
    elif panel == "extra":
        data = extra()
        for s in data["scenes"]:
            sid, lang, a, b = s["id"], s["language"], s["target"], s["foil"]
            warm, neutral = data["warmup"][lang], data["neutral"][lang]
            yield sid, "literal", s["short"], neutral, warm, (s["short"],), {1: "target"}
            yield sid, "absent", a, neutral, warm, (s["inverse"],), {}
            yield sid, "forward", a, b, warm, (s["forward"],), {1: "target"}
            yield sid, "inverse", a, b, warm, (s["inverse"],), {1: "foil"}
            yield sid, "both", a, b, warm, (s["forward"], s["inverse"]), {1: "target", 2: "foil"}
            yield sid, "fragment", a, b, warm, (s["fragment"],), {}
            yield sid, "control", a, b, warm, (s["control"],), {}
    else:
        raise ValueError(panel)


def gold_steps(history, expected):
    return [[expected[i]] if i in expected else [] for i in range(1, len(history)+2)]


async def path(study, es, work, history, main, other, warmup, reverse, compact, *, snapshot=None):
    session = await es.EngineSession.create("independent")
    try:
        field = session.unconscious
        if not field.intent_echo or field.semantic_index is not None or session.memory.answerability_gate is not None:
            raise ValueError("Unexpected retrieval settings")
        records = [("target", main), ("foil", other)]
        if reverse:
            records.reverse()
        sources = {}
        for role, question in records:
            try:
                trace = study.echo.deposit(field, question, role, study.echo.DRAFT)
            except ValueError as exc:
                if str(exc) != "Source deposit failed":
                    raise
                return dict(refused=True)
            sources[role] = trace
            session.memory.store(trace)
        field.recall_scope_resolver = session.memory.scope_resolver()
        if study.echo.release(field, warmup, sources):
            raise ValueError("Unexpected warmup")
        ask = session.callosum.ask_detail
        plan = field.plan_intent
        requests, selections, turns = [], [], []

        async def watch(payload, *args, **kwargs):
            requests.append(payload)
            return await ask(payload, *args, **kwargs)

        def watch_plan(*args, **kwargs):
            result = plan(*args, **kwargs)
            if result.selected:
                selections.append(dict(seed_id=result.selected[0], source_qid=result.selected[1]))
            return result

        session.callosum.ask_detail = watch
        field.plan_intent = watch_plan
        rules = session.controller.prefrontal_cortex
        sixth = None
        for index, question in enumerate([*history, history[-1]], 1):
            requests.clear()
            selections.clear()
            if index == 6 and not compact:
                sixth = bench.before_six(SimpleNamespace(controller=session.controller, traces=sources), question)
            observation = {"before": snapshot(session, sources)} if snapshot else {}
            prior = {**sources, **{t.qid: t for t in session.memory.past_qas
                     if t.seed_id and t.qid and t.qid.startswith("turn-")}}

            def role(item, verify=False):
                name = study.source(item, prior, verify=verify)
                return "detour" if name == "new" and item["source_qid"] == "turn-5" else name

            params = dict(question=question, return_telemetry=True, qid=f"turn-{index}",
                          leading_brain="left", answer_mode="plain", system2_mode="off")
            out = await es._handle_process(session, params, blob_root=work, blob_index={},
                                           vision_cache=OrderedDict(), vision_cache_limit=2)
            events = out["telemetry"]
            summary = next(x for x in events if x["event"] == "unconscious_field")["summary"]
            attempts = [item for item in summary["harvest_attempts"] if item["similarity_source"] != "intent_withheld"]
            flags = dict(short=not rules.should_include_long_term_memory(question),
                         trivial=rules.is_trivial_chat_turn(question)) if compact else {}
            turns.append(dict(**flags, **observation,
                planned=sorted(set(map(role, selections))), consults=len(requests),
                reasons=sorted({r for item in attempts for r in item["failure_reasons"]}),
                emerged=[role(item) for item in summary["emergent_ideas"]],
                delivered=[role(item, True) for req in requests for item in req.get("memory_evidence", [])],
                cue=field.cue_activity(), markers=study.canaries(str(requests), sources),
                leaked=study.echo.leaks(out["answer"], sources),
                draft=any(study.echo.DRAFT in str(item) for item in requests),
            ))
        return dict(refused=False, turns=turns, sixth=sixth)
    finally:
        await session.close()


async def collect(study, es, work, rows, panel, jobs=1, *, inventory=None, snapshot=None):
    """Bound independent sessions, keeping each conversation and deposit order serial."""
    queue = enumerate(schedules(panel) if inventory is None else inventory)
    observe_path = partial(path, snapshot=snapshot) if snapshot else path
    completed = {}

    async def run():
        for i, (sid, name, a, b, warm, qs, gold) in queue:
            orders = []
            for reverse in (False, True):
                with TemporaryDirectory(dir=work) as slot:
                    orders.append(await observe_path(study, es, Path(slot), qs, a, b, warm, reverse, panel != "worker"))
            completed[i] = dict(scene=sid, probe=name, orders=orders, gold=gold_steps(qs, gold))

    tasks = [asyncio.create_task(run()) for _ in range(jobs)]
    try:
        await asyncio.gather(*tasks)
    finally:
        # Keep the process-wide transport guard active through sibling cleanup.
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        rows.extend(completed[i] for i in sorted(completed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    panels = {name: (*arms, "voice") for name, arms in PANELS.items()}
    panels.update(dict.fromkeys(DIALOGUE, ("baseline", "repeat", "voice")))
    parser.add_argument("panel", choices=panels)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1, metavar="1..32",
                        help="Overlapping independent paths. Turns in one session always run serially.")
    args = parser.parse_args()
    run_worker(args, {ENGINES[k] for k in panels[args.panel]}, FIXTURES[args.panel])


def run_worker(args, fingerprints, fixture, *, inventory=None, snapshot=None):
    """Run a pinned inventory with the same worker, approvals and transport guard."""
    if not 1 <= args.jobs <= 32:
        raise ValueError("--jobs must be between 1 and 32")
    engine = args.engine_root.resolve()
    arm = bench.digest(bench.retention.bench.runtime(engine))
    seed = os.environ.get("PYTHONHASHSEED")
    if seed not in bench.retention.bench.SEEDS or arm not in fingerprints:
        raise ValueError("Unexpected engine or seed")
    for name in list(os.environ):
        if name.startswith(("DUALBRAIN_", "OPENAI_", "ANTHROPIC_", "MISTRAL_", "LLM_", "LUNA_",
                            "RIGHT_BRAIN_", "REASONING_DIAL")) or name.endswith("_API_KEY"):
            del os.environ[name]
    os.environ["DUALBRAIN_UNCONSCIOUS_INTENT_ECHO"] = "1"
    sys.path.insert(0, str(engine / "scripts"))
    from offline_provider_guard import forbid_provider_network

    result = dict(complete=False, runtime=arm, fixture=fixture, rows=[],
                  run=dict(panel=args.panel, hash_seed=seed, parallel_paths=args.jobs))
    with args.rows.open("x", encoding="utf-8") as file:
        try:
            with forbid_provider_network() as transport, TemporaryDirectory() as work:
                import benchmark_unconscious_intent_echo as study
                import engine_stdio as es
                if study.ROOT != engine or Path(es.__file__).resolve().parents[1] != engine or any(
                    not Path(mod.__file__).resolve().is_relative_to(engine)
                    for k, mod in sys.modules.items() if k.startswith("core.") and getattr(mod, "__file__", None)
                ):
                    raise ValueError("Mixed workers")
                asyncio.run(collect(study, es, Path(work), result["rows"], args.panel, args.jobs,
                                    inventory=inventory, snapshot=snapshot))
            result.update(complete=True, blocked=transport.blocked_requests)
        finally:
            print(bench.compact(result), file=file)


if __name__ == "__main__":
    main()
