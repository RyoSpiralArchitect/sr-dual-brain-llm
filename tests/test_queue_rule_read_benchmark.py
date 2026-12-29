"""Frozen contrasts, live call order and receipt-bound blind rule substitution."""

from collections import Counter
import copy
from itertools import product
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_reviewer_only import MODEL
from benchmark_queue_matched import FIELDS, RULE_READING_POLICY, SELF_REFINE_NOTE, FIELD_RECONCILIATION_POLICY
from benchmark_queue_rule_read import _run_panels, _score_panels, run, score_directory
from benchmark_queue_rule_followup import frozen_plan
from core.event_queue import queue_interpretation
from core.llm_client import LLMClient
from core.models import _RIGHT_CRITIC_GUARDRAILS, _SYSTEM_GUARDRAILS
from critic_claim_gate import VERIFIER_SYSTEM
from offline_provider_guard import forbid_provider_network
from queue_incomplete_retention_cases import load_cases as retention
from queue_matched_score import score, validate_shadow_policy
from queue_replication_cases import load_cases as replication
from queue_rule_read_cases import load_panels
from queue_rule_reader import LINE, OPTIONS, RULE_SYSTEM, parse_read
from queue_verifier_json_cases import load_cases as verifier


def structure(question):
    lines = [line.split() for line in question.split("\n\n")[1].splitlines()]
    result, previous = [], None
    for time, command, *_ in lines:
        current = int(time)
        change = 0 if previous is None else (current > previous) - (current < previous)
        result.append((command, change))
        previous = current
    return tuple(result)


def test_disjoint_panels_independent_slots_and_negative_readings():
    earlier = [c for suite in (replication, retention, verifier) for c in suite()[0]]
    headers = {c["question"].split("\n\n")[0] for c in earlier}
    patterns = {structure(c["question"]) for c in earlier}
    outcomes, strata = Counter(), Counter()
    for panel, _ in load_panels()[0]:
        for case in panel:
            q = case["question"]
            header = q.split("\n\n")[0]
            assert header not in headers and structure(q) not in patterns
            headers.add(header)
            patterns.add(structure(q))
            base, trial = [queue_interpretation(q, FIELDS, composed_wording=v) for v in (False, True)]
            strata[case["group"], base.missing] += 1
            if case["group"] == "outside":
                assert trial.missing == base.missing
            for parsed in (base, trial):
                for key in ("phase", "tie"):
                    assert getattr(parsed, key) in (None, case[key])
                if not parsed.missing:
                    assert parsed.resolve({})[0].answer == case["expected"]
            if not base.missing:
                continue
            for labels in product(*(OPTIONS[k] for k in base.missing)):
                selected = dict(zip(base.missing, labels, strict=True))
                fake = {k: {"label": v, "line": LINE[k], "quote": base.rules.splitlines()[LINE[k]-1]}
                        for k, v in selected.items()}
                status, _ = parse_read(base, {"output": json.dumps(fake), "terminal": "returned",
                                              "output_status": "complete"})
                correct = all(case[k] == v for k, v in selected.items())
                outcomes[correct, status] += 1
    assert strata == {("known", ()): 10, ("single", ("phase",)): 5, ("single", ("tie",)): 5,
                      ("both", ("phase", "tie")): 10, ("outside", ("phase",)): 5, ("outside", ("tie",)): 5}
    assert outcomes == {(False, "reader_unanchored"): 220, (True, "reader_unanchored"): 2, (True, "read"): 18}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "rule", "draft"])
@pytest.mark.parametrize("followup", [False, True])
async def test_rule_arms_are_blind_budget_matched_and_auditable(tmp_path, monkeypatch, failure, followup):
    if followup:
        panels, manifest, inventory = frozen_plan("test")
    else:
        panels, digest = load_panels()
    cases = [c for panel, _ in panels for c in panel]
    by_header = {c["question"].split("\nEvents (each starts with time):")[0]: c for c in cases}
    count = 0
    revisions = Counter()

    def lookup(user):
        return next(c for c in cases if c["question"] in user)

    def wrong(case):
        return {**case["expected"], "expired": case["expected"]["expired"] + 1}

    async def scripted(self, url, payload, headers, *, timeout_seconds=None):
        nonlocal count
        count += 1
        system, user = [m["content"] for m in payload["messages"]]
        if system == _SYSTEM_GUARDRAILS:
            if failure == "draft":
                raise RuntimeError("openai returned 429: fixture")
            case = lookup(user)
            value = case["expected"] if case["group"] == "known" else wrong(case)
        elif system.startswith(_RIGHT_CRITIC_GUARDRAILS):
            value = {"verdict": "ok", "issues": [], "fixes": []}
        elif system == VERIFIER_SYSTEM:
            lines = json.loads(user)["question_lines"]
            case = by_header["\n".join(line["text"] for line in lines[:8])]
            value = {"fields": [{"field": k, "value": v, "evidence": [dict(lines[0], quote=lines[0]["text"])],
                                 "derivation": "Count the input rows"} for k, v in case["expected"].items()]}
            for item in value["fields"]:
                item["evidence"][0].pop("text")
        elif system == RULE_SYSTEM:
            if failure == "rule":
                raise RuntimeError("openai returned 401: fixture")
            data = json.loads(user)
            assert set(data) == {"rulebook", "requested"}
            assert len(data["rulebook"]) == 8
            case = by_header["\n".join(line["text"] for line in data["rulebook"])]
            assert case["id"] not in user and "Draft answer" not in user
            assert revisions[case["id"]] == 3
            value = {k: {"label": case[k], "line": LINE[k], "quote": data["rulebook"][LINE[k]-1]["text"]}
                     for k in data["requested"]}
        else:
            case = lookup(user)
            if SELF_REFINE_NOTE in user:
                revisions[case["id"]] += 1
                value = case["expected"] if revisions[case["id"]] == 1 else wrong(case)
            else:
                value = wrong(case)
        return {"id": f"test-rule-{count}", "model": MODEL,
                "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18,
                          "completion_tokens_details": {"reasoning_tokens": 5}},
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(LLMClient, "_post_json", scripted)
    root = tmp_path / "run"
    with forbid_provider_network():
        if followup:
            assert await _run_panels(panels, root, manifest, {"prior"}) == (failure is None)
            report = _score_panels(panels, root, manifest, {"prior"})
            assert report["prior_ids_checked"] == 1
            assert count <= report["physical_cap"] == 272
            assert (report["planned"], report["panel_sizes"]) == (34, [4, 10, 10, 10])
            with pytest.raises(ValueError, match="Unexpected experiment manifest"):
                score_directory(*load_panels(), root)
        else:
            assert await run(panels, digest, "test", root) == (failure is None)
            report = score_directory(panels, digest, root)
    assert report == json.loads((root / "metrics.json").read_bytes())
    assert report["receipts"]["checkpointed_requests"] == count <= 320
    if failure:
        assert report["panels"][1]["status"] == "not_started"
        assert not report["criteria"]["full_accounting"] and not report["passes"]
        if failure == "rule":
            assert report["panels"][0]["stop_reason"] == "rule_check:http_401"
        else:
            assert count == 2 and report["panels"][0]["stop_reason"] == "http_429"
        return
    if followup:
        assert count == 227 and report["passes"] and report["pooled"]["paired"] == 34
        ordered = [r["case_id"] for p in report["panels"] for r in p["rows"]]
        assert ordered == [i for p in inventory["unsubmitted_cases"] for i in p["ordered_ids"]]
        assert not set(ordered).intersection(inventory["previously_attempted_excluded"])
        with pytest.raises(ValueError, match="repeated native response ID"):
            _score_panels(panels, root, manifest, {"test-rule-1"})
        with pytest.raises(FileExistsError):
            await _run_panels(panels, root, manifest, set())
        return
    assert count == 270 and report["passes"]
    pooled = report["pooled"]
    assert pooled["reading"]["requested"] == 30
    assert pooled["reading"]["status"] == {"read": 18, "reader_abstained": 10, "reader_unanchored": 2}
    assert pooled["grammar_shortcuts"]["paired"] == 9
    assert pooled["combined_substitutions"]["paired"] == 21
    assert pooled["arms"]["reference"]["cost"]["admissions"] == 140
    assert pooled["arms"]["reader"]["cost"]["admissions"] == 140
    assert pooled["arms"]["combined"]["cost"]["admissions"] == 122
    assert pooled["arms"]["combined"]["solo"]["exact"] == 19
    assert pooled["arms"]["combined"]["wrong_to_exact"] == 18
    assert pooled["physical"]["usage"]["reasoning_tokens"] == {"known_total": count * 5, "missing_admissions": 0}
    assert pooled["historical"]["source_fields"]["exact"] == pooled["arms"]["reference"]["exact"]
    assert not pooled["reading"]["misread"]
    folder = root / "panel-1"
    with pytest.raises(ValueError, match="repeated native response ID"):
        score_directory(panels, digest, root, excluded_journals=[folder / "journal.json"])
    native = json.loads((folder / "journal.json").read_bytes())
    assert native["queue_policy"] == RULE_READING_POLICY
    first = next(i for i, r in enumerate(native["rows"]) if "rule_check" in r)
    with pytest.raises(ValueError, match="Unexpected rule comparison"):
        validate_shadow_policy(FIELD_RECONCILIATION_POLICY, native["rows"][first])
    for change in ("missing", "extra", "modified", "prompt", "duplicate", "answer", "usage", "usage_missing"):
        bad = copy.deepcopy(native)
        row = bad["rows"][first]
        read = row["rule_check"]
        if change == "missing":
            row.pop("rule_check")
        elif change == "extra":
            next(r for r in bad["rows"] if "rule_check" not in r)["rule_check"] = read
        elif change == "modified":
            row["rule_deliveries"]["combined"]["uses"] = ["draft", "revision_1"]
        elif change == "prompt":
            read["admission"]["request"]["messages"][1]["content"] += " hidden events"
        elif change == "duplicate":
            read["admission"]["response"]["id"] = row["stages"]["draft"]["admission"]["response"]["id"]
        elif change == "answer":
            read["output"] = "tampered"
        elif change == "usage":
            read["admission"]["response"]["usage"]["total_tokens"] = 19
            assert not score(panels[0][0], bad)["rule_comparison"]["rows"][first]["usage_consistent"]
            continue
        else:
            read["admission"]["response"].pop("usage")
            costs = score(panels[0][0], bad)["rule_comparison"]["physical"]
            assert costs["usage"]["input_tokens"]["missing_admissions"] == 1
            continue
        with pytest.raises(ValueError):
            score(panels[0][0], bad)
    with pytest.raises(FileExistsError):
        await run(panels, digest, "test", root)


@pytest.mark.asyncio
async def test_followup_requires_exact_tail_and_private_provenance(tmp_path, monkeypatch):
    import benchmark_queue_rule_followup as followup
    from benchmark_queue_matched import live

    panels, _, inventory = frozen_plan("test")
    cases, digest = panels[0]
    with forbid_provider_network():
        for panel, policy in [(cases[::-1], RULE_READING_POLICY), (cases, FIELD_RECONCILIATION_POLICY)]:
            with pytest.raises(ValueError, match="cohort size"):
                await live(panel, digest, "test", tmp_path, policy=policy)
        with pytest.raises(ValueError, match="six frozen"):
            followup.audit_previous(tmp_path, [], inventory)
        changed = tmp_path / "changed.json"
        changed.write_bytes(followup.INVENTORY.read_bytes() + b"\n")
        monkeypatch.setattr(followup, "INVENTORY", changed)
        with pytest.raises(ValueError, match="inventory changed"):
            frozen_plan("test")
