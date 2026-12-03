"""Scorers require the matched calls and the baseline they support."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
import benchmark_critic_ok_check as sql
import benchmark_event_queue_check as queue
import benchmark_queue_source as source
from benchmark_critic_e2e import NEUTRAL, unavailable
from benchmark_critic_reviewer_only import CAP, MODEL, SECONDS
from core.models import _INTEGRATION_GUARDRAILS, _SYSTEM_GUARDRAILS
from critic_claim_gate import VERIFIER_SYSTEM, verify_prompt


def returned(text, identifier, system, prompt):
    return {
        **unavailable(), "terminal": "returned", "output": text, "output_status": "complete",
        "generation_status": "complete", "latency_ms": 1,
        "admission": {
            "request": {"model": MODEL, "max_completion_tokens": CAP, "messages": [
                {"role": "system", "content": system}, {"role": "user", "content": prompt},
            ]},
            "requested_at": "2026-12-01T00:00:00Z", "http_timeout_seconds": SECONDS,
            "transport": "returned", "response": {
                "id": identifier, "model": MODEL,
                "choices": [{"finish_reason": "stop", "message": {"content": text}}],
            },
        },
    }


def scripted_trial(base, identifier, expected):
    class Trial(base):
        async def verify(self, fields):
            return returned("{}", f"{identifier}-verify", VERIFIER_SYSTEM,
                            verify_prompt(self.question, fields))

        async def stage(self, name, *, draft=None, note=None):
            assert name == sql.FINAL and note == NEUTRAL
            prompt = (
                f"User message:\n{self.question}\n\nDraft answer:\n{draft['output']}\n\n"
                f"Internal collaborator notes (do not output directly):\n{note}\n\nFinal answer:"
            )
            return returned(json.dumps(expected), f"{identifier}-final",
                            f"{_SYSTEM_GUARDRAILS}\n\n{_INTEGRATION_GUARDRAILS}", prompt)

    return Trial


@pytest.mark.asyncio
async def test_source_score_requires_the_complete_injected_draft_stage():
    cases, digest = source.load_cases()
    case = next(case for case in cases if not case["supported"])
    rows = []
    for _, variant in source.schedule([case], "fixed"):
        trial = scripted_trial(source.SourceTrial, variant, case["expected"])(None, case["question"])
        rows.append(await trial.run(case_id=case["id"], fields=sorted(case["expected"]), variant=variant,
                                    fixed=source.fixed_review(case, variant), shadow=True))
    journal = {"cohort": "fixed", "source": "test-only", "complete": True, "fixture_sha256": digest,
               "rows": rows}
    assert source.score([case], journal)["arms"]["baseline"]["wrong_drafts"] == 1
    draft = next(row["stages"]["draft"] for row in rows if row["variant"] == "wrong")
    for field, value in (("terminal", "owner_deadline"), ("output_status", "owner_deadline"),
                         ("generation_status", "complete"), ("latency_ms", 1)):
        original = draft[field]
        draft[field] = value
        with pytest.raises(ValueError, match="frozen controls"):
            source.score([case], journal)
        draft[field] = original


@pytest.mark.asyncio
@pytest.mark.parametrize("module", [queue, sql], ids=["queue", "sqlite"])
async def test_scoring_rejects_fabricated_or_unbound_baselines(module):
    cases, digest = module.load_cases()
    if module is queue:
        cases = cases[:1]
        trials = module.schedule(cases, "fixed")
        cohort = "fixed"
        base = queue.QueueTrial
    else:
        cases = [next(case for case in cases if case["domain"] == "sql")]
        trials = module.plan(cases, forced=True)
        cohort = "forced_ok"
        base = sql.CheckedTrial
    rows = []
    for number, (case, variant) in enumerate(trials):
        trial = scripted_trial(base, number, case["expected"])(None, case["question"])
        kwargs = ({"variant": variant, "fixed": queue.fixed_inputs(case, variant)} if module is queue
                  else {"rep": variant, "injected_draft": json.dumps(sql.plant_error(case["expected"]))})
        rows.append(await trial.run(case_id=case["id"], fields=sorted(case["expected"]), shadow=True, **kwargs))
    journal = {"cohort": cohort, "source": "test-only", "complete": True, "fixture_sha256": digest,
               "rows": rows, "sqlite_version": "test"}
    assert module.score(cases, journal)["calls"]["physical_baseline"]["admissions"] == 2 * len(rows)

    forged = deepcopy(journal)
    for row in forged["rows"]:
        row["stages"]["verifier"] = unavailable()
        row["stages"][sql.FINAL] = unavailable()
    with pytest.raises(ValueError, match="Missing attempted verifier stage"):
        module.score(cases, forged)

    forged = deepcopy(journal)
    forged["rows"][0]["stages"]["verifier"]["admission"]["request"]["max_completion_tokens"] = CAP - 1
    with pytest.raises(ValueError, match="Unmatched verifier admission"):
        module.score(cases, forged)

    forged = deepcopy(journal)
    forged["rows"][0]["stages"][sql.FINAL]["output"] = '{"spoofed":true}'
    with pytest.raises(ValueError, match="Unmatched verified_regenerate completion"):
        module.score(cases, forged)

    forged = deepcopy(journal)
    forged["rows"][0]["stages"][sql.FINAL] = {
        **unavailable(), "terminal": "owner_deadline", "output_status": "owner_deadline",
        "generation_status": "owner_deadline",
    }
    with pytest.raises(ValueError, match="Missing verified_regenerate admission without fatal marker"):
        module.score(cases, forged)

    forged = deepcopy(journal)
    forged["rows"][0]["stages"]["coordinated"]["output"] = '{"spoofed":true}'
    with pytest.raises(ValueError, match="Recorded coordinated baseline does not reproduce"):
        module.score(cases, forged)
