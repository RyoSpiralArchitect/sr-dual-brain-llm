"""Cover the early keep, atomic repair and unchanged coordinated fallback."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_event_queue_check import QueueTrial, fixed_inputs
from critic_e2e_score import grade
from event_queue_cases import load_cases
from event_queue_policy import check_queue_draft


@pytest.mark.asyncio
async def test_local_decisions_use_only_source_and_matched_claims():
    cases, _ = load_cases()

    class NoProviderTrial(QueueTrial):
        async def coordinate(self, row, fields, *, measure_retained):
            row["stages"]["coordinated"] = {"terminal": "matched_fallback"}

    for case in cases:
        for variant in ("exact", "wrong"):
            fixed = fixed_inputs(case, variant)
            row = await NoProviderTrial(None, case["question"]).run(
                case_id=case["id"], fields=sorted(case["expected"]), variant=variant, fixed=fixed,
            )
            stages = row["stages"]
            result = stages["queue_checked"]
            if not case["supported"] or variant == "wrong" and case["wrong_critic_verdict"] == "ok":
                assert result is stages["coordinated"]
                assert result["terminal"] == "matched_fallback"
            else:
                assert stages["coordinated"]["terminal"] == "not_attempted"
                assert grade(case["expected"], result)["grade"] == "exact"
                if variant == "exact":
                    assert result["terminal"] == "retain_queue_confirmed"
                    assert result["output"] == fixed[0]
                else:
                    assert result["terminal"] == "commit_queue_claims"
                    draft = json.loads(fixed[0])
                    final = json.loads(result["output"])
                    assert {name for name in draft if draft[name] != final[name]} == {case["wrong_field"]}


def test_duplicate_requested_name_does_not_authorize_local_decision():
    case = next(case for case in load_cases()[0] if case["supported"])
    raw, review = fixed_inputs(case, "exact")
    draft = {"output": raw, "output_status": "complete", "fatal": None}
    decision = check_queue_draft(case["question"], [*case["expected"], "pending"], draft, review)
    assert decision.status == "unsupported_question"
    assert decision.output is None
