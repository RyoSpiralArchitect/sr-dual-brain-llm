"""A trusted source patch corrects uncovered queue differences only."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_queue_source import SourceTrial, fixed_review
from critic_e2e_score import grade
from queue_source_cases import load_cases


@pytest.mark.asyncio
async def test_supported_source_patches_ignore_false_or_missing_critic_proposals():
    class OfflineTrial(SourceTrial):
        async def coordinate(self, row, fields, *, measure_retained):
            row["stages"]["coordinated"] = {"terminal": "fallback"}

    cases, _ = load_cases()
    for case in cases:
        for variant in ("exact", "wrong"):
            fixed = fixed_review(case, variant)
            row = await OfflineTrial(None, case["question"]).run(
                case_id=case["id"], fields=sorted(case["expected"]), variant=variant, fixed=fixed,
            )
            result = row["stages"]["source"]
            if not case["supported"]:
                assert result["terminal"] == "fallback"
            else:
                assert row["stages"]["coordinated"]["terminal"] == "not_attempted"
                assert grade(case["expected"], result)["grade"] == "exact"
                if variant == "exact":
                    assert result["terminal"] == "retain_queue_confirmed"
                    assert result["output"] == fixed[0]
                else:
                    assert result["terminal"] == "commit_queue_source"
