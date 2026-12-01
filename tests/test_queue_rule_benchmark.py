"""Compare the current and expanded policies on the same frozen drafts."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_queue_rules import RuleTrial
from benchmark_queue_source import fixed_review
from critic_e2e_score import grade
from queue_rule_cases import load_cases


@pytest.mark.asyncio
async def test_new_profiles_use_only_independently_derived_patches():
    class OfflineTrial(RuleTrial):
        async def coordinate(self, row, fields, *, measure_retained):
            row["stages"]["coordinated"] = {"terminal": "fallback"}

    cases, _ = load_cases()
    for case in cases:
        fields = sorted(case["expected"])
        for variant in ("exact", "wrong"):
            fixed = fixed_review(case, variant)
            row = await OfflineTrial(None, case["question"]).run(
                case_id=case["id"], fields=fields, variant=variant, fixed=fixed, shadow=True,
            )
            stages = row["stages"]
            reference, candidate = stages["reference"], stages["source"]
            if case["profile"] == "strict_earliest":
                assert candidate == reference
            else:
                assert reference["terminal"] == "fallback"
            if not case["supported"]:
                assert candidate == reference
            else:
                assert grade(case["expected"], candidate)["grade"] == "exact"
                assert candidate["terminal"] == ("retain_queue_confirmed" if variant == "exact"
                                                 else "commit_queue_source")
                if variant == "exact":
                    assert candidate["output"] == fixed[0]
