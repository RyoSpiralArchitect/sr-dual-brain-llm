"""Post-event repairs preserve pre-event answers and unsupported fallbacks."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_queue_post_expiry import PostExpiryTrial
from benchmark_queue_source import fixed_review
from critic_e2e_score import grade
from queue_post_expiry_cases import load_cases


@pytest.mark.asyncio
async def test_post_event_repairs_take_only_recognized_questions():
    class OfflineTrial(PostExpiryTrial):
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
            draft, review = row["stages"]["draft"], row["stages"]["critic"]
            checked = PostExpiryTrial.candidate_check(case["question"], fields, draft, review)
            reference, candidate = row["stages"]["reference"], row["stages"]["source"]
            if not case["supported"]:
                assert checked.rule_profile is None
                assert candidate == reference == {"terminal": "fallback"}
                continue
            assert checked.rule_profile == case["profile"]
            assert grade(case["expected"], candidate)["grade"] == "exact"
            if case["profile"].startswith("after_"):
                assert reference["terminal"] == "fallback"
            else:
                assert candidate == reference
            if variant == "exact":
                assert candidate["terminal"] == "retain_queue_confirmed"
                assert candidate["output"] == fixed[0]
            else:
                assert candidate["terminal"] == "commit_queue_source"
