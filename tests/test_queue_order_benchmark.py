"""Compare both routing decisions on the exact same frozen draft and critic."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_queue_order import QueueOrderTrial
from benchmark_queue_source import fixed_review
from critic_e2e_score import grade
from queue_order_cases import load_cases


@pytest.mark.asyncio
async def test_shadow_uses_existing_route_until_new_rules_are_enabled():
    class OfflineTrial(QueueOrderTrial):
        async def coordinate(self, row, fields, *, measure_retained):
            row["stages"]["coordinated"] = {"terminal": "fallback"}

    cases, _ = load_cases()
    for case in cases:
        profile = case["profile"]
        for variant in ("exact", "wrong"):
            fixed = fixed_review(case, variant)
            row = await OfflineTrial(None, case["question"]).run(
                case_id=case["id"], fields=sorted(case["expected"]), variant=variant,
                fixed=fixed, shadow=True,
            )
            reference, candidate = (row["stages"][arm] for arm in ("reference", "source"))
            if not case["supported"]:
                assert candidate == reference == {"terminal": "fallback"}
                continue
            if profile.endswith("_fifo") or profile.startswith("timestamp_"):
                assert reference == {"terminal": "fallback"}
            else:
                assert reference == candidate
            assert grade(case["expected"], candidate)["grade"] == "exact"
            if variant == "exact":
                assert candidate["terminal"] == "retain_queue_confirmed"
                assert candidate["output"] == fixed[0]
            else:
                assert candidate["terminal"] == "commit_queue_source"
