"""Compare the current and expanded policies on the same frozen drafts."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
import benchmark_queue_rules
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


@pytest.mark.parametrize("supported,route,profile,valid", [
    (True, "unsupported_question", None, False),
    (False, "unsupported_question", None, True),
    (True, "critic_unavailable", None, True),
    (True, "invalid_draft", None, True),
    (True, "commit_queue_source", None, False),
    (True, "commit_queue_source", "inclusive_latest", False),
    (False, "commit_queue_source", "strict_earliest", False),
])
def test_profile_gates_check_supported_and_unsupported_decisions(monkeypatch, supported, route, profile, valid):
    cases = [
        {"id": "gain", "supported": True, "profile": "inclusive_latest"},
        {"id": "probe", "supported": supported, "profile": "strict_earliest" if supported else None},
    ]
    rows = [
        {"case_id": "gain", "variant": "natural", "source_route": "commit_queue_source",
         "rule_profile": "inclusive_latest"},
        {"case_id": "probe", "variant": "natural", "source_route": route, "rule_profile": profile},
    ]
    # Isolate the profile gate after gains and saved calls have qualified the cohort.
    monkeypatch.setattr(benchmark_queue_rules, "score_source", lambda *args, **kwargs: {
        "rows": rows, "quality_advantage": True, "efficiency_without_paired_loss": True,
    })
    metrics = benchmark_queue_rules.score(cases, {})
    assert metrics["profile_mismatches"] == ([] if valid else [["probe", "natural"]])
    assert metrics["quality_advantage"] is valid
    assert metrics["efficiency_without_paired_loss"] is valid
