#!/usr/bin/env python3
"""Compare strict-only and source-bound queue rule profiles."""
from collections import Counter

from benchmark_queue_source import SourceTrial, run_experiment, score as score_source
from event_queue_policy import check_queue_draft
from queue_rule_cases import load_cases

BUDGET = {"fixed": 40, "natural": 40}


class RuleTrial(SourceTrial):
    reference_check = staticmethod(SourceTrial.candidate_check)

    @staticmethod
    def candidate_check(question, fields, draft, critic):
        return check_queue_draft(question, fields, draft, critic,
                                 source_repairs=True, rule_variants=True)


def score(cases, journal, *, trial_type=RuleTrial):
    metrics = score_source(cases, journal, trial_type=trial_type, budgets=BUDGET,
                           include_rule_profile=True)
    by_id = {case["id"]: case for case in cases}
    profiles = Counter()
    profile_mismatches = []
    for row in metrics["rows"]:
        case = by_id[row["case_id"]]
        expected = case["profile"] if case["supported"] else None
        actual = row["rule_profile"]
        route = row["source_route"]
        if actual is not None:
            profiles[actual] += 1
        if route in {"critic_unavailable", "invalid_draft"}:
            # These checks exit before attempting to recognize the question.
            mismatch = actual is not None
        elif route == "unsupported_question":
            mismatch = case["supported"] or actual is not None
        else:
            mismatch = actual is None or actual != expected
        if mismatch:
            profile_mismatches.append([row["case_id"], row["variant"]])
    metrics.update(rule_profile_counts=dict(profiles), profile_mismatches=profile_mismatches)
    if profile_mismatches:
        metrics["quality_advantage"] = False
        metrics["efficiency_without_paired_loss"] = False
    return metrics


if __name__ == "__main__":
    run_experiment(__doc__, load_cases, RuleTrial, score, budgets=BUDGET)
