#!/usr/bin/env python3
"""Compare queue routing with and without a post-event expiry phase."""
from functools import partial

from benchmark_queue_rules import BUDGET, RuleTrial, score as score_rules
from benchmark_queue_source import run_experiment
from event_queue_policy import check_queue_draft
from queue_post_expiry_cases import load_cases


class PostExpiryTrial(RuleTrial):
    reference_check = staticmethod(RuleTrial.candidate_check)

    @staticmethod
    def candidate_check(question, fields, draft, critic):
        return check_queue_draft(question, fields, draft, critic, source_repairs=True,
                                 rule_variants=True, post_event_expiry=True)


score = partial(score_rules, trial_type=PostExpiryTrial)


if __name__ == "__main__":
    run_experiment(__doc__, load_cases, PostExpiryTrial, score, budgets=BUDGET)
