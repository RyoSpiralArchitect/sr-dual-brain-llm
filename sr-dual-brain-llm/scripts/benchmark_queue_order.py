#!/usr/bin/env python3
"""Compare the previous queue route with FIFO ties and timestamp-end expiry."""
from functools import partial

from benchmark_queue_post_expiry import PostExpiryTrial
from benchmark_queue_rules import BUDGET, score as score_rules
from benchmark_queue_source import run_experiment
from event_queue_policy import check_queue_draft
from queue_order_cases import load_cases


class QueueOrderTrial(PostExpiryTrial):
    reference_check = staticmethod(PostExpiryTrial.candidate_check)
    rule_wording = False
    wording_extension = False
    archived_group_scope = False
    extended_semantics = False
    composed_wording = False

    @classmethod
    def candidate_check(cls, question, fields, draft, critic):
        return check_queue_draft(
            question, fields, draft, critic, source_repairs=True, rule_variants=True,
            post_event_expiry=True, insertion_order=True, timestamp_expiry=True,
            rule_wording=cls.rule_wording, wording_extension=cls.wording_extension,
            archived_group_scope=cls.archived_group_scope, extended_semantics=cls.extended_semantics,
            composed_wording=cls.composed_wording,
        )


score = partial(score_rules, trial_type=QueueOrderTrial)


if __name__ == "__main__":
    run_experiment(__doc__, load_cases, QueueOrderTrial, score, budgets=BUDGET)
