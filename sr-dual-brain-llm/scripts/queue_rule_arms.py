"""Deliver experimental answers before grading, from the exact observed inputs."""

from benchmark_event_queue_check import CALL_STAGES, FINAL, local_answer
from benchmark_queue_matched import FIELDS, QueueReconciliationTrial
from queue_coordination import apply_rule_read


class ComposedRules(QueueReconciliationTrial):
    composed_wording = True


READ = "rule_check"
# These arms share a classification of all clauses unknown to the reference.
# A composed partial reading can veto a conflict, never fill in a failed read.
ARMS = {
    "reference": (False, False, False),
    "grammar": (True, False, False),
    "reader": (False, True, False),
    "combined": (True, True, False),
    "reader_spaces": (False, True, True),
    "combined_spaces": (True, True, True),
}


def _delivery(result, reason, uses):
    return {**{k: result[k] for k in ("terminal", "output", "output_status")},
            "reason": reason, "uses": list(uses)}


def deliver_arms(question, stages, parsed, reading):
    """No case metadata, solo revisions, evaluator labels or grades enter this function."""
    draft, critic = stages["draft"], stages["critic"]
    composed = ComposedRules.candidate_check(question, FIELDS, draft, critic)
    original = [name for name in CALL_STAGES if stages[name]["admission"]]
    if (parsed is None) != (reading is None) or (reading is not None and
            (original != list(CALL_STAGES) or not reading["admission"] or reading["fatal"])):
        raise ValueError("Invalid rule comparison inputs")
    results = {}
    for arm, (grammar, read, spaces) in ARMS.items():
        if grammar and composed.output is not None:
            results[arm] = _delivery(local_answer(composed), composed.status, ("draft", "critic"))
        elif read and parsed is not None:
            result, reason, _ = apply_rule_read(
                question, draft, FIELDS, stages["verifier"], parsed, reading, composed=grammar, spaces=spaces,
            )
            results[arm] = _delivery(result, reason, [k for k in original if k != FINAL] + [READ])
        else:
            result = stages["candidate"]
            results[arm] = _delivery(result, result["terminal"], original)
    return results
