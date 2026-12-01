"""Route supported event traces using independent full-field corroboration."""

from dataclasses import dataclass
import json

from coordinated_policy import answer_fields
from critic_claim_gate import _equal, native_review_verdict, parse_claims
from event_queue_check import derive_queue_answer


@dataclass(frozen=True)
class QueueDecision:
    status: str
    output: str | None = None
    mismatched_fields: tuple[str, ...] = ()


def check_queue_draft(question, fields, draft_stage, critic_stage):
    """Keep a proven draft or commit only independently corroborated claims."""
    verdict = native_review_verdict(critic_stage)
    if verdict is None:
        return QueueDecision("critic_unavailable")
    if draft_stage.get("fatal") is not None or draft_stage.get("output_status") != "complete":
        return QueueDecision("invalid_draft")
    raw = draft_stage.get("output")
    if not isinstance(raw, str) or len(raw) > 8192:
        return QueueDecision("invalid_draft")
    names = tuple(fields)
    original = answer_fields(raw, names)
    if original is None:
        return QueueDecision("invalid_draft")
    derived = derive_queue_answer(question, names)
    if derived is None:
        return QueueDecision("unsupported_question")
    changes = {field: value for field, value in derived.items() if not _equal(original[field], value)}
    if not changes:
        return QueueDecision("retain_queue_confirmed", raw)
    mismatches = tuple(sorted(changes))
    claims, _ = parse_claims(raw, critic_stage["output"])
    replacements = {item["field"]: item["replacement"] for item in claims}
    if any(field not in replacements or not _equal(replacements[field], value)
           for field, value in changes.items()):
        return QueueDecision("uncovered_queue_discrepancy", mismatched_fields=mismatches)
    return QueueDecision("commit_queue_claims",
                         json.dumps({**original, **changes}, ensure_ascii=False, separators=(",", ":")),
                         mismatches)
