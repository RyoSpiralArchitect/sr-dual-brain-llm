"""Route supported event traces using independent full-field corroboration."""

from dataclasses import dataclass
import json

from coordinated_policy import answer_fields
from critic_claim_gate import _equal, native_review_verdict, parse_claims
from event_queue_check import derive_queue


@dataclass(frozen=True)
class QueueDecision:
    status: str
    output: str | None = None
    mismatched_fields: tuple[str, ...] = ()
    rule_profile: str | None = None


def check_queue_draft(question, fields, draft_stage, critic_stage, *,
                      source_repairs=False, rule_variants=False, post_event_expiry=False,
                      insertion_order=False, timestamp_expiry=False, rule_wording=False,
                      wording_extension=False, archived_group_scope=False, extended_semantics=False,
                      composed_wording=False):
    """Keep an agreed draft or apply independently derived changes on supported rules."""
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
    derived = derive_queue(question, names, rule_variants=rule_variants, post_event_expiry=post_event_expiry,
                           insertion_order=insertion_order, timestamp_expiry=timestamp_expiry,
                           rule_wording=rule_wording, wording_extension=wording_extension,
                           archived_group_scope=archived_group_scope, extended_semantics=extended_semantics,
                           composed_wording=composed_wording)
    if derived is None:
        return QueueDecision("unsupported_question")
    rule_profile = derived.rule_profile
    changes = {field: value for field, value in derived.answer.items() if not _equal(original[field], value)}
    if not changes:
        return QueueDecision("retain_queue_confirmed", raw, rule_profile=rule_profile)
    mismatches = tuple(sorted(changes))
    claims, _ = parse_claims(raw, critic_stage["output"])
    replacements = {item["field"]: item["replacement"] for item in claims}
    covered = all(field in replacements and _equal(replacements[field], value)
                  for field, value in changes.items())
    if not covered and not source_repairs:
        return QueueDecision("uncovered_queue_discrepancy", mismatched_fields=mismatches, rule_profile=rule_profile)
    status = "commit_queue_claims" if covered else "commit_queue_source"
    return QueueDecision(status,
                         json.dumps({**original, **changes}, ensure_ascii=False, separators=(",", ":")),
                         mismatches, rule_profile)
