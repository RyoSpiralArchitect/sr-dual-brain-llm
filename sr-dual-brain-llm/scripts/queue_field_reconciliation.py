"""Select individual queue changes corroborated by an independently prompted answer."""

import json

from coordinated_policy import answer_fields, inspect_draft, usable_values
from critic_claim_gate import _equal
from queue_verifier_response import normalize_verifier_response


_COUNTERS = ("successes", "expired", "ignored", "pending")
_FIELDS = ("served", *_COUNTERS)


def _field_value(field, value):
    if field == "served":
        return isinstance(value, str) and (not value or value.isascii() and value.isalpha() and value.islower())
    return field in _COUNTERS and type(value) is int and value >= 0


def inspect_queue_verification(question, draft, verifier_text):
    """Use the existing evidence checks after narrowly decoding the native response."""
    return inspect_draft(question, draft, normalize_verifier_response(verifier_text)) if draft is not None else []


def queue_reconciliation_values(draft, checks, *, event_count):
    """Yield eligible evidence values for a bounded queue trace and typed draft."""
    if (type(event_count) is not int or event_count < 0 or not isinstance(draft, dict)
            or set(draft) != set(_FIELDS) or not all(_field_value(key, value) for key, value in draft.items())):
        return {}
    return {field: value for field, value in usable_values(checks).items()
            if field in draft and _field_value(field, value)}


def _consistent(answer, event_count):
    served = answer["successes"]
    # Each successful serve consumes its own event and one accepted put.
    processed = 2 * served + answer["expired"] + answer["pending"] + answer["ignored"]
    return processed == event_count and served <= len(answer["served"]) <= 16 * served


def reconcile_queue_answer(draft_stage, draft, checks, regenerated, *, event_count):
    """Project agreement field by field, or retain the draft when projection fails."""
    values = queue_reconciliation_values(draft, checks, event_count=event_count)
    if (not values or draft_stage["output_status"] != "complete" or draft_stage.get("fatal") is not None
            or (regenerated is not None and regenerated.get("fatal") is not None)):
        return None

    fresh = None
    if regenerated is not None and regenerated["output_status"] == "complete":
        fresh = answer_fields(regenerated["output"], _FIELDS)
        if fresh is not None and not all(_field_value(field, value) for field, value in fresh.items()):
            fresh = None
    changes = {} if fresh is None else {
        field: value for field, value in values.items()
        if not _equal(value, draft[field]) and _equal(value, fresh[field])
    }
    reason = "no_independent_field_agreement"
    if changes:
        updated = {**draft, **changes}
        if _consistent(updated, event_count):
            return ("commit_queue_reconciled", "independent_field_agreement",
                    json.dumps(updated, ensure_ascii=False, separators=(",", ":")), "complete", sorted(changes))
        reason = "inconsistent_queue_projection"
    return "retain_queue_reconciled", reason, draft_stage["output"], draft_stage["output_status"], []
