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


# A trace can encode exponentially many tokenizations. Exhausting the search
# budget abstains from the edit, just like an inconsistent projection.
_MAX_SERVICE_STATES = 16_384


def _can_serve(text, count, names, arrivals, tail, expired, pending):
    """Check service order and counts without selecting a priority or expiry rule."""
    if not count <= len(text) <= 16 * count:
        return False

    # Bit k of sizes[i] means the suffix at i can spell exactly k job names.
    # This avoids exploring ambiguous prefixes that cannot finish the string.
    sizes = [0] * len(text) + [1]
    words = [[] for _ in text]
    for start in reversed(range(len(text))):
        for name, bit in names.items():
            end = start + len(name)
            if text.startswith(name, start) and sizes[end]:
                words[start].append((bit, end))
                sizes[start] |= sizes[end] << 1

    # Defer expirations until a serve must fail or we reach the end. Expiring
    # a job just before a duplicate put spends one expiration and admits one
    # extra put without changing the set of names. The put count bounds that
    # slack. Serving a name always clears it until the next put.
    stack = [(0, 0, count, 0, expired)]
    seen = set()
    while stack and len(seen) < _MAX_SERVICE_STATES:
        state = stack.pop()
        if state in seen:
            continue
        seen.add(state)
        slot, start, left, available, remaining = state
        if len(arrivals) - slot < left or not sizes[start] & (1 << left):
            continue
        if slot == len(arrivals):
            if pending <= (available | tail).bit_count() <= pending + remaining:
                return True
            continue
        available |= arrivals[slot]
        # A failed serve requires an empty queue. Charge every job still
        # present and carry none of those names across the failure.
        if len(arrivals) - slot > left and available.bit_count() <= remaining:
            stack.append((slot + 1, start, left, 0, remaining - available.bit_count()))
        if left:
            for bit, end in words[start]:
                if available & bit and sizes[end] & (1 << (left - 1)):
                    stack.append((slot + 1, end, left - 1, available ^ bit, remaining))
    return None if stack else False


def _consistent(answer, events):
    return _projection(answer, events) is True


def _projection(answer, events):
    """True for a witness, False for a contradiction, None for exhausted search."""
    successes, expired, pending = answer["successes"], answer["expired"], answer["pending"]
    accepted = successes + expired + pending
    if accepted + successes + answer["ignored"] != len(events):
        return False
    names, arrivals, added = {}, [], 0
    for event in events:
        if event.name is None:
            arrivals.append(added)
            added = 0
        else:
            added |= names.setdefault(event.name, 1 << len(names))
    # Each distinct name must be admitted at least once. At most one job per
    # name can remain pending, regardless of expiry timing or tie direction.
    return (pending <= len(names) <= accepted <= len(events) - len(arrivals)
            and successes <= len(arrivals)
            and _can_serve(answer["served"], successes, names, arrivals, added, expired, pending))


def corroborate_rule_answer(draft, checks, result, events, *, spaces=False):
    """A rule read does not itself justify discarding a plausible draft."""
    derived, served_names = result
    expected = derived.answer
    verified = usable_values(checks)
    if set(verified) != set(_FIELDS) or not all(_field_value(k, v) for k, v in verified.items()):
        return "verification_incomplete", None
    if not all(_field_value(k, draft[k]) for k in _COUNTERS):
        return "invalid_counter", None
    if any(not _equal(verified[k], expected[k]) for k in _COUNTERS):
        return "counter_disagreement", None
    text = draft["served"]
    if not _field_value("served", text):
        # A separate, secondary condition. A concatenation is not a segmentation.
        if (spaces and isinstance(text, str) and " " in text and tuple(text.split(" ")) == served_names
                and all(_equal(draft[k], expected[k]) for k in _COUNTERS)):
            return "confirmed_name_boundaries", expected
        return "invalid_served", None
    if verified["served"] != expected["served"]:
        return "order_disagreement", None
    feasible = _projection(draft, events)
    if feasible is None:
        return "search_exhausted", None
    if feasible:
        return "plausible_draft", None
    return "confirmed_rule_correction", expected


def reconcile_queue_answer(draft_stage, draft, checks, regenerated, *, events):
    """Project agreement field by field, or retain the draft when projection fails."""
    if not isinstance(events, tuple):
        return None
    values = queue_reconciliation_values(draft, checks, event_count=len(events))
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
        if _consistent(updated, events):
            return ("commit_queue_reconciled", "independent_field_agreement",
                    json.dumps(updated, ensure_ascii=False, separators=(",", ":")), "complete", sorted(changes))
        reason = "inconsistent_queue_projection"
    return "retain_queue_reconciled", reason, draft_stage["output"], draft_stage["output_status"], []
