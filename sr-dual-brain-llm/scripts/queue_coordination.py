"""Share the experimental queue fallback across live routing and receipt replay."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from coordinated_policy import Route, inspect_verification, select_answer, select_route
from critic_claim_gate import render_notes

if TYPE_CHECKING:
    from core.event_queue import QueueEvent


@dataclass(frozen=True)
class Coordination:
    route: Route
    checks: list
    approved: list
    events: tuple["QueueEvent", ...] | None = None

    @property
    def notes(self):
        return "" if self.events is not None else render_notes(self.approved)

    def deliver(self, draft_stage, draft, regenerated):
        if self.events is not None:
            from queue_field_reconciliation import reconcile_queue_answer

            if regenerated is None or regenerated["fatal"]:
                return "not_attempted", "trial_stopped", "", "not_attempted", []
            result = reconcile_queue_answer(
                draft_stage, draft, self.checks, regenerated, events=self.events,
            )
            if result is not None:
                return result
        return select_answer(self.route, draft_stage, draft, regenerated)


def plan_coordination(question, draft, verifier_text, claims, *, retain_incomplete=False,
                      normalize=None, reconcile_queue_fields=False):
    checks, approved = inspect_verification(question, draft, verifier_text, claims, normalize=normalize)
    route = select_route(draft, checks, approved, retain_incomplete_without_approval=retain_incomplete)
    # Keep the existing strict early return. Explore field agreement only on
    # bounded queue traces that would already incur a regeneration.
    if reconcile_queue_fields and draft is not None and not route.retain:
        from event_queue_check import queue_trace_events
        from queue_field_reconciliation import inspect_queue_verification, queue_reconciliation_values

        events = queue_trace_events(question, draft)
        if events is not None:
            recovered_checks = inspect_queue_verification(question, draft, verifier_text)
            if queue_reconciliation_values(draft, recovered_checks, event_count=len(events)):
                return Coordination(route, recovered_checks, [], events)
    return Coordination(route, checks, approved)


def apply_rule_read(question, draft_stage, fields, verifier, parsed, reading, *, composed=False, spaces=False):
    """Deliver from a blind rule read, without access to any revised answer."""
    import json

    from coordinated_policy import answer_fields
    from core.event_queue import queue_interpretation
    from queue_field_reconciliation import corroborate_rule_answer, inspect_queue_verification
    from queue_rule_reader import parse_read

    if parsed is None or parsed != queue_interpretation(question, fields):
        raise ValueError("Rule read does not match the queue question")
    draft = answer_fields(draft_stage["output"], fields)
    reason, labels = parse_read(parsed, reading)
    if reason == "read" and composed:
        # Both arms reuse the exact same request. Extra local knowledge can
        # veto a disputed clause but cannot supply a missing model quote.
        refined = queue_interpretation(question, fields, composed_wording=True)
        if any(getattr(refined, k) not in (None, v) for k, v in labels.items()):
            reason = "reader_conflict"
    answer = None
    if reason == "read":
        if (draft is None or draft_stage["output_status"] != "complete" or draft_stage["fatal"]
                or verifier["output_status"] != "complete" or verifier["fatal"]):
            reason = "incomplete_inputs"
        else:
            checks = inspect_queue_verification(question, draft, verifier["output"])
            reason, answer = corroborate_rule_answer(draft, checks, parsed.resolve(labels),
                                                      parsed.events, spaces=spaces)
    output = draft_stage["output"] if answer is None else json.dumps(answer, separators=(",", ":"))
    return {"output": output, "output_status": draft_stage["output_status"],
            "terminal": "retain_rule_draft" if answer is None else "commit_rule_read"}, reason, labels
