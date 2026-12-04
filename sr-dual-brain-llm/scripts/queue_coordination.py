"""Share the experimental queue fallback across live routing and receipt replay."""

from dataclasses import dataclass

from coordinated_policy import Route, inspect_verification, select_answer, select_route
from critic_claim_gate import render_notes


@dataclass(frozen=True)
class Coordination:
    route: Route
    checks: list
    approved: list
    event_count: int | None = None

    @property
    def notes(self):
        return "" if self.event_count is not None else render_notes(self.approved)

    def deliver(self, draft_stage, draft, regenerated):
        if self.event_count is not None:
            from queue_field_reconciliation import reconcile_queue_answer

            if regenerated is None or regenerated["fatal"]:
                return "not_attempted", "trial_stopped", "", "not_attempted", []
            result = reconcile_queue_answer(
                draft_stage, draft, self.checks, regenerated, event_count=self.event_count,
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
        from event_queue_check import queue_trace_size
        from queue_field_reconciliation import inspect_queue_verification, queue_reconciliation_values

        count = queue_trace_size(question, draft)
        if count is not None:
            recovered_checks = inspect_queue_verification(question, draft, verifier_text)
            if queue_reconciliation_values(draft, recovered_checks, event_count=count):
                return Coordination(route, recovered_checks, [], count)
    return Coordination(route, checks, approved)
