"""Interpret the bounded written-order expiring queue question family."""

from dataclasses import dataclass
from itertools import groupby
from operator import le, lt
import re


_RULES = (
    "A fictional queue starts empty. Process the events in written order, including equal times.\n"
    "{phase} remove all pending jobs whose expiry is {expiry} the event time.\n"
    "put NAME PRIORITY EXPIRY adds one job if NAME is not currently pending; otherwise count a failure.\n"
    "serve removes the job with lowest numerical priority, breaking ties by {tie}.\n"
    "A serve with no pending job counts a failure. Expiration is not a failure.\n"
    "Output the successful served names concatenated as a string in order, and integer counts\n"
    "successes for successful serves, expired for automatic expirations, ignored for failures,\n"
    "and pending for the final queue size."
)
_TRACE_START = "\nEvents (each starts with time):"
_EXPIRY_CLAUSES = {"strict": "strictly less than", "inclusive": "less than or equal to"}
_TIE_CLAUSES = {
    "earliest": "alphabetically earliest name",
    "latest": "alphabetically latest name",
    "fifo": "first insertion among pending jobs",
}
_PHASE_CLAUSES = {
    "before": "Before every event",
    "after": "After every event",
    "timestamp": "After all events at one timestamp, before advancing to another timestamp or finishing,",
}


@dataclass(frozen=True)
class QueueRuleProfile:
    phase: str
    tie: str
    expires_inclusively: bool

    @property
    def name(self):
        prefix = "" if self.phase == "before" else self.phase + "_"
        boundary = "inclusive" if self.expires_inclusively else "strict"
        return f"{prefix}{boundary}_{self.tie}"


_PROFILES = {
    _RULES.format(phase=when, expiry=boundary, tie=order): QueueRuleProfile(phase, tie, expiry == "inclusive")
    for phase, when in _PHASE_CLAUSES.items()
    for expiry, boundary in _EXPIRY_CLAUSES.items()
    for tie, order in _TIE_CLAUSES.items()
}
_FIELDS = frozenset({"served", "successes", "expired", "ignored", "pending"})
_FOOTER = re.compile(
    r"Return only one JSON object\. Use exactly these keys in any order: "
    r"(?P<fields>[a-z]+(?:, [a-z]+){4})\. No explanation or Markdown\."
)
_INTEGER = r"-?[0-9]{1,6}"
_EVENT = re.compile(
    rf"(?P<time>{_INTEGER}) (?:serve|"
    rf"put (?P<name>[a-z]{{1,16}}) (?P<priority>{_INTEGER}) (?P<expiry>{_INTEGER}))"
)
_MAX_QUESTION = 8192
_MAX_EVENTS = 96


@dataclass(frozen=True)
class QueueDerivation:
    rule_profile: str
    answer: dict[str, int | str]


def _prune_expired(pending, time, expires):
    expired_names = [name for name, (_, expiry) in pending.items() if expires(expiry, time)]
    for name in expired_names:
        del pending[name]
    return len(expired_names)


def derive_queue(question: str, fields, *, rule_variants=False, post_event_expiry=False,
                 insertion_order=False, timestamp_expiry=False) -> QueueDerivation | None:
    """Identify the complete rule profile before interpreting a bounded inline trace."""
    names = tuple(fields)
    if len(question) > _MAX_QUESTION or len(names) != len(_FIELDS) or set(names) != _FIELDS:
        return None
    body, _, footer = question.rpartition("\n\n")
    match = _FOOTER.fullmatch(footer)
    if match is None or set(match["fields"].split(", ")) != _FIELDS:
        return None
    rules, marker, trace = body.partition(_TRACE_START)
    profile = _PROFILES.get(rules)
    if not marker or profile is None:
        return None
    if not rule_variants and (profile.expires_inclusively or profile.tie == "latest"):
        return None
    if profile.phase == "after" and not post_event_expiry:
        return None
    if profile.phase == "timestamp" and not timestamp_expiry:
        return None
    if profile.tie == "fifo" and not insertion_order:
        return None
    if trace and not trace.startswith("\n"):
        return None
    lines = trace.removeprefix("\n").removeprefix("\n").split("\n") if trace else []
    if len(lines) > _MAX_EVENTS:
        return None

    events = [_EVENT.fullmatch(line) for line in lines]
    if None in events:
        return None
    expires = le if profile.expires_inclusively else lt
    # Dict iteration keeps the current insertion order, including deletion and reinsertion.
    tie_winner = {"earliest": min, "latest": max, "fifo": next}[profile.tie]
    pending = {}
    served = []
    expired = ignored = 0
    for time, group in groupby(events, key=lambda event: int(event["time"])):
        for event in group:
            if profile.phase == "before":
                expired += _prune_expired(pending, time, expires)

            name = event["name"]
            if name is None:
                if pending:
                    priority = min(priority for priority, _ in pending.values())
                    first = tie_winner(name for name, (rank, _) in pending.items() if rank == priority)
                    served.append(first)
                    del pending[first]
                else:
                    ignored += 1
            elif name in pending:
                ignored += 1
            else:
                pending[name] = (int(event["priority"]), int(event["expiry"]))
            if profile.phase == "after":
                expired += _prune_expired(pending, time, expires)
        if profile.phase == "timestamp":
            expired += _prune_expired(pending, time, expires)

    return QueueDerivation(profile.name, {
        "served": "".join(served), "successes": len(served), "expired": expired,
        "ignored": ignored, "pending": len(pending),
    })


def derive_queue_answer(question: str, fields, *, rule_variants=False,
                        post_event_expiry=False, insertion_order=False,
                        timestamp_expiry=False) -> dict[str, int | str] | None:
    """Derive the answer, using only the standard rules unless explicitly enabled."""
    result = derive_queue(question, fields, rule_variants=rule_variants, post_event_expiry=post_event_expiry,
                          insertion_order=insertion_order, timestamp_expiry=timestamp_expiry)
    return result.answer if result is not None else None
