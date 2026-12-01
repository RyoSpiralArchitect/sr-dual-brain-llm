"""Interpret the bounded written-order expiring queue question family."""

from dataclasses import dataclass
from operator import le, lt
import re


_RULES = (
    "A fictional queue starts empty. Process the events in written order, including equal times.\n"
    "{phase} every event remove all pending jobs whose expiry is {expiry} the event time.\n"
    "put NAME PRIORITY EXPIRY adds one job if NAME is not currently pending; otherwise count a failure.\n"
    "serve removes the job with lowest numerical priority, breaking ties by alphabetically {tie} name.\n"
    "A serve with no pending job counts a failure. Expiration is not a failure.\n"
    "Output the successful served names concatenated as a string in order, and integer counts\n"
    "successes for successful serves, expired for automatic expirations, ignored for failures,\n"
    "and pending for the final queue size.\n"
    "Events (each starts with time):"
)
_EXPIRY_CLAUSES = {"strict": "strictly less than", "inclusive": "less than or equal to"}
_TIE_ORDERS = ("earliest", "latest")


@dataclass(frozen=True)
class QueueRuleProfile:
    name: str
    expires_inclusively: bool
    latest_first: bool
    expires_after_action: bool


_BEFORE = "Before"
_AFTER = "After"
_PROFILES_BY_PHASE = {
    phase: {
        _RULES.format(phase=phase, expiry=clause, tie=tie): QueueRuleProfile(
            f"{prefix}{expiry}_{tie}", expiry == "inclusive", tie == "latest", phase == _AFTER,
        )
        for expiry, clause in _EXPIRY_CLAUSES.items()
        for tie in _TIE_ORDERS
    }
    for phase, prefix in ((_BEFORE, ""), (_AFTER, "after_"))
}
_STANDARD_BY_PHASE = {
    phase: {rules: profile for rules, profile in profiles.items()
            if not profile.expires_inclusively and not profile.latest_first}
    for phase, profiles in _PROFILES_BY_PHASE.items()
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


def derive_queue(question: str, fields, *, rule_variants=False, post_event_expiry=False) -> QueueDerivation | None:
    """Identify the complete rule profile before interpreting a bounded inline trace."""
    names = tuple(fields)
    if len(question) > _MAX_QUESTION or len(names) != len(_FIELDS) or set(names) != _FIELDS:
        return None
    body, _, footer = question.rpartition("\n\n")
    match = _FOOTER.fullmatch(footer)
    if match is None or set(match["fields"].split(", ")) != _FIELDS:
        return None
    by_phase = _PROFILES_BY_PHASE if rule_variants else _STANDARD_BY_PHASE
    profiles = by_phase[_BEFORE]
    if post_event_expiry:
        profiles = profiles | by_phase[_AFTER]
    rules = next((header for header in profiles if body.startswith(header)), None)
    if rules is None:
        return None
    trace = body[len(rules):]
    if trace and not trace.startswith("\n"):
        return None
    lines = trace.removeprefix("\n").removeprefix("\n").split("\n") if trace else []
    if len(lines) > _MAX_EVENTS:
        return None

    profile = profiles[rules]
    expires = le if profile.expires_inclusively else lt
    tie_winner = max if profile.latest_first else min
    pending = {}
    served = []
    expired = ignored = 0
    for line in lines:
        event = _EVENT.fullmatch(line)
        if event is None:
            return None
        time = int(event["time"])
        if not profile.expires_after_action:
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
        if profile.expires_after_action:
            expired += _prune_expired(pending, time, expires)

    return QueueDerivation(profile.name, {
        "served": "".join(served), "successes": len(served), "expired": expired,
        "ignored": ignored, "pending": len(pending),
    })


def derive_queue_answer(question: str, fields, *, rule_variants=False,
                        post_event_expiry=False) -> dict[str, int | str] | None:
    """Derive the answer, using only the standard rules unless explicitly enabled."""
    result = derive_queue(question, fields, rule_variants=rule_variants, post_event_expiry=post_event_expiry)
    return result.answer if result is not None else None
