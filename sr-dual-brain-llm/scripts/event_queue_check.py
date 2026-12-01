"""Interpret the bounded written-order expiring queue question family."""

from dataclasses import dataclass
from operator import le, lt
import re


_RULES = (
    "A fictional queue starts empty. Process the events in written order, including equal times.\n"
    "Before every event remove all pending jobs whose expiry is {expiry} the event time.\n"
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
_STANDARD_RULES = _RULES.format(expiry=_EXPIRY_CLAUSES["strict"], tie="earliest")
_PROFILES = {
    _RULES.format(expiry=clause, tie=tie): (f"{expiry}_{tie}", expiry == "inclusive", tie == "latest")
    for expiry, clause in _EXPIRY_CLAUSES.items()
    for tie in _TIE_ORDERS
}
_STANDARD_PROFILES = {_STANDARD_RULES: _PROFILES[_STANDARD_RULES]}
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


def derive_queue(question: str, fields, *, rule_variants=False) -> QueueDerivation | None:
    """Identify the complete rule profile before interpreting a bounded inline trace."""
    names = tuple(fields)
    if len(question) > _MAX_QUESTION or len(names) != len(_FIELDS) or set(names) != _FIELDS:
        return None
    body, _, footer = question.rpartition("\n\n")
    match = _FOOTER.fullmatch(footer)
    if match is None or set(match["fields"].split(", ")) != _FIELDS:
        return None
    profiles = _PROFILES if rule_variants else _STANDARD_PROFILES
    rules = next((header for header in profiles if body.startswith(header)), None)
    if rules is None:
        return None
    trace = body[len(rules):]
    if trace and not trace.startswith("\n"):
        return None
    lines = trace.removeprefix("\n").removeprefix("\n").split("\n") if trace else []
    if len(lines) > _MAX_EVENTS:
        return None

    rule_profile, inclusive, latest_first = profiles[rules]
    expires = le if inclusive else lt
    tie_winner = max if latest_first else min
    pending = {}
    served = []
    expired = ignored = 0
    for line in lines:
        event = _EVENT.fullmatch(line)
        if event is None:
            return None
        time = int(event["time"])
        expired_names = [name for name, (_, expiry) in pending.items() if expires(expiry, time)]
        expired += len(expired_names)
        for expired_name in expired_names:
            del pending[expired_name]

        name = event["name"]
        if name is None:
            if not pending:
                ignored += 1
                continue
            priority = min(priority for priority, _ in pending.values())
            first = tie_winner(name for name, (rank, _) in pending.items() if rank == priority)
            served.append(first)
            del pending[first]
        elif name in pending:
            ignored += 1
        else:
            # Expiration happens only before an event, never after insertion.
            pending[name] = (int(event["priority"]), int(event["expiry"]))

    return QueueDerivation(rule_profile, {
        "served": "".join(served), "successes": len(served), "expired": expired,
        "ignored": ignored, "pending": len(pending),
    })


def derive_queue_answer(question: str, fields, *, rule_variants=False) -> dict[str, int | str] | None:
    """Derive the answer, using only the standard rules unless explicitly enabled."""
    result = derive_queue(question, fields, rule_variants=rule_variants)
    return result.answer if result is not None else None
