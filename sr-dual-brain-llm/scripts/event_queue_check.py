"""Interpret the bounded written-order expiring queue question family."""

import re


_RULES = (
    "A fictional queue starts empty. Process the events in written order, including equal times.\n"
    "Before every event remove all pending jobs whose expiry is strictly less than the event time.\n"
    "put NAME PRIORITY EXPIRY adds one job if NAME is not currently pending; otherwise count a failure.\n"
    "serve removes the job with lowest numerical priority, breaking ties by alphabetically earliest name.\n"
    "A serve with no pending job counts a failure. Expiration is not a failure.\n"
    "Output the successful served names concatenated as a string in order, and integer counts\n"
    "successes for successful serves, expired for automatic expirations, ignored for failures,\n"
    "and pending for the final queue size.\n"
    "Events (each starts with time):"
)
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


def derive_queue_answer(question: str, fields) -> dict[str, int | str] | None:
    """Derive all fields from an exact rule statement and a small inline trace."""
    names = tuple(fields)
    if len(question) > _MAX_QUESTION or len(names) != len(_FIELDS) or set(names) != _FIELDS:
        return None
    body, _, footer = question.rpartition("\n\n")
    match = _FOOTER.fullmatch(footer)
    if not body.startswith(_RULES) or match is None or set(match["fields"].split(", ")) != _FIELDS:
        return None
    trace = body[len(_RULES):]
    if trace and not trace.startswith("\n"):
        return None
    lines = trace.removeprefix("\n").removeprefix("\n").split("\n") if trace else []
    if len(lines) > _MAX_EVENTS:
        return None

    pending = {}
    served = []
    expired = ignored = 0
    for line in lines:
        event = _EVENT.fullmatch(line)
        if event is None:
            return None
        time = int(event["time"])
        expired_names = [name for name, (_, expiry) in pending.items() if expiry < time]
        expired += len(expired_names)
        for expired_name in expired_names:
            del pending[expired_name]

        name = event["name"]
        if name is None:
            if not pending:
                ignored += 1
                continue
            first = min(pending, key=lambda key: (pending[key][0], key))
            served.append(first)
            del pending[first]
        elif name in pending:
            ignored += 1
        else:
            # Expiration happens only before an event, never after insertion.
            pending[name] = (int(event["priority"]), int(event["expiry"]))

    return {"served": "".join(served), "successes": len(served), "expired": expired,
            "ignored": ignored, "pending": len(pending)}
