"""Interpret the bounded written-order expiring queue question family."""

from dataclasses import dataclass
from itertools import groupby
import json
from operator import itemgetter, le, lt
import re
from string import Formatter

from .event_queue_wording import composed_order, composed_phase, extended_expiry_phase, extended_tie_order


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
_EXTENDED_PHASES = {
    **_PHASE_CLAUSES,
    "start": "Before the first event of each adjacent run of events at the same timestamp,",
}
_EXTENDED_TIES = {**_TIE_CLAUSES, "lifo": "last insertion among pending jobs"}
# Preserve every literal in the rule statement. Only the three declared slots
# can vary, and each stays within its own line.
_RULE_HEADER = re.compile("".join(
    re.escape(literal) + (rf"(?P<{slot}>[^\n]+)" if slot else "")
    for literal, slot, _, _ in Formatter().parse(_RULES)
))
# The surrounding serve clause already restricts the choice to a priority tie.
# These constituents refer to the pending entries and their queue admission.
_PENDING = r"(?:(?:still|currently)[ -])?pending"
_CANDIDATES = (
    rf"(?:the )?(?:{_PENDING} (?:tied )?jobs(?: of that priority)?|tied {_PENDING} jobs"
    rf"|(?:tied jobs|jobs|those) (?:that are )?{_PENDING}|tied jobs)"
)
_JOB = rf"(?:{_PENDING} (?:tied )?|tied (?:{_PENDING} )?)?job"
_ADMITTED = (
    r"(?:inserted(?: into the queue)?|added(?: to the queue)?|enqueued"
    r"|(?:put|placed) (?:in|into) the queue)"
)
_ENTERED = r"(?:entered|joined) the queue"
_FIRST = r"(?:first|earliest)"
_RANK = r"(?:first|earliest|oldest)"
_SELECT = r"(?:choosing|selecting|serving|taking|picking)"
_ORDER_DIRECTION = r"(?:, (?:earliest|oldest|first inserted) first)?"
_FIFO_WORDING = re.compile(
    # Which entry was admitted first? Only a current candidate can win.
    rf"(?:which (?:{_JOB}|of {_CANDIDATES})|(?:{_SELECT} )?the {_JOB} (?:that|which)) "
    rf"(?:was {_ADMITTED}|{_ENTERED}) {_FIRST}(?: among {_CANDIDATES})?"
    rf"|(?:{_SELECT} )?the {_FIRST}[ -](?:inserted|enqueued|added) job among {_CANDIDATES}"
    # Nominal forms identify either the winning insertion or natural insertion order.
    rf"|(?:the )?{_RANK} (?:successful )?insertion among {_CANDIDATES}"
    rf"|(?:the )?{_RANK} {_PENDING} insertion"
    rf"|(?:the )?insertion order (?:among|of) {_CANDIDATES}{_ORDER_DIRECTION}"
    rf"|(?:the )?order in which {_CANDIDATES} (?:were {_ADMITTED}|{_ENTERED}){_ORDER_DIRECTION}"
)
# Alternate ways to name the admission or identify a member of the tie.
# Keep the candidate set and the direction attached to the admission itself.
_FIFO_EXTENSION = re.compile(
    rf"(?:the )?{_RANK} (?:entry into|admission to) the queue among {_CANDIDATES}"
    rf"|(?:the )?{_RANK} queue entry among {_CANDIDATES}"
    rf"|(?:whichever (?:one )?of {_CANDIDATES}|whichever {_JOB}|(?:which|whichever) {_JOB} in the tie) "
    rf"(?:was {_ADMITTED}|{_ENTERED}) {_FIRST}(?: among {_CANDIDATES})?"
)

_FINISH_EVENT = r"the (?:last|final) event (?:in|of)"
_FINISH_ALL = r"all (?:the )?events in"
_COMPLETED = r"(?:processed|completed)"
_GROUP = r"(?:run|group|block|sequence|stretch)"
_ADJACENT = r"(?:consecutive|contiguous|adjacent)"
_SHARED_TIME = (
    r"(?:(?:with|at|sharing) (?:the same|a common|a shared) (?:time|timestamp)"
    r"|(?:sharing|that share) (?:one|a) timestamp|with (?:equal|identical|matching) (?:times|timestamps))"
)
_TIMESTAMP_SPAN = re.compile(
    rf"(?P<article>a|each|every) (?:(?P<outer_adj>{_ADJACENT}) )?(?P<group>{_GROUP})"
    rf"(?: of (?:(?P<inner_adj>{_ADJACENT}) )?"
    rf"(?:events {_SHARED_TIME}|(?:same|equal)-(?:time|timestamp) events)| {_SHARED_TIME})"
)
_TIMESTAMP_END = re.compile(
    rf"(?:(?:At the end of|After(?: (?:processing|completing))?(?: (?:{_FINISH_EVENT}|(?P<after_all>{_FINISH_ALL})))?) "
    rf"(?P<after>[^,]+)|(?:Once|When) (?:{_FINISH_EVENT} (?P<last>[^,]+) has been {_COMPLETED}"
    rf"|{_FINISH_ALL} (?P<all_events>[^,]+) have been {_COMPLETED}))"
    rf"(?:, including (?:the (?:last|final) (?P<final_group>{_GROUP})|at (?:the )?end of input))?,"
)
# Finishing every event in one contiguous same-time group sets its sweep point.
_TIMESTAMP_EXTENSION = re.compile(
    rf"(?:Once|When|After) (?:each|every) event in (?P<article>a|each|every) {_ADJACENT} "
    rf"(?:same|equal)-(?:time|timestamp) (?P<group>{_GROUP}) "
    rf"has (?:run|finished|been {_COMPLETED})"
    rf"(?:, including (?:in )?the (?:last|final) (?P=group))?,"
)


def _is_timestamp_end(phase, wording_extension, archived_group_scope):
    if wording_extension:
        extension = _TIMESTAMP_EXTENSION.fullmatch(phase)
        if extension is not None:
            return archived_group_scope or extension["article"] == "a"
    boundary = _TIMESTAMP_END.fullmatch(phase)
    if boundary is None:
        return False
    span = _TIMESTAMP_SPAN.fullmatch(boundary["after"] or boundary["last"] or boundary["all_events"])
    if span is None or not (span["outer_adj"] or span["inner_adj"]):
        return False
    # "All events in every group" can defer the sweep until the whole trace ends.
    # Archived policies admitted only "each/every" spans, even under "all events".
    requires_singular = not archived_group_scope and bool(boundary["after_all"] or boundary["all_events"])
    if requires_singular != (span["article"] == "a"):
        return False
    return boundary["final_group"] in (None, span["group"])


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


def _profiles(phases, ties):
    return {
        _RULES.format(phase=when, expiry=boundary, tie=order): QueueRuleProfile(phase, tie, expiry == "inclusive")
        for phase, when in phases.items()
        for expiry, boundary in _EXPIRY_CLAUSES.items()
        for tie, order in ties.items()
    }


_PROFILES = _profiles(_PHASE_CLAUSES, _TIE_CLAUSES)
_EXTENDED_PROFILES = _profiles(_EXTENDED_PHASES, _EXTENDED_TIES)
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


def _rule_profile(rules, rule_wording, wording_extension, archived_group_scope, extended_semantics,
                  composed_wording=False):
    profiles = _EXTENDED_PROFILES if extended_semantics else _PROFILES
    profile = profiles.get(rules)
    if profile is not None or not rule_wording:
        return profile
    header = _RULE_HEADER.fullmatch(rules)
    if header is None:
        return None
    clauses = _normalize(header.groupdict(), wording_extension, archived_group_scope,
                         extended_semantics, composed_wording)
    return profiles.get(_RULES.format(**clauses))


def _normalize(clauses, wording_extension, archived_group_scope, extended_semantics, composed_wording):
    if (_FIFO_WORDING.fullmatch(clauses["tie"])
            or wording_extension and _FIFO_EXTENSION.fullmatch(clauses["tie"])):
        clauses["tie"] = _TIE_CLAUSES["fifo"]
    if _is_timestamp_end(clauses["phase"], wording_extension, archived_group_scope):
        clauses["phase"] = _PHASE_CLAUSES["timestamp"]
    if extended_semantics:
        phase = extended_expiry_phase(clauses["phase"])
        if phase is None and composed_wording:
            phase = composed_phase(clauses["phase"])
        if phase is not None:
            clauses["phase"] = _EXTENDED_PHASES[phase]
        order = extended_tie_order(clauses["tie"])
        if order is None and composed_wording:
            order = composed_order(clauses["tie"])
        if order is not None:
            clauses["tie"] = _EXTENDED_TIES[order]
    return clauses


def _prune_expired(pending, time, expires):
    expired_names = [name for name, (_, expiry) in pending.items() if expires(expiry, time)]
    for name in expired_names:
        del pending[name]
    return len(expired_names)


@dataclass(frozen=True)
class QueueEvent:
    time: int
    name: str | None = None
    priority: int | None = None
    expiry: int | None = None


def _parse_queue(question, fields):
    names = tuple(fields)
    if not isinstance(question, str) or len(question) > _MAX_QUESTION or len(names) != len(_FIELDS) or set(names) != _FIELDS:
        return None
    body, _, footer = question.rpartition("\n\n")
    match = _FOOTER.fullmatch(footer)
    if match is None or set(match["fields"].split(", ")) != _FIELDS:
        return None
    rules, marker, trace = body.partition(_TRACE_START)
    if not marker or not _RULE_HEADER.fullmatch(rules) or (trace and not trace.startswith("\n")):
        return None
    lines = trace.removeprefix("\n").removeprefix("\n").split("\n") if trace else []
    if len(lines) > _MAX_EVENTS:
        return None
    events = []
    for line in lines:
        match = _EVENT.fullmatch(line)
        if match is None:
            return None
        time, name = int(match["time"]), match["name"]
        event = QueueEvent(time, name, int(match["priority"]), int(match["expiry"])) if name else QueueEvent(time)
        events.append(event)
    return rules, tuple(events)


def queue_trace_events(question: str, fields) -> tuple[QueueEvent, ...] | None:
    """Read a bounded trace without assigning semantics to its rule slots."""
    parsed = _parse_queue(question, fields)
    return parsed[1] if parsed is not None else None


def queue_trace_size(question: str, fields) -> int | None:
    """Count a syntactically valid trace; semantic support is checked separately."""
    events = queue_trace_events(question, fields)
    return len(events) if events is not None else None


@dataclass(frozen=True)
class QueueInterpretation:
    """Keep unknown clauses distinct from the fixed priority and expiry boundary."""

    rules: str
    phase: str | None
    tie: str | None
    inclusive: bool
    events: tuple[QueueEvent, ...]

    @property
    def missing(self):
        return tuple(key for key in ("phase", "tie") if getattr(self, key) is None)

    def resolve(self, choices):
        """Only unresolved clauses may be supplied. Preserve token boundaries for auditing."""
        if not isinstance(choices, dict) or set(choices) != set(self.missing):
            return None
        phase = self.phase or choices["phase"]
        tie = self.tie or choices["tie"]
        if (not isinstance(phase, str) or not isinstance(tie, str)
                or phase not in _EXTENDED_PHASES or tie not in _EXTENDED_TIES):
            return None
        return _simulate(QueueRuleProfile(phase, tie, self.inclusive), self.events)


def queue_interpretation(question, fields, *, composed_wording=False):
    """Expose the two independently recognizable clauses for the research route."""
    parsed = _parse_queue(question, fields)
    if parsed is None:
        return None
    rules, events = parsed
    slots = _RULE_HEADER.fullmatch(rules).groupdict()
    if slots["expiry"] not in _EXPIRY_CLAUSES.values() or len(rules.splitlines()) != 8:
        return None
    normalized = _normalize(slots, True, False, True, composed_wording)
    phase = next((k for k, text in _EXTENDED_PHASES.items() if normalized["phase"] == text), None)
    tie = next((k for k, text in _EXTENDED_TIES.items() if normalized["tie"] == text), None)
    return QueueInterpretation(rules, phase, tie, slots["expiry"] == _EXPIRY_CLAUSES["inclusive"], events)


def derive_queue(question: str, fields, *, rule_variants=False, post_event_expiry=False,
                 insertion_order=False, timestamp_expiry=False, rule_wording=False,
                 wording_extension=False, archived_group_scope=False,
                 extended_semantics=False, composed_wording=False) -> QueueDerivation | None:
    """Identify the complete rule profile before interpreting a bounded inline trace."""
    parsed = _parse_queue(question, fields)
    if parsed is None:
        return None
    rules, events = parsed
    profile = _rule_profile(rules, rule_wording, wording_extension, archived_group_scope, extended_semantics,
                            composed_wording)
    if profile is None:
        return None
    if not rule_variants and (profile.expires_inclusively or profile.tie == "latest"):
        return None
    if profile.phase == "after" and not post_event_expiry:
        return None
    if profile.phase in ("start", "timestamp") and not timestamp_expiry:
        return None
    if profile.tie in ("fifo", "lifo") and not insertion_order:
        return None
    return _simulate(profile, events)[0]


def _simulate(profile, events):
    expires = le if profile.expires_inclusively else lt
    # Dict iteration keeps the current insertion order, including deletion and reinsertion.
    tie_winner = {"earliest": min, "latest": max, "fifo": itemgetter(0), "lifo": itemgetter(-1)}[profile.tie]
    pending = {}
    served = []
    expired = ignored = 0
    for time, group in groupby(events, key=lambda event: event.time):
        if profile.phase == "start":
            expired += _prune_expired(pending, time, expires)
        for event in group:
            if profile.phase == "before":
                expired += _prune_expired(pending, time, expires)

            name = event.name
            if name is None:
                if pending:
                    priority = min(priority for priority, _ in pending.values())
                    tied = [name for name, (rank, _) in pending.items() if rank == priority]
                    chosen = tie_winner(tied)
                    served.append(chosen)
                    del pending[chosen]
                else:
                    ignored += 1
            elif name in pending:
                ignored += 1
            else:
                pending[name] = (event.priority, event.expiry)
            if profile.phase == "after":
                expired += _prune_expired(pending, time, expires)
        if profile.phase == "timestamp":
            expired += _prune_expired(pending, time, expires)

    return QueueDerivation(profile.name, {
        "served": "".join(served), "successes": len(served), "expired": expired,
        "ignored": ignored, "pending": len(pending),
    }), tuple(served)


def derive_queue_answer(question: str, fields, *, rule_variants=False,
                        post_event_expiry=False, insertion_order=False,
                        timestamp_expiry=False, rule_wording=False,
                        wording_extension=False, archived_group_scope=False,
                        extended_semantics=False) -> dict[str, int | str] | None:
    """Derive the answer, using only the standard rules unless explicitly enabled."""
    result = derive_queue(question, fields, rule_variants=rule_variants, post_event_expiry=post_event_expiry,
                          insertion_order=insertion_order, timestamp_expiry=timestamp_expiry,
                          rule_wording=rule_wording, wording_extension=wording_extension,
                          archived_group_scope=archived_group_scope, extended_semantics=extended_semantics)
    return result.answer if result is not None else None


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate queue answer field")
    return fields


def queue_corrections(question: str, draft: str, *, extended_semantics=False) -> dict[str, int | str] | None:
    """Return independently derived replacements, or abstain on unrecognized input."""
    if (not isinstance(question, str) or not question.startswith("A fictional queue starts empty.")
            or not isinstance(draft, str) or len(draft) > _MAX_QUESTION):
        return None
    try:
        original = json.loads(draft, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return None
    if not isinstance(original, dict) or original.keys() != _FIELDS:
        return None
    expected = derive_queue_answer(question, original.keys(), rule_variants=True, post_event_expiry=True,
                                   insertion_order=True, timestamp_expiry=True, rule_wording=True,
                                   wording_extension=True, extended_semantics=extended_semantics)
    if expected is None or any(type(original[key]) is not type(value) for key, value in expected.items()):
        return None
    return {key: value for key, value in expected.items() if original[key] != value}
