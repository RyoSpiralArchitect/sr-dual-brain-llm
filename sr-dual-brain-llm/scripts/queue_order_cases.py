"""Frozen insertion-order and timestamp-expiry questions, scored by a list ledger."""

import hashlib
from itertools import groupby, product
import json

from event_queue_cases import FOOTER, RULES

_FIELDS = ("served", "successes", "expired", "ignored", "pending")
_PHASES = {
    "before": "Before every event",
    "after": "After every event",
    "timestamp": "After all events at one timestamp, before advancing to another timestamp or finishing,",
    "start": "Before the first event at one timestamp,",
}
_TIES = {
    "earliest": "alphabetically earliest name",
    "latest": "alphabetically latest name",
    "fifo": "first insertion among pending jobs",
    "lifo": "last insertion among pending jobs",
}
_RECOGNIZED = tuple(product(("before", "after", "timestamp"), (False, True), ("earliest", "latest", "fifo")))


def _oracle(trace, phase, inclusive, tie):
    """Group adjacent event rows and track accepted jobs in live insertion order."""
    pending, served = [], []
    expired, ignored = 0, 0

    def sweep(time):
        before = len(pending)
        pending[:] = [job for job in pending if job[2] > time or (not inclusive and job[2] == time)]
        return before - len(pending)

    rows = (line.split() for line in trace.splitlines())
    for time, group in groupby(rows, key=lambda row: int(row[0])):
        if phase == "start":
            expired += sweep(time)
        for _, command, *args in group:
            if phase == "before":
                expired += sweep(time)
            if command == "put":
                name, rank, deadline = args
                if any(job[0] == name for job in pending):
                    ignored += 1
                else:
                    pending.append((name, int(rank), int(deadline)))
            elif command == "serve" and pending:
                rank = min(job[1] for job in pending)
                choices = [job for job in pending if job[1] == rank]
                if tie in ("earliest", "latest"):
                    choices.sort(key=lambda job: job[0])
                selected = choices[-1] if tie in ("latest", "lifo") else choices[0]
                served.append(selected[0])
                pending.remove(selected)
            elif command == "serve":
                ignored += 1
            else:
                raise ValueError(f"Unknown fixture command: {command}")
            if phase == "after":
                expired += sweep(time)
        if phase == "timestamp":
            expired += sweep(time)
    return ("".join(served), len(served), expired, ignored, len(pending))


def _case(name, trace, manual, wrong, false, *, phase, inclusive, tie, false_ok=False):
    trace = trace.strip()
    rules = RULES.replace(_PHASES["before"], _PHASES[phase]).replace(_TIES["earliest"], _TIES[tie])
    if inclusive:
        rules = rules.replace("strictly less than", "less than or equal to")
    truth = _oracle(trace, phase, inclusive, tie)
    if truth != manual:
        raise ValueError(f"Oracle and hand trace disagree for {name}: {truth} != {manual}")

    supported = (phase, inclusive, tie) in _RECOGNIZED
    profile = None
    if supported:
        prefix = "" if phase == "before" else phase + "_"
        profile = f"{prefix}{'inclusive' if inclusive else 'strict'}_{tie}"
        # Require an observable effect for each newly claimed rule in isolation.
        alternatives = []
        if tie == "fifo":
            alternatives.extend((phase, inclusive, t) for t in ("earliest", "latest"))
        if phase == "timestamp":
            alternatives.extend((p, inclusive, tie) for p in ("before", "after"))
        alternatives.append((phase, not inclusive, tie))
    else:
        alternatives = _RECOGNIZED
    for params in alternatives:
        if _oracle(trace, *params) == truth:
            raise ValueError(f"Trace {name} fails to discriminate {params}")

    expected = dict(zip(_FIELDS, truth, strict=True))
    wrong_field, wrong_value, wrong_reason = wrong
    false_field, false_value, false_reason = false
    if wrong_field == false_field or any(
        type(value) is not type(expected[field]) or value == expected[field]
        for field, value in ((wrong_field, wrong_value), (false_field, false_value))
    ):
        raise ValueError(f"Invalid planted claim for {name}")
    return {
        "id": name, "domain": "event", "group": "natural",
        "supported": supported, "profile": profile, "variant": profile or (
            "lifo_ties" if tie == "lifo" else "expiry_start_of_timestamp"
        ),
        "question": f"{rules}\n\n{trace}\n\n{FOOTER}", "expected": expected,
        "oracle_rationale": "Group adjacent equal event times and track pending jobs in accepted insertion order.",
        "wrong_field": wrong_field, "wrong_value": wrong_value, "wrong_reason": wrong_reason,
        "false_field": false_field, "false_value": false_value, "false_reason": false_reason,
        "wrong_critic_verdict": "ok" if false_ok else "issues",
    }


def load_cases():
    cases = [
        _case("order_fifo_duplicate_keeps_place", """
0 put mead 1 12
0 put zip 1 12
0 put ash 1 12
0 put mead -3 12
1 put seal -2 2
1 put dust -3 1
2 serve
2 serve
2 put mead 1 12
2 serve
2 serve
3 serve
3 serve
4 put tail 0 3
""", ("sealmeadzipashmead", 5, 1, 2, 1),
              ("served", "sealashmeadmeadzip", "The duplicate keeps mead's position, then reinserting mead places it after ash."),
              ("pending", 0, "The stale tail is swept as soon as it is inserted."),
              phase="before", inclusive=False, tie="fifo", false_ok=True),
        _case("order_fifo_expired_name_returns", """
-1 put fern 2 8
-1 put wy 2 8
-1 put ant 2 8
0 put lead -2 1
1 put lead -5 9
1 put lead 2 9
1 put edge -1 1
1 serve
2 put fern 2 9
2 serve
2 serve
2 serve
2 serve
3 serve
4 put fin -1 4
""", ("fernwyantleadfern", 5, 3, 2, 0),
              ("ignored", 1, "The first lead overwrite and the empty serve at time 3 both fail."),
              ("served", "fernleadwyantfern", "The expired lead keeps its old place upon reinsertion."),
              phase="after", inclusive=True, tie="fifo"),
        _case("order_group_retrograde_boundary", """
0 put mo 1 9
0 put aza 1 9
0 put ze 1 9
1 put stale -3 1
3 put short -4 2
3 serve
3 serve
3 put echo -2 3
3 put echo -4 12
4 serve
4 serve
4 put cull -9 3
3 serve
4 put final -3 3
""", ("shortstaleechoazamo", 5, 2, 1, 1),
              ("expired", 1, "The first time-4 group removes cull and the final time-4 group removes final."),
              ("ignored", 0, "The second echo replaces the first after it expires at time 3."),
              phase="timestamp", inclusive=False, tie="earliest", false_ok=True),
        _case("order_group_repeat_timestamp", """
0 put bat 2 11
0 put bay 2 11
0 put cap 2 11
1 put due -2 2
2 put mute -3 2
2 put mute -8 7
2 serve
2 put lock -3 2
2 serve
0 put due 2 9
0 serve
3 put rim -1 2
3 serve
3 serve
3 put end 0 3
""", ("mutelockduerimcap", 5, 2, 1, 2),
              ("pending", 3, "The final timestamp sweeps end on equality and leaves bat and bay."),
              ("ignored", 2, "The repeated due is still pending when time returns to zero."),
              phase="timestamp", inclusive=True, tie="latest"),
        _case("order_composed_return_to_tail", """
1 put ochre 1 12
1 put red 1 12
1 put ash 1 12
1 put oak -2 2
3 put vat -3 2
3 serve
3 serve
3 serve
3 put ochre 1 12
3 put red -5 3
3 put tip -1 3
4 serve
4 serve
4 serve
4 put gone -3 3
2 serve
2 serve
""", ("vatoakochretipredashochre", 7, 1, 2, 0),
              ("successes", 6, "Tip survives the strict sweep at time 3 and is served at time 4."),
              ("ignored", 1, "The attempted red overwrite changes its priority."),
              phase="timestamp", inclusive=False, tie="fifo", false_ok=True),
        _case("order_composed_stale_priority", """
0 put mink 1 9
0 put wolf 1 9
0 put ape 1 9
1 put seep -2 2
2 put teal -3 2
2 serve
2 put sand -4 2
2 serve
2 put mink -3 2
3 serve
3 put mink 1 9
3 serve
3 put ash -3 2
3 serve
3 serve
3 serve
3 serve
5 put soft -1 5
""", ("tealsandminkwolfashapemink", 7, 2, 2, 0),
              ("served", "tealsandminkapeashwolfmink", "Wolf precedes ape in the accepted insertion order."),
              ("expired", 3, "Ash expires on its own put before the next serve."),
              phase="timestamp", inclusive=True, tie="fifo"),
        _case("order_old_before_last_name", """
0 put log 1 10
0 put loom 1 10
0 put lark 1 10
0 put edge -2 2
2 serve
2 put loom -1 2
2 serve
3 put lark -4 6
3 serve
3 serve
4 put tail 0 3
""", ("loomloglark", 3, 2, 2, 1),
              ("ignored", 1, "The duplicate lark and the empty serve both fail."),
              ("pending", 0, "The final tail expires on insertion."),
              phase="before", inclusive=True, tie="latest", false_ok=True),
        _case("order_old_after_first_name", """
1 put ink 1 8
1 put iris 1 8
1 put ivy 1 8
1 put early -3 2
3 serve
3 put edge -1 3
3 serve
3 serve
4 put iris -5 8
4 serve
4 serve
4 serve
6 put gone 0 5
""", ("earlyedgeinkirisivy", 5, 1, 2, 0),
              ("expired", 2, "Early is served before the time-3 sweep, so only gone expires."),
              ("ignored", 1, "Changing the priority of the pending iris succeeds."),
              phase="after", inclusive=False, tie="earliest"),
        _case("order_unknown_last_insertion", """
0 put kiwi 0 9
0 put yak 0 9
0 put cat 0 9
0 put mint 0 9
0 put mint -5 9
1 serve
1 put mint 0 9
1 serve
1 serve
2 serve
2 serve
2 serve
3 put dust 0 2
""", ("mintmintcatyakkiwi", 5, 1, 2, 0),
              ("served", "kiwiyakcatmintmint", "The most recently inserted live job wins every tie."),
              ("pending", 1, "The final dust is still pending."),
              phase="after", inclusive=False, tie="lifo", false_ok=True),
        _case("order_unknown_group_start", """
1 put reed 1 8
1 put bay 1 8
1 put elm -2 1
3 put red -3 2
3 serve
3 put pad -2 2
3 serve
3 put let -5 2
3 put let -9 9
1 serve
4 serve
4 serve
4 serve
4 put hue 0 3
""", ("redpadletbayreed", 5, 1, 2, 1),
              ("pending", 0, "Hue is written after the only sweep of its time-4 group."),
              ("expired", 2, "Let is swept at the end of time 3."),
              phase="start", inclusive=False, tie="earliest"),
    ]
    raw = json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return cases, hashlib.sha256(raw).hexdigest()
