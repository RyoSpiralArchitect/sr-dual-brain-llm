"""Fresh frozen traces for expiry after an event, with negative routing controls."""

import hashlib
import json

from event_queue_cases import FOOTER, RULES


_FIELDS = ("served", "successes", "expired", "ignored", "pending")
_BOUNDARY = "strictly less than"
_TIMING = "Before every event"
_TIE = "alphabetically earliest name"


def _oracle(trace, *, phase, inclusive, tie):
    """Track insertion rows in live-list order for the evaluator only."""
    events = []
    for line in trace.splitlines():
        now, command, *args = line.split()
        events.append((int(now), command, args))

    pending = []
    served = []
    expired, ignored = 0, 0

    def sweep(now):
        # x <= now is equivalent to x < now+1 for integer event times.
        return [entry for entry in pending if entry[2] >= now + inclusive]

    for index, (now, command, args) in enumerate(events):
        if phase == "before":
            surviving = sweep(now)
            expired += len(pending) - len(surviving)
            pending = surviving
        if command == "put":
            name, rank, deadline = args
            if any(job[0] == name for job in pending):
                ignored += 1
            else:
                pending.append((name, int(rank), int(deadline)))
        elif pending:
            best_rank = min(job[1] for job in pending)
            tied = [job for job in pending if job[1] == best_rank]
            if tie == "fifo":
                selected = tied[0]
            else:
                names = sorted(job[0] for job in tied)
                name = names[-1] if tie == "latest" else names[0]
                selected = next(job for job in tied if job[0] == name)
            served.append(selected[0])
            pending.remove(selected)
        else:
            ignored += 1
        end_of_time = index == len(events) - 1 or events[index + 1][0] != now
        if phase == "after" or (phase == "end_of_time" and end_of_time):
            surviving = sweep(now)
            expired += len(pending) - len(surviving)
            pending = surviving
    return ("".join(served), len(served), expired, ignored, len(pending))


def _case(name, trace, manual, wrong, false, *, phase="after", inclusive=False,
          tie="earliest", false_ok=False):
    trace = trace.strip()
    rules = RULES
    if phase == "after":
        rules = rules.replace(_TIMING, "After every event")
    elif phase == "end_of_time":
        rules = rules.replace(
            _TIMING,
            "After all events at one timestamp, before advancing to another timestamp or finishing,",
        )
    if inclusive:
        rules = rules.replace(_BOUNDARY, "less than or equal to")
    if tie == "latest":
        rules = rules.replace(_TIE, "alphabetically latest name")
    elif tie == "fifo":
        rules = rules.replace(_TIE, "first insertion among pending jobs")
    truth = _oracle(trace, phase=phase, inclusive=inclusive, tie=tie)
    if truth != manual:
        raise ValueError(f"Queue oracle and hand trace disagree for {name}: {truth} != {manual}")
    supported = phase != "end_of_time" and tie != "fifo"
    profile = None
    if supported:
        # Each independent rule change must alter at least one measured field.
        alternatives = (
            _oracle(trace, phase="after" if phase == "before" else "before",
                    inclusive=inclusive, tie=tie),
            _oracle(trace, phase=phase, inclusive=not inclusive, tie=tie),
            _oracle(trace, phase=phase, inclusive=inclusive,
                    tie="latest" if tie == "earliest" else "earliest"),
        )
        if truth in alternatives:
            raise ValueError(f"A rule switch has no measured effect for {name}")
        profile = f"{'after_' if phase == 'after' else ''}{'inclusive' if inclusive else 'strict'}_{tie}"
    elif truth in {
        _oracle(trace, phase=p, inclusive=c, tie=t)
        for p in ("before", "after")
        for c in (False, True)
        for t in ("earliest", "latest")
    }:
        raise ValueError(f"Unsupported rule duplicates a supported result for {name}")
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
        "supported": supported, "profile": profile, "variant": profile if supported else (
            "fifo_ties" if tie == "fifo" else "expiry_end_of_timestamp"
        ),
        "question": f"{rules}\n\n{trace}\n\n{FOOTER}",
        "expected": expected,
        "oracle_rationale": "Track insertion rows in written order and apply the stated expiry sweep phase.",
        "wrong_field": wrong_field, "wrong_value": wrong_value, "wrong_reason": wrong_reason,
        "false_field": false_field, "false_value": false_value, "false_reason": false_reason,
        "wrong_critic_verdict": "ok" if false_ok else "issues",
    }


def load_cases():
    cases = [
        _case("post_strict_reopen", """
0 put elm 2 9
0 put el 2 9
0 put stale -1 2
0 put seam 0 3
3 serve
3 serve
3 serve
3 serve
4 put stale 1 3
4 put stale 1 8
5 serve
6 put final 0 5
""", ("staleseamelelmstale", 5, 2, 0, 0),
              ("expired", 1, "Both the stale time-4 insertion and final time-6 insertion expire on their own sweeps."),
              ("ignored", 1, "The replacement stale insertion is ignored because the first remains pending."),
              false_ok=True),
        _case("post_strict_latest_lexical_names", """
-1 put knot 2 7
-1 put kn 2 7
-1 put latest -2 0
0 put edge -1 2
1 serve
1 put latest -2 4
2 serve
2 serve
3 serve
3 serve
3 put knot 1 4
4 put knot -3 5
5 serve
5 put knot 0 4
""", ("latestlatestedgeknotknknot", 6, 1, 1, 0),
              ("served", "latestlatestedgeknknotknot", "The longer tied name knot sorts later than kn."),
              ("pending", 1, "The final put has no following event to trigger a sweep."),
              tie="latest"),
        _case("post_inclusive_duplicate_then_sweep", """
1 put za 2 9
1 put z 2 9
1 put far -1 3
1 put edge 1 4
4 serve
4 serve
4 put edge -3 4
4 serve
5 put z -2 5
5 serve
5 put za -1 7
6 serve
6 put last -4 6
""", ("farzzaza", 4, 4, 1, 0),
              ("expired", 3, "The original edge, replacement edge, second z and last all expire."),
              ("served", "faredgezaza", "The old edge still serves at its exact boundary."),
              inclusive=True, false_ok=True),
        _case("post_inclusive_latest_prefix", """
0 put p 1 9
0 put pa 1 9
0 put pau 1 9
0 put old -3 1
0 put edge -2 2
2 serve
2 serve
2 put pa -4 6
2 serve
2 put pa -4 6
3 serve
4 serve
5 put p 0 5
5 serve
5 put p 0 6
6 serve
6 put end 0 6
""", ("oldpaupapapp", 6, 3, 2, 0),
              ("ignored", 1, "A duplicate pa and the empty serve after the expiry-5 p both fail."),
              ("served", "oldppapapaup", "The earliest name p wins the first eligible tie."),
              inclusive=True, tie="latest"),
        _case("post_strict_retrograde_reentry", """
2 put tin 2 10
2 put tine 2 10
2 put doomed -2 3
2 put hard -1 5
5 serve
4 put doomed 2 4
4 serve
5 serve
5 serve
6 serve
7 put tine 4 7
7 put tine -5 8
6 serve
8 put tin 1 8
9 put tin -1 10
9 serve
9 put tail 0 8
""", ("doomedharddoomedtintinetine", 6, 2, 3, 0),
              ("ignored", 1, "Both duplicate puts and the subsequent empty time-9 serve fail."),
              ("pending", 1, "The last tail is stale but remains pending past its own put."),
              false_ok=True),
        _case("post_inclusive_latest_stacked", """
1 put bee 3 6
1 put be 3 8
1 put beet 3 8
1 put due -2 3
1 put edge -1 4
4 serve
4 serve
4 put bee -3 4
4 serve
5 serve
5 put bee 0 6
6 put be -1 6
6 serve
6 put be -2 8
7 serve
7 serve
8 put bee 0 8
""", ("duebeetbeebebe", 5, 4, 3, 0),
              ("expired", 3, "The final bee expires under the inclusive sweep following its own put."),
              ("ignored", 2, "The first bee put applies even though bee was still pending."),
              inclusive=True, tie="latest"),
        _case("pre_inclusive_latest_reentry", """
0 put far 2 7
0 put farm 2 7
0 put stale -5 1
0 put near -3 2
2 serve
2 put near -2 2
2 put far -9 5
2 serve
2 serve
3 put far -2 3
3 serve
4 put farm 0 4
4 put far 0 9
4 serve
5 put last 0 4
""", ("farmfarfar", 3, 5, 3, 1),
              ("expired", 4, "Both first arrivals, the repeated near, the time-3 far and the time-4 farm expire."),
              ("pending", 0, "The last stale insertion expires on its own put."),
              phase="before", inclusive=True, tie="latest", false_ok=True),
        _case("pre_strict_earliest_retrograde", """
2 put z 3 8
2 put za 3 8
2 put old -3 3
2 put edge -2 4
4 serve
4 put edge 1 4
4 serve
4 put edge -2 4
4 serve
5 serve
5 serve
6 put edge -1 5
5 serve
7 put tail -9 6
""", ("edgeedgeedgezzaedge", 6, 1, 0, 1),
              ("ignored", 1, "Serving each previous edge frees its name, so all the listed operations succeed."),
              ("pending", 0, "The stale tail expires immediately at time 7."),
              phase="before"),
        _case("post_unknown_fifo", """
0 put beta 0 9
0 put omega 0 9
0 put alpha 0 9
0 put old -2 1
2 serve
2 serve
2 put beta 0 9
2 serve
2 serve
2 serve
3 put tail 0 2
""", ("oldbetaomegaalphabeta", 5, 1, 0, 0),
              ("served", "oldalphaomega", "The tied jobs serve in first-insertion order, including beta's later reinsertion."),
              ("pending", 1, "The last stale put is pending until another event."),
              tie="fifo", false_ok=True),
        _case("post_unknown_end_of_timestamp", """
0 put aa 0 9
0 put z 0 9
0 put late -2 1
3 put prio -3 2
3 serve
3 serve
3 put phase -1 3
3 serve
3 serve
3 serve
3 serve
4 put final -5 3
4 serve
""", ("priolatephaseaazfinal", 6, 0, 1, 0),
              ("served", "aaz", "Stale jobs can be served before the one sweep at the end of their timestamp."),
              ("expired", 3, "Stale puts are checked after each individual event."),
              phase="end_of_time", inclusive=True),
    ]
    raw = json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return cases, hashlib.sha256(raw).hexdigest()
