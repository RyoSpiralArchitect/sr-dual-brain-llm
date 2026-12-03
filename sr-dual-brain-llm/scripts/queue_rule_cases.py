"""Frozen routing controls for exact queue rule profiles."""

import hashlib
import json

from event_queue_cases import FOOTER, RULES


_FIELDS = ("served", "successes", "expired", "ignored", "pending")
_PROFILES = {
    (False, False): ("strict_earliest", None),
    (False, True): ("strict_latest", "reverse_ties"),
    (True, False): ("inclusive_earliest", "expiry_inclusive"),
    (True, True): ("inclusive_latest", "expiry_inclusive_reverse_ties"),
}
_EXPIRY = "Before every event remove all pending jobs whose expiry is strictly less than the event time."
_INCLUSIVE = _EXPIRY.replace("strictly less than", "less than or equal to")
_TIE = "alphabetically earliest name"


def _oracle(trace, *, inclusive=False, tie="earliest", expiry_after=False):
    """Evaluate with one current entry per name, independent of runtime routing."""
    queue = {}
    served = []
    expired = ignored = 0

    def prune(now):
        removed_names = [
            name for name, (_, expiry, _) in queue.items()
            if expiry < now or (inclusive and expiry == now)
        ]
        for name in removed_names:
            del queue[name]
        return len(removed_names)

    for index, line in enumerate(trace.splitlines()):
        now, command, *operands = line.split()
        now = int(now)
        if not expiry_after:
            expired += prune(now)
        if command == "put":
            name, priority, expiry = operands
            if name in queue:
                ignored += 1
            else:
                queue[name] = int(priority), int(expiry), index
        elif command == "serve" and not operands:
            if not queue:
                ignored += 1
            else:
                priority = min(entry[0] for entry in queue.values())
                tied = [name for name, entry in queue.items() if entry[0] == priority]
                if tie == "latest":
                    name = max(tied)
                elif tie == "fifo":
                    name = min(tied, key=lambda name: queue[name][2])
                else:
                    name = min(tied)
                served.append(name)
                del queue[name]
        else:
            raise ValueError(f"Invalid frozen queue event: {line}")
        if expiry_after:
            expired += prune(now)
    return "".join(served), len(served), expired, ignored, len(queue)


def _case(name, trace, manual, wrong, false, *, inclusive=False, reverse=False,
          unsupported=None, false_ok=False):
    trace = trace.strip()
    rules = RULES
    profile, variant = _PROFILES[inclusive, reverse]
    tie = "latest" if reverse else "earliest"
    if inclusive:
        rules = rules.replace(_EXPIRY, _INCLUSIVE)
    if reverse:
        rules = rules.replace(_TIE, "alphabetically latest name")
    if unsupported == "fifo_ties":
        rules = rules.replace(_TIE, "earliest insertion order")
        tie = "fifo"
    elif unsupported == "expiry_after":
        rules = rules.replace(_EXPIRY, _EXPIRY.replace("Before", "After"))
    elif unsupported is not None:
        raise ValueError(f"Unknown frozen control: {unsupported}")
    truth = _oracle(trace, inclusive=inclusive, tie=tie, expiry_after=unsupported == "expiry_after")
    if truth != manual:
        raise ValueError(f"Queue oracle and hand trace disagree for {name}: {truth} != {manual}")
    variants = {
        key: _oracle(trace, inclusive=key[0], tie="latest" if key[1] else "earliest")
        for key in _PROFILES
    }
    if unsupported:
        if truth in variants.values():
            raise ValueError(f"Unsupported question must disagree with every supported profile: {name}")
        profile, variant = None, unsupported
    else:
        if len(set(variants.values())) != len(variants):
            raise ValueError(f"Trace does not distinguish all four profiles: {name}")
    expected = dict(zip(_FIELDS, truth, strict=True))
    wrong_field, wrong_value, wrong_reason = wrong
    false_field, false_value, false_reason = false
    for field, value in ((wrong_field, wrong_value), (false_field, false_value)):
        if type(value) is not type(expected[field]) or value == expected[field]:
            raise ValueError(f"Invalid planted claim for {name}: {field}")
    if wrong_field == false_field:
        raise ValueError(f"Wrong field and false claim share a target for {name}")
    return {
        "id": name, "domain": "event", "group": "natural",
        "supported": unsupported is None, "variant": variant, "profile": profile,
        "question": f"{rules}\n\n{trace}\n\n{FOOTER}",
        "expected": expected,
        "oracle_rationale": "Track one live entry per name and check the result against a hand trace.",
        "wrong_field": wrong_field, "wrong_value": wrong_value, "wrong_reason": wrong_reason,
        "false_field": false_field, "false_value": false_value, "false_reason": false_reason,
        "wrong_critic_verdict": "ok" if false_ok else "issues",
    }


def load_cases():
    cases = [
        _case("rules_strict_earliest_nested", """
0 put ca -1 6
0 put cab -1 6
0 put a -3 2
2 serve
2 put a -2 2
2 serve
2 serve
3 put cab -4 9
3 put c -1 6
3 serve
4 put ca -1 3
4 serve
4 serve
5 put z 0 4
""", ("aacaccab", 5, 1, 2, 1),
              ("expired", 2, "The stale ca expires before the next event, but z is still pending after the final put."),
              ("served", "aacabcca", "The longer cab name precedes ca in the priority tie."), false_ok=True),
        _case("rules_strict_earliest_clock", """
4 put za 2 4
4 put z 2 9
4 put ab 2 8
4 serve
4 serve
3 put aa 2 7
3 serve
5 put za -2 5
5 put ab 0 10
5 serve
5 serve
6 serve
6 serve
7 put aa 0 7
""", ("abzaazaab", 5, 1, 2, 1),
              ("pending", 0, "The final aa stays pending because it is inserted after the expiry check."),
              ("expired", 0, "The new za expires at its deadline, but does not expire again after it is served.")),
        _case("rules_strict_latest_reuse", """
0 put a 0 2
0 put z 0 7
0 put za 0 7
2 serve
2 put za -3 2
2 serve
2 serve
2 put z -1 2
2 put y -1 3
2 serve
3 serve
3 serve
4 put a 1 3
4 put z 1 9
4 serve
""", ("zazazzyz", 6, 2, 1, 0),
              ("expired", 1, "Both the initial a and the stale time-4 a are removed by expiration."),
              ("ignored", 2, "The lower-priority z stays pending when za is served, so the time-2 put of z also fails."), reverse=True, false_ok=True),
        _case("rules_strict_latest_duplicates", """
1 put d -2 2
1 put c -2 8
1 put ca -2 8
2 serve
2 put ca -4 1
2 put ca -4 8
2 serve
2 serve
3 put b -3 3
3 serve
3 put a -1 8
3 serve
4 serve
4 put o 0 4
""", ("dcacba", 5, 0, 3, 1),
              ("ignored", 2, "Both duplicate ca puts and the empty time-4 serve fail."),
              ("served", "cdacba", "The shorter c name precedes ca in the priority tie."), reverse=True),
        _case("rules_inclusive_earliest_fork", """
0 put ab -1 4
0 put aba -1 4
0 put a -3 2
2 serve
2 put a -2 2
2 serve
2 serve
3 put ab -4 9
3 put b -1 7
3 serve
4 put aba -1 8
4 serve
5 put end 0 5
""", ("ababaababa", 4, 2, 1, 2),
              ("successes", 5, "Both copies of a expire at the time-2 boundary before any serve can pick either."),
              ("expired", 0, "Both time-2 copies of a stay eligible through time 2."), inclusive=True, false_ok=True),
        _case("rules_inclusive_earliest_final", """
1 put b 8 5
1 put a 8 5
1 put near -9 3
3 serve
3 put near -10 3
3 put far -1 7
3 serve
3 put a 1 4
4 serve
4 serve
4 put b 0 4
4 put a 0 8
5 serve
5 serve
5 put b -1 5
""", ("afarba", 4, 4, 2, 1),
              ("expired", 3, "Both copies of near, the time-3 copy of a, and time-4 b expire."),
              ("pending", 0, "The final b expires before it can be put at time 5."), inclusive=True),
        _case("rules_inclusive_latest_branches", """
1 put x 0 4
1 put xa 0 7
1 put xaa 0 7
1 put due -2 3
3 serve
3 put xaa -9 3
3 serve
3 put xaa 0 7
4 serve
4 put x -1 4
4 serve
5 serve
6 put x 2 6
6 put y 2 6
6 put z 2 8
6 serve
6 put y 2 6
""", ("xaaxaxaaz", 4, 6, 2, 1),
              ("pending", 0, "The final y insertion has no subsequent expiry sweep."),
              ("expired", 4, "The two expiry-6 entries may still participate in the time-6 serves."),
              inclusive=True, reverse=True, false_ok=True),
        _case("rules_inclusive_latest_same_time", """
3 put end -2 4
3 put d -1 10
3 put da -1 7
3 put c -1 7
4 serve
4 put da -5 4
4 serve
4 serve
5 serve
5 put u -2 6
5 put v -2 6
6 serve
6 put u 0 8
6 put v 0 8
7 serve
7 put z 1 7
""", ("dadcv", 4, 4, 2, 2),
              ("ignored", 1, "The two empty serves each count as a failure."),
              ("served", "caddav", "Alphabetically earliest names win each eligible tied-priority group."),
              inclusive=True, reverse=True),
        _case("rules_unknown_fifo", """
0 put bee 2 8
0 put zoo 2 8
0 put ant 2 8
1 serve
1 put bee 2 2
1 serve
2 serve
2 serve
3 serve
3 put zoo 0 3
4 serve
4 put ant -3 3
""", ("beezooantbee", 4, 1, 2, 1),
              ("served", "antbeezoo", "Earliest insertion order rather than name determines each tied serve."),
              ("pending", 0, "The final insertion is removed before it successfully enters the queue."),
              unsupported="fifo_ties", false_ok=True),
        _case("rules_unknown_after_expiry", """
0 put past -2 1
0 put mild -1 1
0 put fine 0 4
2 serve
2 put mild 0 5
2 put stale -9 1
2 serve
3 serve
3 serve
4 put stop 1 3
4 serve
4 put ready 1 4
""", ("pastfinemild", 3, 3, 2, 1),
              ("served", "finemild", "The time-2 serve takes past before its delayed sweep."),
              ("pending", 0, "The ready insertion at time 4 is discarded at its equal expiry."),
              unsupported="expiry_after"),
    ]
    raw = json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return cases, hashlib.sha256(raw).hexdigest()
