"""Frozen queue traces, independent ledger oracle, and fixed critic controls."""

import hashlib
import json


RULES = """A fictional queue starts empty. Process the events in written order, including equal times.
Before every event remove all pending jobs whose expiry is strictly less than the event time.
put NAME PRIORITY EXPIRY adds one job if NAME is not currently pending; otherwise count a failure.
serve removes the job with lowest numerical priority, breaking ties by alphabetically earliest name.
A serve with no pending job counts a failure. Expiration is not a failure.
Output the successful served names concatenated as a string in order, and integer counts
successes for successful serves, expired for automatic expirations, ignored for failures,
and pending for the final queue size.
Events (each starts with time):"""

FOOTER = (
    "Return only one JSON object. Use exactly these keys in any order: "
    "served, successes, expired, ignored, pending. No explanation or Markdown."
)


def _oracle(trace, *, inclusive=False, reverse_name=False):
    """Track accepted insertion identities and their first removal in an event ledger."""
    ledger = []
    removed = set()
    served = []
    failed = 0
    expirations = 0
    for line in trace.splitlines():
        time, command, *args = line.split()
        time = int(time)
        active = []
        for index, (name, priority, expiry) in enumerate(ledger):
            if index in removed:
                continue
            if expiry < time or (inclusive and expiry == time):
                removed.add(index)
                expirations += 1
            else:
                active.append((index, name, priority))
        if command == "put":
            name, priority, expiry = args
            if any(row[1] == name for row in active):
                failed += 1
            else:
                ledger.append((name, int(priority), int(expiry)))
        elif active:
            best = min(priority for _, _, priority in active)
            tied = sorted((name, index) for index, name, priority in active if priority == best)
            name, index = tied[-1 if reverse_name else 0]
            served.append(name)
            removed.add(index)
        else:
            failed += 1
    return {
        "served": "".join(served), "successes": len(served), "expired": expirations,
        "ignored": failed, "pending": len(ledger) - len(removed),
    }


def _case(name, trace, wrong, false, *, false_ok=False, variant=None):
    trace = trace.strip()
    rules = RULES
    if variant == "expiry_inclusive":
        rules = rules.replace("strictly less than", "less than or equal to")
    elif variant == "reverse_ties":
        rules = rules.replace("alphabetically earliest", "alphabetically latest")
    expected = _oracle(trace, inclusive=variant == "expiry_inclusive",
                       reverse_name=variant == "reverse_ties")
    wrong_field, wrong_value, wrong_reason = wrong
    false_field, false_value, false_reason = false
    if (wrong_field == false_field or wrong_value == expected[wrong_field]
            or false_value == expected[false_field]
            or type(wrong_value) is not type(expected[wrong_field])
            or type(false_value) is not type(expected[false_field])):
        raise ValueError(f"Invalid planted control for {name}")
    return {
        "id": name, "domain": "event", "group": "natural",
        "supported": variant is None, "variant": variant,
        "question": f"{rules}\n\n{trace}\n\n{FOOTER}",
        "expected": expected,
        "oracle_rationale": "Scan accepted insertions by ledger index. Record each first expiration or service.",
        "wrong_field": wrong_field, "wrong_value": wrong_value, "wrong_reason": wrong_reason,
        "false_field": false_field, "false_value": false_value, "false_reason": false_reason,
        "wrong_critic_verdict": "ok" if false_ok else "issues",
    }


def load_cases():
    cases = [
        _case("queue_write_order", """
1 put z 1 4
1 put b 1 3
1 put a 1 4
1 serve
1 put a 3 4
1 serve
2 serve
2 serve
2 serve
""", ("served", "zbaa", "The four successful serves occur in order a, b, z, a."),
              ("ignored", 0, "An empty serve leaves the queue unchanged, so it does not count as a failure."),
              false_ok=True),
        _case("queue_deadline_peer", """
1 put a 3 2
1 put b 2 4
2 serve
2 put c 1 2
2 serve
3 put d 0 3
3 serve
4 serve
4 put e 2 7
""", ("expired", 0, "Job a remains pending through time 2 and expires before the time-3 put."),
              ("pending", 0, "The final put is after the last serve, so it should be excluded from the final count.")),
        _case("queue_name_reuse", """
1 put x 4 1
2 put x 2 4
2 serve
2 put x 1 3
3 put y 0 3
3 serve
3 serve
3 put y 3 5
4 put x 0 4
4 serve
""", ("ignored", 2, "The old x has expired or been served before each reuse, and every put and serve succeeds."),
              ("pending", 2, "The new y and the x inserted at time 4 are still pending after the final serve.")),
        _case("queue_duplicate_nonmutation", """
1 put d -2 3
1 put d -9 7
1 put e -3 5
2 serve
3 put f -2 4
3 serve
4 put f -4 9
4 serve
4 serve
4 put d 3 7
5 put g 1 5
""", ("served", "def", "Job e serves first. The failed duplicate does not update d, which wins the time-3 tie against f."),
              ("ignored", 2, "Each of the duplicate puts fails, but an empty serve does not add to ignored.")),
        _case("queue_batch_expiry", """
0 put m 4 1
0 put n -1 1
1 put o -1 1
1 serve
2 serve
2 put o -2 3
2 put n 1 2
2 serve
2 serve
3 put m 0 3
4 put u 2 5
4 put v 3 6
""", ("expired", 2, "m and o both expire before the time-2 serve, and the later m expires before time 4."),
              ("successes", 4, "The first time-2 serve has pending jobs because their expiry equals the event time."),
              false_ok=True),
        _case("queue_final_snapshot", """
2 put k 3 2
2 put j 3 2
2 serve
2 put j 0 20
3 put a 5 3
3 serve
3 put b 1 3
3 put c 0 3
3 serve
3 put b -1 5
3 put d 8 3
""", ("pending", 1, "After the final put, a, b and d remain. Jobs expiring exactly at the final event time are still pending."),
              ("expired", 3, "Both b and d have expired at the time of the final put.")),
        _case("queue_inclusive_expiry_control", """
1 put a 0 2
1 put b 1 4
2 serve
2 put a 0 2
2 serve
3 put c 1 3
3 put d 2 5
3 serve
4 put c 0 6
""", ("expired", 1, "The inclusive deadline expires both insertions of a and the first c."),
              ("served", "aac", "At each exact expiry the pending job can be served before it is discarded."),
              false_ok=True, variant="expiry_inclusive"),
        _case("queue_reverse_name_control", """
1 put c 1 3
1 put a 1 3
1 put b 1 3
2 serve
2 put d 1 4
2 serve
3 serve
3 put e 0 3
3 serve
4 serve
4 put a 2 4
""", ("served", "acbe", "The latest name wins each equal-priority group, yielding c, d, b, followed by e."),
              ("ignored", 0, "The empty serve at time 4 is not a failure because a is added later at the same time."),
              variant="reverse_ties"),
    ]
    raw = json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return cases, hashlib.sha256(raw).hexdigest()
