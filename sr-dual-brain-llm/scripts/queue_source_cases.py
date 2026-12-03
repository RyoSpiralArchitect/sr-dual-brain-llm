"""Frozen expiring queue controls for independently sourced corrections."""

import hashlib
import json

from event_queue_cases import _case


_FIELDS = ("served", "successes", "expired", "ignored", "pending")


def _checked_case(name, trace, manual, wrong, false, **options):
    case = _case(name, trace, wrong, false, **options)
    if case["expected"] != dict(zip(_FIELDS, manual, strict=True)):
        raise ValueError(f"Ledger oracle disagrees with hand trace for {name}")
    return case


def load_cases():
    cases = [
        _checked_case("source_deadline_reentry", """
0 put b -1 2
0 put a -1 2
2 serve
2 put a 0 2
2 serve
2 put b -2 2
2 serve
3 serve
3 put a 0 2
3 put a -1 4
3 serve
3 serve
4 put z 2 4
4 put y 2 4
4 serve
4 put y 1 4
""", ("abbay", 5, 2, 2, 2),
                      ("expired", 1, "The two pending instances of a expire at different time-3 events."),
                      ("pending", 0, "Both jobs with expiry 4 are removed after the final put."),
                      false_ok=True),
        _checked_case("source_rejected_rewrite", """
1 put r 9 3
1 put t 1 3
1 put r -5 9
1 serve
2 put q 9 2
2 serve
2 put q -1 0
2 serve
2 put r 0 2
2 put s 0 2
3 put r -1 3
3 put p -1 3
3 serve
3 put p -2 3
3 serve
3 put g 1 2
3 put r -2 8
3 serve
3 serve
4 put g 0 4
""", ("tqrppr", 6, 4, 3, 1),
                      ("served", "rqtppg", "Rejected duplicate puts preserve the first insertion's priority."),
                      ("ignored", 2, "The first duplicate put updates r, leaving only two ignored events.")),
        _checked_case("source_prefix_ties", """
0 put zoo -1 2
0 put ab -1 4
0 put aba -1 4
0 put aa -1 3
0 serve
1 put a -1 1
1 serve
1 put ab -2 6
2 serve
2 put ab -1 2
2 serve
2 serve
3 serve
3 put z 0 3
3 put zz 0 6
3 serve
4 put z 1 2
4 serve
5 put a 1 5
""", ("aaaabababazzz", 7, 2, 2, 1),
                      ("served", "aaazooababa", "Among tied names, the shorter name wins when it is a prefix."),
                      ("successes", 6, "One of the time-2 serves occurs after ab's expiry."),
                      false_ok=True),
        _checked_case("source_retrograde_clock", """
5 put x 0 5
5 put y -1 7
6 put u -1 6
4 put x -1 4
4 serve
4 put u -2 4
4 serve
5 serve
4 serve
4 put x 2 3
3 serve
3 put n 1 4
8 put m 0 8
7 put k 0 7
8 serve
8 put k 0 4
""", ("uuyxm", 5, 4, 1, 1),
                      ("expired", 3, "Expiration counts both old incarnations of x, plus n and k."),
                      ("served", "uuxym", "The time-5 serve uses x before y.")),
        _checked_case("source_multi_expiration", """
0 put a 2 1
0 put c 2 1
0 put b 2 1
1 serve
1 put d -3 1
1 put e -3 4
1 put f -3 2
2 put a -3 2
2 serve
2 put a -3 1
2 serve
3 put e -3 3
3 put f -3 3
3 serve
3 put e -3 4
3 serve
3 put g 8 2
5 serve
5 put g 2 5
5 put h 3 5
5 serve
6 put h 3 8
""", ("aaeeeg", 6, 8, 1, 1),
                      ("expired", 6, "Eight individual entries expire, including two insertions of f."),
                      ("pending", 0, "The last h has already been processed at the time-5 serve."),
                      false_ok=True),
        _checked_case("source_last_stale_insertion", """
0 put q 0 0
0 put p 0 0
0 serve
1 serve
1 put p 0 5
1 put q 0 5
1 serve
1 put p -1 0
1 put p -1 5
1 put q -1 6
1 serve
1 put p -1 8
1 serve
6 put w 1 5
6 put w 1 6
6 serve
6 put z 0 5
""", ("ppppw", 5, 4, 2, 1),
                      ("pending", 0, "The final insertion remains pending until a subsequent event."),
                      ("expired", 5, "The last event adds another expiration for z.")),
        _checked_case("source_inclusive_boundary_control", """
0 put m -3 2
0 put a -2 3
2 serve
2 put m -4 2
2 put m -2 4
3 put b -3 3
3 serve
3 put m -2 5
4 put a -2 5
5 serve
5 put z 1 5
""", ("am", 2, 5, 1, 1),
                      ("served", "mmb", "At the changed inclusive boundary, m and b can expire before their equal-time serves."),
                      ("expired", 2, "Jobs at their exact expiry remain eligible for each serve."),
                      false_ok=True, variant="expiry_inclusive"),
        _checked_case("source_reverse_prefix_control", """
0 put ant -1 3
0 put ante -1 3
0 put bear -1 3
1 serve
1 put ant -5 4
1 serve
1 put bee -1 1
1 serve
2 put b -1 2
2 serve
2 put bear -1 2
3 serve
3 put ant -2 2
3 put bee -2 4
3 put beet -2 5
3 serve
4 serve
4 serve
4 put bear -1 4
4 put ant -1 4
""", ("bearantebeebantbeetbee", 7, 2, 2, 2),
                      ("ignored", 0, "A duplicate ant put and an empty serve both count as failures."),
                      ("pending", 1, "The final time-4 put replaces the other tied time-4 entry."),
                      variant="reverse_ties"),
    ]
    raw = json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return cases, hashlib.sha256(raw).hexdigest()
