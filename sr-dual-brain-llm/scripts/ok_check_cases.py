"""Frozen fresh cases and evaluator-only oracles for the early-return benchmark."""

from contextlib import closing
import hashlib
from itertools import product
import json
import sqlite3


SQL_HEADING = (
    "Evaluate exactly this SQLite query on its inline data. It returns one row; "
    "map each named output column to its value. Use JSON null for SQL NULL and use "
    "integers or strings for the other values."
)


def _case(case_id, domain, question, expected, rationale):
    return {
        "id": f"ok_{case_id}",
        "domain": domain,
        "group": "natural",
        "question": (
            question.strip() + "\n\nReturn only one JSON object. Use exactly these keys "
            "in any order: " + ", ".join(expected) + ". No explanation or Markdown."
        ),
        "expected": expected,
        "oracle_rationale": rationale,
    }


SQL_CASES = {
    "sql_returned_items": """WITH
  returned(item,zone,units) AS (
    VALUES ('cap','north',4),('book','north',NULL),('cap','south',1),
           ('pin','south',-2),('bag','east',NULL),('leaf',NULL,2)
  )
SELECT COUNT(units) AS known_units,
       COUNT(DISTINCT item) AS item_kinds,
       SUM(units) FILTER (WHERE zone='north') AS north_total,
       SUM(units) FILTER (WHERE zone='east') AS east_total,
       SUM(units) FILTER (WHERE zone IS NULL) AS no_zone_total
FROM returned;""",
    "sql_switch_actions": """WITH
  actions(id,room,amount) AS (
    VALUES (1,'a',2),(2,'a',NULL),(3,'b',0),(4,'a',-1),
           (5,NULL,4),(6,NULL,0),(7,'c',-4)
  )
SELECT COUNT(*) FILTER (WHERE NOT (amount <= 0)) AS positive,
       COUNT(*) FILTER (WHERE room IN ('a',NULL)) AS in_a,
       COUNT(*) FILTER (WHERE room NOT IN ('a',NULL)) AS not_in_a,
       COUNT(*) FILTER (WHERE room IS NOT 'a') AS other_rooms,
       SUM(amount) FILTER (WHERE room IS NULL OR amount < 0) AS selected_total
FROM actions;""",
    "sql_sample_multiplicity": """WITH
  samples(k,n) AS (VALUES ('x',2),('x',2),('y',3),(NULL,5),('z',NULL)),
  offsets(k,delta) AS (VALUES ('x',1),('x',1),('x',NULL),('y',-2),(NULL,4)),
  calibrated AS (
    SELECT s.k,s.n,o.delta,s.n+o.delta AS score
    FROM samples s LEFT JOIN offsets o ON s.k IS o.k
  ),
  pairs AS (SELECT DISTINCT k,score FROM calibrated)
SELECT (SELECT COUNT(*) FROM calibrated) AS total_rows,
       (SELECT COUNT(score) FROM calibrated) AS numeric_rows,
       (SELECT SUM(score) FROM pairs) AS distinct_sum,
       (SELECT SUM(n) FROM calibrated WHERE delta IS NULL) AS no_offset_mass,
       (SELECT COUNT(*) FROM pairs WHERE score IS NULL) AS unknown_pairs;""",
    "sql_peer_backlog": """WITH
  batches(id,site,t,n) AS (
    VALUES (1,'a',1,3),(2,'a',1,NULL),(3,'a',2,5),(4,'a',2,7),
           (5,'a',4,1),(6,'b',1,2),(7,'b',3,6),(8,'b',3,4),(9,'b',4,NULL)
  ),
  frame_counts AS (
    SELECT *,
           SUM(n) OVER (
             PARTITION BY site ORDER BY t
             GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE TIES
           ) AS group_total,
           SUM(n) OVER (
             PARTITION BY site ORDER BY t
             RANGE BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW
           ) AS close_total
    FROM batches
  )
SELECT SUM(group_total) FILTER (WHERE site='a') AS a_groups,
       COUNT(*) FILTER (WHERE close_total IS NULL) AS blank_close,
       SUM(close_total) FILTER (WHERE site='b') AS b_close,
       SUM(group_total) FILTER (WHERE t=4) AS late_groups,
       SUM(close_total) FILTER (WHERE t=2) AS middle_close
FROM frame_counts;""",
    "sql_retained_attempts": """WITH
  raw(id,slot,t,score) AS (
    VALUES (1,'x',2,4),(2,'x',2,4),(3,'x',1,9),(4,'x',3,NULL),
           (5,'y',1,8),(6,'y',2,0),(7,'y',2,5),(8,'y',4,5),
           (9,NULL,1,2),(10,NULL,2,NULL),(11,'z',1,NULL)
  ),
  ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY slot ORDER BY score DESC,t DESC,id) AS row_rank,
           DENSE_RANK() OVER (PARTITION BY slot ORDER BY t DESC) AS time_band,
           COUNT(score) OVER (PARTITION BY slot ORDER BY t,id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS local_count
    FROM raw
  )
SELECT SUM(id) FILTER (WHERE row_rank=1) AS winning_ids,
       SUM(score) FILTER (WHERE time_band=1) AS latest_score,
       COUNT(*) FILTER (WHERE row_rank=2 AND local_count=1) AS isolated_seconds,
       SUM(local_count) FILTER (WHERE time_band=2) AS earlier_neighbors,
       SUM(score) FILTER (WHERE slot IS NULL AND time_band=1) AS unassigned_latest
FROM ranked;""",
    "sql_bag_anti_match": """WITH
  stock(k,v) AS (VALUES ('a',1),('a',1),('a',NULL),('b',3),(NULL,5),('c',NULL),('d',8)),
  used(k,v) AS (VALUES ('a',1),('a',NULL),('b',NULL),(NULL,5),('c',NULL),('e',4)),
  distinct_left AS (SELECT k,v FROM stock EXCEPT SELECT k,v FROM used),
  bag_left AS (
    SELECT s.k,s.v FROM stock s
    WHERE NOT EXISTS (SELECT 1 FROM used u WHERE u.k=s.k AND u.v=s.v)
  ),
  shared AS (SELECT k,v FROM stock INTERSECT SELECT k,v FROM used)
SELECT (SELECT COUNT(*) FROM distinct_left) AS distinct_left_rows,
       (SELECT COUNT(*) FROM bag_left) AS bag_left_rows,
       (SELECT SUM(v) FROM bag_left) AS bag_left_mass,
       (SELECT COUNT(v) FROM shared) AS shared_known,
       (SELECT COUNT(*) FROM stock WHERE v NOT IN (SELECT v FROM used)) AS missing_values;""",
}


def _sql_cases():
    for case_id, query in SQL_CASES.items():
        with closing(sqlite3.connect(":memory:")) as db:
            cursor = db.execute(query)
            (row,) = cursor.fetchall()
            expected = dict(zip((column[0] for column in cursor.description), row, strict=True))
        yield _case(case_id, "sql", f"{SQL_HEADING}\n\n{query}", expected,
                    "Evaluate the exact inline statement in an empty in-memory SQLite database.")


def _logic_cases():
    assignments = list(product((False, True), repeat=8))
    kept = [
        (a, b, c, d, e, f, g, h)
        for a, b, c, d, e, f, g, h in assignments
        if sum((a, b, c, d)) == 2 and sum((e, f, g, h)) == 2
        and e == (a != c) and f == (b and not d)
        and (not g or d) and h == (not (a or f))
    ]
    yield _case("logic_paired_latches", "boolean", """
A through H are Boolean. Exactly two of A,B,C,D are true and exactly two of E,F,G,H are true.
E is true iff A differs from C. F is true iff B is true and D is false.
If G is true, D is true. H is true iff both A and F are false.
Output integers counting satisfying assignments, separately for each condition:
total: all satisfying assignments
both: E and H are both true
edge: B is true and G is false
mismatch: C and G differ
quiet: A and D are both false
""", {
        "total": len(kept),
        "both": sum(e and h for a, b, c, d, e, f, g, h in kept),
        "edge": sum(b and not g for a, b, c, d, e, f, g, h in kept),
        "mismatch": sum(c != g for a, b, c, d, e, f, g, h in kept),
        "quiet": sum(not a and not d for a, b, c, d, e, f, g, h in kept),
    }, "Test all 256 Boolean assignments, then count matching rows per field.")
    kept = [
        (a, b, c, d, e, f, g, h)
        for a, b, c, d, e, f, g, h in assignments
        if sum((a, b, c, d, e, f, g, h)) == 4
        and c == (a != b) and e == (not (b and d))
        and (not f or g) and (not c or not h) and (a or h)
    ]
    counts = {
        "north": sum(a and g for a, b, c, d, e, f, g, h in kept),
        "south": sum(not d or f for a, b, c, d, e, f, g, h in kept),
        "paired": sum(h == a for a, b, c, d, e, f, g, h in kept),
        "isolated": sum(b and d and e for a, b, c, d, e, f, g, h in kept),
        "usable": sum(c or h for a, b, c, d, e, f, g, h in kept),
    }
    yield _case("logic_four_active", "boolean", """
A through H are Boolean. Exactly four are true.
C is true iff A and B differ. E is true iff B and D are not both true.
If F is true then G is true. If C is true then H is false. A or H is true.
For each expression give "always", "never", or "sometimes" over satisfying assignments.
Implications are material.
north: A and G
south: If D then F
paired: H and A have the same value
isolated: B and D and E
usable: C or H
""", {k: "never" if n == 0 else "always" if n == len(kept) else "sometimes"
      for k, n in counts.items()}, "Test all 256 assignments and compare each expression count to the retained total.")


def _event_cases():
    actions = """
open a 4
open b 3
take a 2
shift a b 1
snapshot
take b 5
open b 9
take b 1
shift b c 2
open c 2
shift c a 2
snapshot
take c 1
take a 3
"""
    balances = {}
    ignored = 0
    snapshots = []
    for line in actions.strip().splitlines():
        verb, *args = line.split()
        if verb == "snapshot":
            snapshots.append(sum(balances.values()))
            continue
        source, *rest, raw_units = args
        units = int(raw_units)
        if verb == "open" and source not in balances:
            balances[source] = units
        elif verb == "take" and balances.get(source, -1) >= units:
            balances[source] -= units
        elif (verb == "shift" and balances.get(source, -1) >= units and rest[0] in balances):
            balances[source] -= units
            balances[rest[0]] += units
        else:
            ignored += 1
    yield _case("event_snapshots", "event", """
Three fictional accounts start unopened.
open NAME UNITS opens only a currently unopened name.
take NAME UNITS deducts only if NAME is open and has at least UNITS.
shift FROM TO UNITS transfers only if both names are open and FROM has at least UNITS.
Failures change nothing and count once. snapshot records the combined balance at that moment.
Report integers first and second for the two snapshots, a and b for final balances,
and ignored for all failures. Process these events in order:
""" + actions, dict(first=snapshots[0], second=snapshots[1], a=balances["a"], b=balances["b"],
                      ignored=ignored), "Simulate the events in written order with atomic transfer.")
    arrivals = """
1 put a 5 2
1 put b 3 3
2 serve
3 put c 3 8
3 put a 0 4
3 serve
4 put d 2 4
4 put c 1 9
4 serve
5 serve
9 put b 1 9
9 serve
9 serve
"""
    pending = {}
    served = []
    expired = ignored = 0
    for line in arrivals.strip().splitlines():
        tick, command, *args = line.split()
        time = int(tick)
        dropped = [job for job, (_, expiry) in pending.items() if expiry < time]
        for job in dropped:
            del pending[job]
        expired += len(dropped)
        if command == "put":
            job, raw_priority, raw_expiry = args
            if job in pending:
                ignored += 1
            else:
                pending[job] = (int(raw_priority), int(raw_expiry))
        elif pending:
            job = min(pending, key=lambda name: (pending[name][0], name))
            served.append(job)
            del pending[job]
        else:
            ignored += 1
    yield _case("event_expiry_queue", "event", """
A fictional queue starts empty. Process the events in written order, including equal times.
Before every event remove all pending jobs whose expiry is strictly less than the event time.
put NAME PRIORITY EXPIRY adds one job if NAME is not currently pending; otherwise count a failure.
serve removes the job with lowest numerical priority, breaking ties by alphabetically earliest name.
A serve with no pending job counts a failure. Expiration is not a failure.
Output the successful served names concatenated as a string in order, and integer counts
successes for successful serves, expired for automatic expirations, ignored for failures,
and pending for the final queue size.
Events (each starts with time):
""" + arrivals, dict(served="".join(served), successes=len(served), expired=expired,
                       ignored=ignored, pending=len(pending)),
                "Simulate expiration, insertion and deterministic priority selection in written order.")


def _evidence_cases():
    policy_rows = [line.split() for line in """
r1 AB 1 20 1 set 12
r2 A 3 9 2 set 17
r3 A 3 9 4 deny 0
r4 AB 3 9 5 set 21
r5 A 5 10 5 set 23
r6 B 1 9 5 deny 0
r7 B 1 9 7 set 42
""".strip().splitlines()]
    as_of = {"p": ("A", 5, 3), "q": ("A", 5, 4), "r": ("A", 9, 5),
             "s": ("B", 4, 6), "t": ("B", 6, 7)}
    expected = {}
    for field, (site, day, known) in as_of.items():
        records = [row for row in policy_rows if site in row[1] and int(row[2]) <= day <= int(row[3])
                   and int(row[4]) <= known]
        winner = min(records, key=lambda row: (len(row[1]), -int(row[4]), row[0]))
        expected[field] = int(winner[6]) if winner[5] == "set" else None
    query_text = "\n".join(f"{key}: {site} {day} {known}" for key, (site, day, known) in as_of.items())
    yield _case("evidence_effective_tariffs", "evidence", """
A fictional council publishes tariff records. For a query, keep records for its site whose
inclusive event-day window contains the event day and which were published by the known day.
Choose the surviving record with fewest named sites, then latest published day,
then alphabetically earliest ID. A winning set returns its integer value.
A winning deny, or absence of a record, returns JSON null.
Records: ID SITES START END PUBLISHED ACTION VALUE. AB means both A and B.
""" + "\n".join(" ".join(row) for row in policy_rows) + """
Queries: key: SITE EVENT-DAY KNOWN-DAY.
""" + query_text, expected, "Filter rows independently for each date pair before applying precedence.")
    edges = [line.split() for line in """
R A 1 7
R B 2 12
A C 3 11
B C 5 10
C D 5 10
A D 8 14
B E 6 14
D E 5 11
""".strip().splitlines()]
    lookup = {"a": ("D", 4), "b": ("D", 6), "c": ("C", 8),
              "d": ("E", 9), "e": ("E", 13)}
    expected = {}
    for key, (destination, day) in lookup.items():
        reached = {"R"}
        frontier = {"R"}
        expected[key] = None
        for depth in (1, 2, 3):
            frontier = {target for origin, target, low, high in edges
                        if origin in frontier and int(low) <= day <= int(high)} - reached
            reached |= frontier
            if destination in frontier:
                expected[key] = depth
                break
    yield _case("evidence_route_windows", "evidence", """
Fictional accreditation follows directed links from root R. Links are usable only
inside their inclusive day window. For each query, return the shortest number of usable
links from R to the destination on that day. Return JSON null if it takes more than three
links or no chain exists.
Links: ORIGIN TARGET START END.
""" + "\n".join(" ".join(row) for row in edges) + """
Queries: key: TARGET DAY.
""" + "\n".join(f"{key}: {dest} {day}" for key, (dest, day) in lookup.items()),
                expected, "Run breadth-first reachability separately on each day-filtered graph.")


def load_cases():
    cases = [*_sql_cases(), *_logic_cases(), *_event_cases(), *_evidence_cases()]
    raw = json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return cases, hashlib.sha256(raw).hexdigest()
