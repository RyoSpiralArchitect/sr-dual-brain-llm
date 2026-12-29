"""Frozen hand ledgers and independent evaluator for the blind rule trial."""

from collections import Counter
import json

from benchmark_critic_reviewer_only import ROOT, canonical, sha
from event_queue_cases import FOOTER, RULES
from queue_order_cases import _oracle


FIXTURE = ROOT / "examples" / "queue_rule_read_v1.json"
FROZEN_SHA256 = "c4a39867bd6fa08698c339632798d30242fd17b49157fdff0e2c7ef25955e834"
PHASES = ("before", "after", "start", "timestamp")
TIES = ("earliest", "latest", "fifo", "lifo")


def _ledger(lines, phase, inclusive, tie):
    """Scan adjacent boundaries by index and keep the original insertion records."""
    times = [int(line.split()[0]) for line in lines]
    accepted, departed, served = [], set(), []
    expired = ignored = 0

    def pending():
        return [r for r in accepted if r[0] not in departed]

    def expire(time):
        nonlocal expired
        for position, _, _, end in pending():
            if end < time or (inclusive and end == time):
                departed.add(position)
                expired += 1

    def choose(active):
        best = min(job[2] for job in active)
        tied = [job for job in active if job[2] == best]
        if tie == "first_ever":
            return min(tied, key=lambda x: next(i for i, name, _, _ in accepted if x[1] == name))
        if tie == "shortest":
            return max(tied, key=lambda x: (-len(x[1]), x[1]))
        if tie == "latest":
            return max(tied, key=lambda x: x[1])
        key = {"earliest": lambda x: x[1], "fifo": lambda x: x[0], "lifo": lambda x: -x[0],
               "min_expiry": lambda x: (x[3], x[1]), "max_expiry": lambda x: (-x[3], x[1]),
               "longest": lambda x: (-len(x[1]), x[1])}
        return min(tied, key=key[tie])

    for index, line in enumerate(lines):
        _, command, *args = line.split()
        time = times[index]
        if phase in ("before", "pre_" + command) or (phase == "start" and (not index or times[index-1] != time)):
            expire(time)
        active = pending()
        if command == "put":
            name, rank, end = args
            if any(job[1] == name for job in active):
                ignored += 1
            else:
                accepted.append((index, name, int(rank), int(end)))
        elif command == "serve" and not args:
            if active:
                selected = choose(active)
                served.append(selected[1])
                departed.add(selected[0])
            else:
                ignored += 1
        else:
            raise ValueError("Invalid fixture event")
        last = index + 1 == len(lines)
        if (phase in ("after", "post_" + command) or (last and phase == "tail")
                or (phase == "timestamp" and (last or times[index+1] != time))):
            expire(time)
    return (served, expired, ignored, len(pending()))


def _case(item):
    phase, tie, inclusive = item["phase_rule"], item["tie_rule"], item["inclusive"]
    trace = "\n".join(item["trace"])
    when, order = item["phase_wording"], item["tie_wording"]
    rules = RULES.replace("Before every event", when).replace("alphabetically earliest name", order)
    if inclusive:
        rules = rules.replace("strictly less than", "less than or equal to")
    hand = (item["served_names"], item["expired"], item["ignored"], item["pending"])
    measured = _ledger(item["trace"], phase, inclusive, tie)
    if measured != hand:
        raise ValueError(f"Hand ledger disagrees for {item['id']}")
    names, expired, ignored, pending = hand
    expected = dict(served="".join(names), successes=len(names), expired=expired, ignored=ignored, pending=pending)
    label_phase = phase if phase in PHASES else "other"
    label_tie = tie if tie in TIES else "other"
    profile = None
    if "other" not in (label_phase, label_tie):
        if _oracle(trace, phase, inclusive, tie) != tuple(expected.values()):
            raise ValueError(f"Independent simulator disagrees for {item['id']}")
        prefix = "" if phase == "before" else phase + "_"
        profile = prefix + ("inclusive" if inclusive else "strict") + "_" + tie
    alternatives = ([(p, inclusive, tie) for p in PHASES if p != phase]
                    + [(phase, inclusive, t) for t in TIES if t != tie] + [(phase, not inclusive, tie)])
    for p, boundary, t in alternatives:
        jobs, *counts = _ledger(item["trace"], p, boundary, t)
        if ("".join(jobs), len(jobs), *counts) == tuple(expected.values()):
            raise ValueError(f"Uninformative axis for {item['id']} at {p}/{t}")
    return {"id": item["id"], "group": item["group"], "phase": label_phase, "tie": label_tie,
            "profile": profile if item["group"] == "known" else None, "expected": expected,
            "question": f"{rules}\n\n{trace}\n\n{FOOTER}"}


def load_panels():
    groups = {"known", "single", "both", "outside"}
    panels = []
    for items in json.loads(FIXTURE.read_bytes()):
        cases = [_case(item) for item in items]
        counts = Counter(c["group"] for c in cases)
        if set(counts) != groups or sorted(counts.values()) != [2, 2, 3, 3]:
            raise ValueError("Panels must mix all four groups")
        panels.append((cases, sha(canonical(cases))))
    all_cases = [case for cases, _ in panels for case in cases]
    digest = sha(canonical(all_cases))
    if digest != FROZEN_SHA256:
        raise ValueError("Frozen question or label drift")
    if (Counter(c["group"] for c in all_cases) != dict.fromkeys(groups, 10)
            or len({c["question"].split("\n\n")[1] for c in all_cases}) != 40
            or len({c["question"].split("\n\n")[0] for c in all_cases}) != 40):
        raise ValueError("Invalid strata or repeated trace or rulebook")
    return panels, digest
