"""Compare projection checks with exhaustive small queues under arbitrary expirations."""
from itertools import combinations, product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from core.event_queue import QueueEvent
from queue_field_reconciliation import _consistent


def _expire(states):
    for jobs, text, successes, expired, ignored in states:
        for size in range(len(jobs) + 1):
            for subset in combinations(jobs, size):
                yield jobs.difference(subset), text, successes, expired + size, ignored


def _reachable(trace):
    # Give every job equal priority. Enumerate every tie winner and every
    # subset that could expire at each boundary, including the final one.
    states = {(frozenset(), "", 0, 0, 0)}
    for job in trace:
        outcomes = set()
        for jobs, text, successes, expired, ignored in _expire(states):
            if job is not None:
                outcomes.add((jobs | {job}, text, successes, expired, ignored + (job in jobs)))
            elif jobs:
                for winner in jobs:
                    outcomes.add((jobs - {winner}, text + winner, successes + 1, expired, ignored))
            else:
                outcomes.add((jobs, text, successes, expired, ignored + 1))
        states = outcomes
    return {(text, s, e, i, len(jobs)) for jobs, text, s, e, i in _expire(states)}


def _projections(length, names):
    for successes in range(length // 2 + 1):
        remaining = length - 2 * successes
        # Include an absent job as well as names with ambiguous concatenations.
        for text in {"".join(parts) for parts in product((*names, "z"), repeat=successes)}:
            for expired in range(remaining + 1):
                for ignored in range(remaining - expired + 1):
                    yield text, successes, expired, ignored, remaining - expired - ignored


def test_count_and_order_feasibility_matches_exhaustive_small_queues():
    names = ("a", "aa", "b")
    keys = ("served", "successes", "expired", "ignored", "pending")
    for length in range(6):
        candidates = [(values, dict(zip(keys, values, strict=True))) for values in _projections(length, names)]
        for trace in product((None, *names), repeat=length):
            events = tuple(QueueEvent(i, job, 0, i) if job else QueueEvent(i) for i, job in enumerate(trace))
            accepted = {values for values, answer in candidates if _consistent(answer, events)}
            assert accepted == _reachable(trace), trace
