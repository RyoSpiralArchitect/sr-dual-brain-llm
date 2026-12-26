# Source-derived and independently corroborated queue corrections

PR #122 recovered four malformed verifier responses. Three contained exact values
that often stayed outside the critic's proposed repairs. The ordinary fallback
could also replace correct draft fields. The new policy extends the deterministic
queue interpreter and changes how the research fallback selects final fields.

## Two routes

The source interpreter accepts the existing bounded event envelope with additional
rule clauses for expiry at the start of a contiguous equal-time run and LIFO
priority ties. It applies explicit variants of FIFO and run-end wording inside the
same envelope. Equal-time runs follow input order and restart on time changes in
either direction. Failed insertions leave the original queue admission in place.
The service micro-critic can use the extended interpreter with
`DUALBRAIN_QUEUE_EXTENDED_SEMANTICS=1`. It supplies the existing correction feedback
through the standard right-brain critic route. The queue interpreter and recorded
benchmark policies retain their previous scope by default.

On the research route, a recognized trace yields a direct derivation. When that
route abstains, the fallback considers typed verifier fields that pass the existing
source quotation checks. It then regenerates from the question and draft with neutral
notes, keeping the verifier's values out of the regeneration prompt. It projects
only draft changes that match both outputs. Before applying the patch, it checks
the queue identity `2 × successes + expired + ignored + pending = event count`
and bounds the counts by the actual puts, distinct names and serve events.
The served string must split into exactly the reported number of names in a
feasible order. Each name needs an earlier put and another put after each use
before it can be served again. A failed serve requires an empty queue, so any
remaining jobs must fit within the reported expirations. The same check
accounts for the final pending count. With overlapping names the check explores up to
16,384 distinct states. An exhausted search, an inconsistent projection or
no corroborated change keeps the original draft. With no admissible verifier
fields, the legacy route handles the answer. These structural checks leave
priority and expiry unresolved. Two responses from the same model can still
agree on a semantically wrong answer.

The call budget and receipt validator use the same routing decision.
The transfer benchmark keeps the original fixture digest. Its evaluator
expects `strict_lifo` for `transfer_stack` under the new policy and still
expects abstention on the ambiguous `transfer_backtrack_start`. Equivalent
evaluator labels cover the new start and LIFO controls in the replication
and verifier panels. The live route receives only the question and outputs.

## Replay of three native archives

Replay validates the old receipts, rejects shadow calls from other policies,
checks journal hashes again before use and rejects repeated response IDs
across the six journals. It grades the new output against the frozen typed
answer key. It reuses an old regeneration only when its native request
matches the new prompt, including the notes. Five cases require a generation
whose prompt has no matching saved receipt and stay unobserved. Each row compares
against the original candidate for that experiment. These examples informed
the revised interpreter and policy.

| Archive | Comparable / total | Exact, prior → new | Wrong drafts repaired, prior → new | Exact drafts damaged, prior → new | Verifier, prior → new | Regeneration, prior → new |
|---|---:|---:|---:|---:|---:|---:|
| Unseen wording replication | 28/30 | 24 → 27 | 8/11 → 10/11 | 1/17 → 0/17 | 19 → 13 | 9 → 4 |
| Incomplete-verification retention | 8/10 | 5 → 7 | 2/5 → 4/5 | 0/3 → 0/3 | 6 → 5 | 1 → 3 |
| Verifier JSON recovery | 19/20 | 11 → 19 | 7/12 → 12/12 | 3/7 → 0/7 | 15 → 1 | 10 → 1 |
| Total | 55/60 | 40 → 53 | 17/28 → 26/28 | 4/27 → 0/27 | 40 → 19 | 20 → 8 |

There were zero losses of previously exact finals on the 55 comparable
draws. The earlier retention experiment skipped the regeneration under a
different condition, so the new plan restores two calls in that comparison.
All figures describe a replay of native receipts. The replay itself made
zero requests.

The latest archive moves from four to 18 direct source derivations. All 18
match the oracle. Of the other two cases, `verifier_first_still_in_line`
reproduces an existing repair by projecting three independently corroborated
fields that the critic had omitted. `verifier_due_added_in_last_run` is
unobserved under the new neutral prompt. In the earlier retention archive,
`retention_stack_before_sweep` also changes from wrong to exact by applying a
corroborated expiry count. The five unobserved rows include four previously
exact finals and one previously nonexact final.

## Reproduction

Run
`python3 sr-dual-brain-llm/scripts/replay_queue_field_reconciliation.py REPLICATION_DIR RETENTION_DIR VERIFIER_JSON_DIR`
using the three private experiment directories. The command is offline and
prints only derived grades and counts. The [machine-readable replay](queue-field-reconciliation-2026-12-04.metrics.json)
contains the journal and fixture hashes and the grounds for each route.

`benchmark_queue_matched.py --live NEW_PRIVATE_DIR --reconcile-fields` exercises
the opt-in research path on the existing transfer cases. A fresh efficacy
comparison requires unseen questions. Unit tests exercise the service opt-in
with a scripted external critic, the full matched research path with native
receipt checks, and the independent queue oracle across signed timestamps,
reinsertions, ties and expiry boundary variants.
