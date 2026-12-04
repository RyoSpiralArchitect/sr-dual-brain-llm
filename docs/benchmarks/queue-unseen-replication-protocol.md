# Three live Luna draws on unseen queue wordings

Start from merge `0943765765fb1fa85adae6c276729b4177e2c2c4`.
Keep the queue grammar and model prompts fixed after [PR #119](https://github.com/RyoSpiralArchitect/sr-dual-brain-llm/pull/119).
The earlier [live transfer comparison](queue-transfer-live-2026-12-04.md)
used five wordings that had already informed development and one new
equivalent wording. This replication increases both wording diversity
and the number of independently generated drafts per question.

## Panel

Use ten new traces with one question per trace. Four questions recombine
previously described English constructions. Four use wording written by
an independent author who has not read the recognizer or the earlier wording
panels. These eight target questions cover FIFO ties, expiration at the end
of each consecutive timestamp run, and combinations. Two controls specify
different semantics (LIFO and group-start expiration). Identify reused
wording before the run. Check every answer with the independent ledger
evaluator and require each trace to distinguish the targeted rule from its
alternatives. Keep oracle fields and group labels out of provider prompts.
Freeze the fixtures and scoring code in git before the first model call.

## Sampling and matched budgets

Run the entire panel three times. Reuse the question text and the established
seeded order, with two questions per wave. Generate a fresh native Luna draft
and critique for each question in every round. The thirty pairs are three
draws on each of ten questions. Use the same draft in the cooperative and
solo arms of a pair. No responses cross rounds.

The merged service policy (v3) may keep the draft, repair fields using the
trace, or send it to the existing downstream verifier and regeneration.
Solo Luna performs one generic self-revision for every admitted post-draft
cooperative call. Score its last complete answer in the allowed sequence.
Every request uses `gpt-6-luna`, medium effort, a 4,096-completion-token
cap and a 24-second deadline. Compare actual reasoning usage separately.

Measure savings against the same v1 wording policy as the previous study.
On a newly local question, run v1's downstream route with the same draft
and critique after both main arms finish. Where the two policies take the
same fallback, reuse its actual downstream responses. Count verifier and
regeneration admissions separately. A verifier may retain a draft without
regeneration. Record the calls used for measuring v1 separately from the
equally funded primary arms.

There are at most seven physical requests per question, 70 per round, 210
in total. Use one attempt per stage, preserve timeouts and partial responses,
and stop later rounds after a fatal wave. Keep private native receipts and
the write-once checkpoints. Do not replace a failed draw.

## Criteria fixed before sampling

* **Repair and preservation repeat** if every round completes all ten matched
  pairs, contains at least one initially correct draft, repairs at least one
  wrong draft and damages zero correct drafts under the cooperative policy.
* **Stage savings repeat** if all ten old/new comparisons are observed in each
  round and both verifier admissions and regeneration admissions decrease
  relative to v1 in each round.
* **A directional accuracy advantage repeats** if the cooperative arm has
  more exact finals than solo Luna in each of the three complete rounds.

Report results per round first, then pool the observed counts across rounds.
Show which wording groups the local checker could recognize and which relied
on the downstream route. Include paired wins and losses and total physical
calls. A pass measures repeatability on this frozen wording panel.

## Frozen inputs and reproduction

The canonical fixture SHA-256 is
`6cd0fda378542a72aedafef321b892221981e7b01ca4b524869fd2009e807653`.
All twelve changed clauses are distinct after stripping punctuation and
normalizing case and whitespace. Each event sequence has a distinct pattern
of timestamp ranks and actions across this panel and the historical traces
checked before sampling. The freeze test pins the wording, trace and answer
for every case.

From the checkout, run `python3 sr-dual-brain-llm/scripts/benchmark_queue_replication.py --live NEW_PRIVATE_DIR`.
To reproduce the scores and native admission audit from saved receipts, use
`python3 sr-dual-brain-llm/scripts/benchmark_queue_replication.py --score PRIVATE_DIR`.
Pass `--exclude-journal PRIOR_JOURNAL` with `--score` to check for response IDs
shared with an earlier experiment.
