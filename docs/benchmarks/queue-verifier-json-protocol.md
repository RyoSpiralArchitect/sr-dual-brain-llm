# Recovering source checks from queue verifier responses with a redundant closer

The [previous trial](queue-incomplete-retention-2026-12-04.md) recorded three
complete native verifier responses whose JSON envelopes ended with a
redundant `]}`. Treating their checks as unavailable and keeping every
affected draft prevented one degradation and forfeited two repairs.

Decode the original response strictly. For the observed redundant suffix,
allow a bounded normalization that preserves the initial verifier object.
Run the same typed field, source quotation and claim agreement checks. A
recovered response may support a proposed change. Without a supported
change, use the strict v3 route. In the previous trial, one recovered
response agreed with an incorrect draft on all five fields, so a
reconstructed envelope alone cannot justify skipping regeneration.
The retention rule tested in PR #121 is separate.

## Replay

Re-execute the updated check on the native receipts from the three-draw
replication and the ten-question retention experiment. Recover v3's actual
final from the shared path or the recorded v3 shadow. Compare the new
decision and typed fields against the newly derived expected result and v3.
When the updated check requires regeneration with different notes, mark
that final unobserved in the offline replay. Report whether the new notes
include an oracle-correct correction. No new provider calls belong to replay.

## Live experiment

Use 20 new event traces in two ten-question panels, each with canonical
controls and fresh wording or semantics outside the queue recognizer.
Freeze the questions, hand-checked answers, fixture digests, scoring
implementation, call limits and success criteria before the first request.

Both cooperative policies share the fresh draft, critique and verifier
response. Measure v3 after the candidate and matched solo finish whenever
v3 uses a different generation request. Otherwise both policies share the
same regeneration. Give solo one revision slot per admitted post-draft
candidate call. Keep the model, reasoning effort, 4,096-completion-token
ceiling and 24-second deadline fixed across arms, using `gpt-6-luna` at
medium effort. Count actual tokens and unique physical requests separately.
Budget at most eight physical requests per question, 80 per panel, 160
in total. Preserve admitted failures and incomplete results. Use one
attempt per stage and stop later waves and panels on a fatal outcome.

## Success criteria

Require all 20 matched pairs and comparable v3 finals as well as complete
native IDs and token accounting. Require at least one initially exact
draft, zero exact drafts damaged by the candidate, and zero exact v3
finals lost. Require at least one additional
wrong-draft repair relative to v3 with equal verifier and regeneration
admissions. An approved change implies a disagreement with the draft, so
a recovered approval can change the regeneration prompt while the call is
still required. Report
normalizations, usable fields, oracle-exact field values, approved changes,
verifier and regeneration admissions, and paired wins and losses.
Compare to matched solo descriptively. The two panels contain distinct
questions and measure performance within this question family.

Reproduce the archive audit with
`python3 sr-dual-brain-llm/scripts/replay_queue_verifier_json.py REPLICATION_DIR RETENTION_DIR`.
Run the live panel with
`python3 sr-dual-brain-llm/scripts/benchmark_queue_verifier_json.py --live NEW_PRIVATE_DIR`
and replay it using `--score PRIVATE_DIR`. When scoring, pass repeated
`--exclude-journal PRIOR_JOURNAL` arguments to verify disjoint native IDs.

## Frozen fixtures

| Input | Cases | SHA-256 |
|---|---:|---|
| Combined | 20 | `ff7832609c9d2ffe5c49501c286bad061bf7e873fb2dd576777a456627da8db3` |
| Panel 1 | 10 | `68b55388bb7ada123d92ca7b4ab81fe7a31bbba14a35f0fe34008730dd24b3df` |
| Panel 2 | 10 | `3b878ec5a18874039e99789ed0c6f036a16b07765078e79c6d3488a614b1f265` |

Each panel contains two canonical controls, four freely worded tasks
and four tasks whose alternate semantics require the verifier. All 20
changed rule clauses differ after punctuation and case normalization from
one another and from the earlier 86 questions checked. The event traces
span 12–17 events and have distinct timestamp-rank and action patterns
compared to 84 historical shapes. All answers were hand-derived and checked
against the independent ledger. Synthetic drafts confirm exactly the four
intended control questions resolve locally under v3.
