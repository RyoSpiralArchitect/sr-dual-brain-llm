# Queue rule reading on Luna, 2026-12-27

**Incomplete. No evidence of a live accuracy advantage.** The first panel
stopped on a transport failure during the sixth draft. The five completed
pairs contained one semantic error and four exact drafts. Both the reference
and the combined arm preserved all four exact drafts and repaired none.
The combined route saved three logical calls. Its matched solo prefix
answered all five correctly.

## Acquisition

The [protocol](queue-rule-reading-protocol.md) and four mixed ten-question
panels were committed at `eeb392716de8138aedc496a02ffa80a726b19a93` before
the first request. The grammar and correction guard were frozen before
the new tasks. Each ordinary or collaborative arm had at most four calls
to `gpt-6-luna` at medium effort, 4,096 completion tokens and 24 seconds
per call. The same draft was used throughout each pair. A replacement
rule read counts as a call. Logical arm costs overlap.

The [audited record](queue-rule-reading-2026-12-27.metrics.json) covers
30 checkpointed requests, 30 terminal records and 29 distinct response
IDs disjoint from the previous 324. One request ended in
`ServerDisconnectedError` without an HTTP status, response ID or token
usage. The failure on `reading_outside06` triggered the frozen stop rule.
Its sibling completed. The sixth row is excluded from paired quality,
and all 34 unstarted rows remain missing. There was no retry. Across the
29 returned responses the provider reported 18,575 input and 17,170
completion tokens including 13,647 reasoning tokens. The physical totals
are incomplete. There were no recorded owner deadlines. These counts
do not establish the amount billed for the failed request.

## Paired observations

| Arm | Exact / 5 | Verifications | Regenerations | Rule reads | Calls | Input | Completion | Reasoning | Solo exact | Solo reasoning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PR #123 | 4 | 4 | 2 | 0 | 16 | 10,358 | 12,010 | 8,992 | 4 | 6,412 |
| Grammar only | 4 | 2 | 1 | 0 | 13 | 8,311 | 8,778 | 6,932 | 5 | 5,219 |
| Reader only | 4 | 4 | 0 | 2 | 16 | 9,990 | 11,443 | 8,399 | 4 | 6,412 |
| Combined | 4 | 2 | 0 | 1 | 13 | 8,119 | 8,479 | 6,627 | 5 | 5,219 |

The two space-splitting sensitivity arms reproduced their corresponding
ordinary arms. For the historical PR #122 factors, the available reference
outputs were 3/3 exact with verifier-JSON alone, 4/4 with source derivation,
3/4 with field reconciliation and 4/5 with both. Missing requests have
different prompts or no recorded verifier. The denominators differ.

Two grammar shortcuts on `reading_single06` and `reading_both01` saved
two verifications and one regeneration. A different solo prefix on
`reading_both01` explains the solo grade change. Actual reasoning use
in the combined arm exceeded its same-call solo prefix by 1,408 tokens.
The single remaining regeneration was exchanged for a rule read. There
was no saving from that exchange and no automatic reader correction.

In `reading_outside01`, the sweep applies only before puts. The draft
served one name twice without a second put. The verifier correctly
counted one expiry but reversed the final two names. Regeneration got
the order right. The reference projected only the agreed count change,
found the resulting draft impossible, and retained the original. The
reader correctly marked the sweep as outside its menu and also retained
the original. Each of the three solo revisions was exact. This is a
candidate for testing an independent order check when only the drafted
sequence is impossible. The regeneration cannot be reused by an arm
that spent its fourth call on reading.

Full accounting and the strict improvement criterion failed. Even on
this prefix, the blind reader has no observed repair benefit. The
remaining questions cannot be scored as successes, failures or ties.
The benchmark and enhanced grammar remain opt-in.

## Development replay

The separate [retrospective record](queue-rule-grammar-replay-2026-12-27.metrics.json)
reconstructs the previously published field reconciliation report from
six audited journals before changing only the local grammar. Those
wordings shaped the implementation. No blind classifications were
acquired for them. The 60 draws cover 40 historical questions, including
replicates. Five reference and three grammar finals are unobserved.
On 55 shared finals from 37 questions, exact answers moved from 53 to
55 and logical calls from 137 to 123. Two of those draws lack the solo
prefix needed for a fully paired comparison.

| Fully matched historical subset | PR #123 | Grammar |
| --- | ---: | ---: |
| Exact answers / 53 | 51 | 53 |
| Semantic errors fixed / 27 | 25 | 27 |
| Exact drafts degraded / 26 | 0 | 0 |
| Matched solo exact / 53 | 31 | 33 |
| Verifier calls | 17 | 7 |
| Regenerations | 6 | 2 |
| Logical calls | 129 | 115 |

Both extra repairs came from local derivation. They were the second
`replication_reinsert_after_batch` draw and `retention_advance_to_next_line`.
These observations provide a regression test. They do not rescue the
failed prospective gate.

## Offline reproduction

With access to the private journals, supply the replication, retention
and verifier-JSON directories in that order. Keep the unredacted files
outside the checkout. The six old journals also provide the ID exclusion set.

```bash
scripts=sr-dual-brain-llm/scripts
python3 "$scripts/replay_queue_rule_grammar.py" "$REPLICATION" "$RETENTION" "$VERIFIER"
extra=()
for journal in "$REPLICATION"/round-{1,2,3}/journal.json "$RETENTION"/journal.json "$VERIFIER"/panel-{1,2}/journal.json
do
  extra+=(--exclude-journal "$journal")
done
python3 "$scripts/benchmark_queue_rule_read.py" --score "$PRIVATE_RUN" "${extra[@]}" \
  | jq -S -f docs/benchmarks/queue-rule-reading-public.jq
```

The public projections omit native identifiers, transcripts, runtime
paths and credential material. The tests use scripted transports and
run without access to the private journals.
