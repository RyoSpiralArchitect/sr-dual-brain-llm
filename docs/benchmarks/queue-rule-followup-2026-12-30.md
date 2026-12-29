# Luna rule follow-up on 34 unsubmitted questions

**The combined route saved 13 calls but did not improve on the reference.**
Grammar alone finished with 28 exact answers, one more than the reference
and seven more than its matched solo prefix. Replacing the remaining
regenerations with rule reads lost one reference repair. Keep the options
experimental. The primary comparison was combined against reference.

## Acquisition and accounting

The [follow-up protocol](queue-rule-followup-protocol.md) was fixed at
`7d7b406dfe481af63e5c72e788850b217e9ba451` before acquisition. The live run
spanned 05:12–05:28 JST on December 30, 2026. All 17 original waves of two
completed. We excluded all six previously attempted questions, including
the disconnected draft. The [stopped forty-question result](queue-rule-reading-2026-12-27.md)
remains incomplete. No question from that prefix was retried or pooled.

The [redacted audit](queue-rule-followup-2026-12-30.metrics.json) covers all
34 pairs. It records 209 physical requests out of 272 allowed, with 209
terminal receipts and 209 distinct provider IDs, disjoint from all 353
previous IDs. Every response reported a normal stop. All usage records
were available and consistent. The physical totals were 132,670 input
tokens and 127,684 completion tokens, including 104,216 reasoning tokens.
The offline receipt scorer reproduced the live report byte for byte.

All arms share the same Luna draft per question. Each call uses
`gpt-6-luna`, medium effort, 4,096 completion tokens and a 24-second
limit. Within each row the solo path gets exactly the same number
of calls as the arm being compared, including the draft. Costs overlap
across arms. Actual usage differs. This experiment cannot establish
a speedup or an accuracy gain at identical consumed reasoning tokens.

## Paired results

There were 18 exact drafts and 16 semantic errors. Damage counts exact
drafts that became nonexact. Verification and regeneration are counted
separately. Reads take the fourth call when used.

| Arm | Exact / 34 | Repairs / 16 | Damage / 18 | Verify | Regenerate | Read | Calls | Input | Completion | Reasoning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 27 | 9 | 0 | 25 | 19 | 0 | 112 | 72,058 | 84,049 | 64,798 |
| Grammar | **28** | **10** | 0 | 18 | 13 | 0 | 99 | 63,397 | 71,627 | 56,441 |
| Reader | 26 | 8 | 0 | 25 | 0 | 19 | 112 | 68,842 | 78,419 | 58,604 |
| Combined | 27 | 9 | 0 | 18 | 0 | 13 | 99 | 61,176 | 68,007 | 52,427 |
| Solo matched to grammar and combined | 21 | 5 | 2 | — | — | — | 99 | 58,757 | 49,982 | 46,266 |
| Solo matched to reference and reader | 21 | 5 | 2 | — | — | — | 112 | 67,393 | 56,298 | 52,100 |

Count a win when only the collaborative answer is exact and a loss
when only the matched solo answer is exact. Both solo lengths happened
to give the same grades on each question.

| Arm vs its matched solo | Wins | Losses | Both exact | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| Reference | 8 | 2 | 19 | 5 |
| Grammar | 9 | 2 | 19 | 4 |
| Reader | 8 | 3 | 18 | 5 |
| Combined | 9 | 3 | 18 | 4 |

Grammar used 10,175 more reasoning tokens than its solo prefix.
It used more on 27 of 34 questions. Combined used 6,161 more in
total and more on 23 questions. These are descriptive usage counts.
Both space-sensitive arms matched the ordinary reader arms.
The historical verifier-JSON, source, field and source-plus-field
projections were exact on 14/22, 22/30, 19/26 and 27/34 observed pairs.
Unobserved historical routes remain missing.

| Panel | Pairs | Physical calls | Reference exact | Grammar exact | Combined exact | Matched solo exact | Grammar calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, remaining suffix | 4 | 22 | 4 | 4 | 4 | 3 | 8 |
| 2 | 10 | 64 | 7 | 8 | 8 | 4 | 25 |
| 3 | 10 | 67 | 8 | 8 | 8 | 8 | 35 |
| 4 | 10 | 56 | 8 | 8 | 7 | 6 | 31 |

All thirteen call savings came from panels 1 and 2. The last two
panels saved none. These observations come from a single authored
suffix with dependent comparisons.

| Rule stratum | Pairs | Wrong drafts | Reference exact | Grammar exact | Combined exact | Solo exact | Grammar calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Known | 9 | 5 | 9 | 9 | 9 | 5 | 18 |
| One unresolved clause | 9 | 3 | 7 | 8 | 8 | 5 | 24 |
| Both unresolved | 8 | 4 | 6 | 6 | 6 | 4 | 27 |
| Outside the menu | 8 | 4 | 5 | 5 | 4 | 5 | 30 |

## What changed an answer?

Seven derivations ended after draft and critique, saving seven
verifications and six regenerations. On `reading_single08` the newly
recognized FIFO rule and post-event sweep fixed four fields. The
verifier and the regeneration were both wrong. None of the shortcuts
lost a reference answer.

There were 19 physical rule reads. Thirteen full classifications were
correct and six abstained. The combined arm used 13 of these calls.
Six abstentions, three counter disagreements, two order disagreements
and one incomplete verifier left just one committed edit. That edit on
`reading_single04` changed successes from five to six. Grammar had
already reached the same answer using regeneration.

On `reading_outside05` expiry occurs only after the entire input.
The reader correctly abstained on that unsupported timing. The draft
reported four ignored events. The verifier and regeneration agreed on
three, allowing the reference and grammar routes to repair it. The
combined arm had already allocated that call to classification and
kept the wrong draft. Of the 13 substitutions, none beat grammar and
one lost. This explains both failed primary criteria. Combined had
no extra repairs over reference and lost a reference exact answer.

Two other failure modes deserve separate tests. On `reading_single09`
the verifier repeated all four wrong draft values and skipped
regeneration. On `reading_outside08` regeneration was exact, but the
reconciliation rejected an inconsistent projection. A prospective
follow-up could allocate the fourth slot using the rule text and the
verifier's field disagreements before observing either fourth-call
answer. A rule reader cannot consume a regeneration as well under this
budget. Do not select a route using the evaluator group or outcome.

## Reproduction

Run the private offline score as in the
[protocol](queue-rule-followup-protocol.md) with the six earlier journals.
Apply the [public filter](queue-rule-reading-public.jq) using
`jq -S -f docs/benchmarks/queue-rule-reading-public.jq`. This filter also
reproduces the earlier published record. The public file contains
grades, structured decisions, hashes and counts. The raw requests,
answers, credentials and provider IDs remain private.
