# Queue verifier JSON recovery on twenty new questions

The bounded decoder recovered all four fresh verifier responses with the
observed redundant closer. It made 20 source-checked field values available
for analysis, of which 18 matched the independent answer key. The recovered
checks changed one regeneration prompt and improved that answer from one
to three correct fields out of five. Both cooperative routes finished at
12/20 exact, and the test failed the registered additional-repair criterion.

## Paired Luna results

The [protocol](queue-verifier-json-protocol.md) froze the new 20-question panel,
normalizer, scorer and criteria at `5528645337c48f1aba38b67ea1e0afdff58766c9`.
The experiment shared the draft, critique and verifier response between the
new and strict v3 policies. When the observed recovery changed the notes,
strict v3 used a measured neutral regeneration after the candidate and the
matched solo arm completed. There was one such shadow request.

| Panel | Initial exact | New exact | Strict v3 exact | Matched solo exact | New repairs / wrong drafts | New damage / exact drafts |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3/10 | 6/10 | 6/10 | 4/10 | 4/7 | 1/3 |
| 2 | 4/10 | 6/10 | 6/10 | 7/10 | 4/6 | 2/4 |
| Total | 7/20 | 12/20 | 12/20 | 11/20 | 8/13 | 3/7 |

Both cooperative routes repaired the same eight wrong drafts and damaged the
same three initially exact drafts. All three damaged drafts went through
shared regenerations. One had a recovered verifier that agreed with the
draft on all five fields. With zero approved changes the frozen policy used
the existing v3 fallback, which then damaged the expiry count. The other
two came through a normally decoded verifier. Solo repaired 5/13 and
damaged 1/7. Relative to solo, the new route had four exclusive exact answers,
three losses and 13 ties.

| Panel | Verifier, v3 → new | Regeneration, v3 → new | Calls per matched arm | Reasoning tokens, new / solo | Physical calls |
|---|---:|---:|---:|---:|---:|
| 1 | 8 → 8 | 6 → 6 | 34 | 24,094 / 19,786 | 59 |
| 2 | 8 → 8 | 5 → 5 | 33 | 19,585 / 16,872 | 56 |
| Total | 16 → 16 | 11 → 11 | 67 | 43,679 / 36,658 | 115 |

Every request used Luna with medium effort, a 4,096-completion-token cap
and a 24-second deadline. Each matched arm received up to 274,432 completion
tokens. Strict v3 used 43,841 reported reasoning tokens across 67 logical
calls. Counting shared drafts once and adding the one shadow gives 115
physical requests. All returned with a normal stop, a unique response ID
and usage data. The response IDs were disjoint from all 256 IDs checked
from earlier experiments.

The accounting, equal downstream admission and no-loss-relative-to-v3
criteria passed. The no-damage and additional-repair criteria failed.

## Recovered values and critic coverage

| Recovered response | Oracle-exact checked fields | Correct corrections available from verifier | Corrections approved through critic agreement | Final, new / v3 |
|---|---:|---:|---:|---|
| `verifier_first_still_in_line` | 5/5 | 3 | 0 | Exact / exact |
| `verifier_recent_surviving_put` | 3/5 | 3 | 4 (3 correct) | Wrong / wrong |
| `verifier_stack_through_end_sweep` | 5/5 | 1 | 0 | Wrong / wrong |
| `verifier_admission_age_at_service` | 5/5 | 0 | 0 | Wrong / wrong |

All four normalized responses arrived with complete provider outputs.
Of seven oracle-correct differences the recovered verifier identified in a
draft, four lacked a supported critic proposal. A neutral regeneration repaired
three of those four differences on one question. On the other, the recovered
verifier had the exact value for `served`, yet the shared regeneration
returned a wrong answer. The single changed prompt approved four proposals
and corroborated three oracle-correct changes plus one oracle-wrong change in
`ignored`. The answer also left `pending` wrong. Source quotations and
critic agreement can admit a value that still conflicts with the queue
ledger.

## Archival replay

The implemented policy recovered six envelopes from the preceding
40 stored draws. Five reused v3's recorded regeneration because the notes
were unchanged. One recovered expiry correction on
`retention_stack_before_sweep` agreed with the independent ledger and changed
the notes. Its candidate final remains unobserved in replay. Across the
39 replay-comparable draws both policies scored 32 exact.
[Archive metrics](queue-verifier-json-archive.metrics.json)

The [live metrics](queue-verifier-json-2026-12-04.metrics.json) reproduce
byte-for-byte offline. Independent grading of five typed answer fields and
a direct count of native admission checkpoints confirmed both panels.
The live export SHA-256 is
`9938b9ea2119207b31a284af48fff53f2fbc45d79b6bd8fc0c68e5bac7dc3482`.
