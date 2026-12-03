# FIFO ties and timestamp-end expiry — 2026-12-04

On ten fresh questions, the expanded benchmark route repaired four of Luna's
five incorrect drafts and preserved all five correct ones. The previous route
repaired one and degraded one. Final exact answers increased from five to nine.
The new path needed 23 of the 34 observed Luna admissions.

## Replay of the two saved misses

Both original natural drafts came with an OK critique. The previous
experiment's native journal and prior metrics reproduced from the pinned bytes
before replay. No provider calls were made during replay.

| Saved natural case | Previous outcome | New result |
| --- | --- | --- |
| FIFO among tied jobs | The verifier confirmed a draft missing the first served job, `old`. | Restored `old` at the front, increased successes from 4 to 5, and changed ignored and pending from 1 to 0. |
| Sweep after the timestamp group | Regeneration corrected the served sequence but changed an already correct pending count from 0 to 2. | Changed only the draft's sequence to `priolatephaseaazfinal` and kept pending at 0. |

Across the archived natural cohort, exact finals rose from 8/10 to 10/10 and
repairs from 7/9 to 9/9. Required admissions fell from 23 to 20, omitting two
verifiers and one regeneration. The archived fixed cohort went from 17/20 to
20/20 exact, with all ten correct drafts preserved and all ten incorrect drafts
repaired. Its remaining seven admissions (four verifiers, three regenerations)
were unnecessary on the new path.

## Fresh Luna measurements

The [frozen protocol](queue-order-protocol.md) covers ten new event traces.
Six isolate or combine the new rules, two use existing rules, and two are
fallback controls. The fixed cohort supplies an exact draft and a one-field
error per question. The natural cohort shares one Luna draft and critique per
question across both routes. Both use the standard 24-second and 4,096-token
per-call limits. Call counts compare physical admissions on the previous route
with admissions required on the candidate path.

| Cohort and path | Exact finals | Wrong drafts repaired | Exact drafts degraded | Luna admissions |
| --- | ---: | ---: | ---: | ---: |
| Fixed, previous | 12/20 | 5/10 | 3/10 | 29 observed |
| Fixed, expanded | 18/20 | 9/10 | 1/10 | 8 required |
| Natural, previous | 5/10 | 1/5 | 1/5 | 34 observed |
| Natural, expanded | 9/10 | 4/5 | 0/5 | 23 required |

The six newly supported questions finished exact in all twelve fixed trials
and all six natural trials. In the natural cohort the new route gained three
repairs and preserved one correct draft that the previous route degraded.
Across the six newly supported questions, the route omitted twelve verifier
and nine regeneration calls in fixed trials and six verifier and five
regeneration calls in natural trials.

The rule that prefers the **last** inserted job remained on the shared
fallback. It accounted for both incorrect fixed finals, including one
initially correct draft, and the sole incorrect natural final. The other
fallback control sweeps before the first event at a timestamp and finished
exact in both cohorts on both routes. All fallback outputs were identical
between routes.

Each cohort met the frozen quality and efficiency criteria, with zero paired
exact losses, lost field repairs, incorrect local outputs or profile mismatches.
One baseline verifier in the fixed cohort and one baseline regeneration in the
natural cohort reached their deadlines. Both admissions and both trial outcomes
are included. Each natural question was sampled once.

## Reproduction

The frozen benchmark commit is `f81f771e74f4e06d5e43fd908612b79b604fa394`.
The fixture SHA-256 is `8538d7921388283be10dd6af24bac2bdbbf67f5f24a1e5db1cd2e8c7ff4515c0`.
Both fresh metric files and both previous metric files reproduced byte for byte
with provider transport blocked. The [previous report](queue-post-expiry-2026-12-02.md)
records the archived input hashes. Raw provider records stay private.

| Private artifact | SHA-256 |
| --- | --- |
| Historical replay | `ddfa0d9d331e9e96b944fc6e9f08c4e2ad6e547caf214808515a5ebbc88e0aa5` |
| Fixed journal | `47bed01c80a9df2a5096a1153c0a0af12612fa704e8cb5a61a9682a4e3c0bdbf` |
| Fixed metrics | `578337e491ab5dd251589ae63409e89a11dea94e3a06a79e76858a91893a18ea` |
| Natural journal | `acbea65929ba269f1581a3f26cf65377bac54a00b709c1be354c5078836a7a95` |
| Natural metrics | `1b9122ea0bff9a7cc5e17b3ce10b83c31bbf92318b11f4f78a0324503bf0eb49` |
