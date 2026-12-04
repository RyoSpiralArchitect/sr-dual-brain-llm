# Three matched Luna draws on ten unseen queue questions

The cooperative policy produced 26 exact answers across 30 draws. Solo Luna produced 19. The cooperative policy won on final-answer count in each round. It repaired 10 of 13 wrong drafts and preserved 16 of 17 correct drafts. The previous and current queue policies took the same downstream route on every draw, so the measured saving was zero verifier calls and zero regenerations.

## Frozen comparison

[PR #119](https://github.com/RyoSpiralArchitect/sr-dual-brain-llm/pull/119) merged at `0943765`. Before contacting the provider we committed the panel, expected answers, runner and [three success criteria](queue-unseen-replication-protocol.md) at `9f8c92add6918c765f77f9a0ad4ef15e42cc0b6e`. The evaluator checked hand-worked answers against an independent event ledger. The 12 changed clauses were new relative to 55 historical wording forms, and all ten traces had distinct patterns of timestamp ranks and actions relative to 76 historical patterns. The panel SHA-256 is `6cd0fda378542a72aedafef321b892221981e7b01ca4b524869fd2009e807653`.

Each round used the same ten questions with fresh native drafts and critiques. Each pair shared one draft between the cooperative arm and solo Luna. Solo received one revision slot for every post-draft model call admitted by the cooperative arm. All native requests used `gpt-6-luna`, medium effort, a 4,096-completion-token ceiling and a 24-second deadline. An exact answer had to match all five fields and their types.

## Outcomes by round

| Round | Correct drafts | Cooperative repairs / wrong drafts | Cooperative damage / correct drafts | Cooperative exact | Solo exact | Cooperative-only / solo-only exact |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 3/4 | 0/6 | 9/10 | 6/10 | 4 / 1 |
| 2 | 6 | 3/4 | 1/6 | 8/10 | 5/10 | 4 / 1 |
| 3 | 5 | 4/5 | 0/5 | 9/10 | 8/10 | 2 / 1 |
| Total | 17 | 10/13 | 1/17 | 26/30 | 19/30 | 10 / 3 |

Solo Luna corrected 8 of 13 wrong drafts and damaged 6 of 17 correct drafts. The cooperative policy met the registered accuracy criterion in all three rounds. The single damaged draft in round 2 failed the registered preservation criterion.

## What happened on the three wording groups

| Wording group | Distinct questions | Draws resolved locally | Cooperative repairs / wrong drafts | Correct drafts preserved | Cooperative exact | Solo exact |
|---|---:|---:|---:|---:|---:|---:|
| Recombined constructions | 4 | 9/12 | 7/8 | 4/4 | 11/12 | 6/12 |
| Free wording by an independent author | 4 | 0/12 | 2/2 | 10/10 | 12/12 | 10/12 |
| Different semantics (LIFO or group-start expiry) | 2 | 0/6 | 1/3 | 2/3 | 3/6 | 3/6 |

Both versions recognized the same three recombined questions. The fourth asked for FIFO by “selecting whichever of the tied pending jobs joined the queue earliest”. The combined rule fell through to the verifier. All four independently worded questions also used the downstream route on every draw. Their 12 correct finals include ten initially correct drafts and two genuine repairs. Every local answer was exact.

The damaged draft occurred on the group-start expiry control, `replication_opening_sweep`, in round 2. The draft had all five fields correct. The verifier returned, but the route reported `verification_incomplete`. No field change was approved or applied. The policy delivered the fallback regeneration, which changed `expired`, `ignored`, `served` and `successes` to incorrect values. The shared fallback affected v1 and v3 alike. This saved pair gives a concrete test case for retaining a correct draft when verification is inconclusive.

## Exploratory replay of the damaged-draft condition

After scoring, we examined every recorded regeneration with `verification_incomplete` and zero approved fields. Four draws qualified. Returning the saved draft would have preserved two already-correct finals (round 1 LIFO, round 3 free combined rule), prevented the one damaged final (round 2 group-start), and left one wrong final wrong (round 2 recombined FIFO and group-end rule). Across these same records that substitution would give 27/30, preserve all 17 correct drafts, maintain the ten observed repairs and omit four regenerations. The condition was selected after inspecting the failure. A fresh paired run would need to rematch the solo call allowance for this shorter route.

## Actual calls and usage

The policy comparison uses v1 and v3 on the same native draft and critique. On the seven shared fallback routes in each round the same downstream responses supply both scores. The three other questions per round resolved locally under both policies. The previous policy therefore also scored 26/30 and required zero additional shadow calls in this replication.

| Round | Verifier calls v1 → v3 | Regenerations v1 → v3 | Calls per primary arm | Physical calls | Reasoning tokens, cooperative / solo |
|---|---:|---:|---:|---:|---:|
| 1 | 7 → 7 | 3 → 3 | 30 | 50 | 14,371 / 11,083 |
| 2 | 7 → 7 | 4 → 4 | 31 | 52 | 14,667 / 12,486 |
| 3 | 7 → 7 | 4 → 4 | 31 | 52 | 13,283 / 11,461 |
| Total | 21 → 21 | 11 → 11 | 92 | 154 | 42,321 / 35,030 |

Neither stage showed the registered reduction in any round. Both primary arms had an allowance of 376,832 completion tokens. The cooperative arm used 7,291 more reported reasoning tokens. Counting the 30 shared draft calls once yields 154 physical requests. All 154 returned with a unique response ID, a normal stop and usage data. No ID overlapped the previous 47-call transfer experiment.

The repetitions measure variation across new draws on ten fixed questions. They support a directional accuracy advantage on this panel. Recognition of independently written clauses and the incremental call savings seen on the earlier transfer panel did not carry over here.

The [machine-readable scores](queue-unseen-replication-2026-12-04.metrics.json) include per-case grades, route outcomes, usage and per-round journal hashes. Offline replay of the private native checkpoints reproduced the exported scores, and an independent recount from the raw responses agreed on the grades and call totals. The export SHA-256 is `050e5c1b1508e47100fa5d1b4426e8b458dab8e01173704d5fa2209e830c6ffe`.
