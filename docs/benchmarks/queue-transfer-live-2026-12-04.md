# Five recovered queue wordings in a live, matched Luna comparison

On ten new event traces, the extended cooperative route repaired **4/4**
wrong Luna drafts and kept **6/6** correct ones. Solo Luna started from the
same drafts, repaired **0/4** and kept **4/6**. Both arms used 23 calls and
had the same completion-token allowance on every question.

## Paired results

| Measure | Solo revision | Extended cooperation |
| --- | ---: | ---: |
| Exact final answers | 4/10 | 10/10 |
| Initially wrong drafts repaired | 0/4 | 4/4 |
| Initially correct drafts damaged | 2/6 | 0/6 |
| Calls including the ten shared drafts | 23 | 23 |
| Available completion tokens | 94,208 | 94,208 |
| Consumed reasoning tokens | 9,791 | 9,908 |
| Consumed completion tokens including reasoning | 10,661 | 12,217 |
| Input tokens | 12,734 | 14,124 |
| Sum of serial stage times | 106.60 s | 109.37 s |

Both arms used `gpt-6-luna` at medium effort, 4,096 completion tokens and
a 24-second deadline per call. Eight pairs used two calls per arm, one used
three and one used four. Six questions were correct only under cooperation.
Zero were correct only under solo revision. The difference in consumed
reasoning was 117 tokens across the ten questions. [Frozen protocol](queue-transfer-live-protocol.md)

| Rules on the new trace | Questions | Exact shared drafts | Solo exact | Cooperative exact |
| --- | ---: | ---: | ---: | ---: |
| Five previously missed wordings | 5 | 3 | 2 | 5 |
| Independently written FIFO wording | 1 | 0 | 0 | 1 |
| Already recognized controls | 2 | 2 | 1 | 2 |
| Unsupported LIFO or group-start rules | 2 | 1 | 1 | 2 |

On the five target wordings, the checker corrected two drafts and returned
the three exact drafts byte for byte. It also corrected the served sequence
for the independent wording, “whichever tied job was enqueued earliest among
those still pending.” These six questions used the local check after the
native critic. Of the two unsupported questions, coordinated fallback
repaired the LIFO answer and retained the correct group-start answer.

## Measured verifier and regeneration savings

On the six questions newly eligible for a local answer, we actually ran
the previous policy's downstream path after sealing the two matched arms.
The inputs were the same native draft and critique. The other four questions
shared the same route under both queue policies.

| Stage across ten questions | Previous cooperation | Extended cooperation | Calls saved |
| --- | ---: | ---: | ---: |
| Verifier | 8 | 2 | 6 |
| Regeneration | 6 | 1 | 5 |
| All cooperative calls including drafts and critics | 34 | 23 | 11 |

The previous policy reached 9/10, repaired 3/4 wrong drafts and retained all
six correct drafts. On `transfer_backward_arrival` its verifier marked every
field confirmed and kept a draft with the wrong served sequence and three
wrong counts. The extended checker replayed insertions in written order
across backward timestamps and corrected all four fields. That question
saved one verifier call. The old route had already skipped regeneration.

The live experiment made 47 physical calls. The two matched arms accounted
for 36, sharing ten drafts. The additional 11 old-policy measurements used
7,764 reasoning tokens and 81.74 seconds of summed stage time. All 47
responses had distinct IDs, stop completions and usage records. The sums
measure serial model work. The experiment ran two questions concurrently.

## Reproduction and scope

The questions, grammar and budget were frozen before the first request.
There was one draw per question. All traces are new, while five intentionally
reuse known wordings. One independently written wording provides a single
transfer observation. On the original fixed panel the extended grammar
recognized 11/11 equivalent forms, including the five old abstentions.
It abstained on all 10 original unsupported changes and 12 additional
near-miss controls. The two distinct supported rules kept their own answers.

The private provider journal reproduced the [published metrics](queue-transfer-live-2026-12-04.metrics.json)
byte for byte with provider access blocked. Independent checks on the raw
receipts and five-field outputs reproduced the call counts and grades.

| Artifact | Identifier |
| --- | --- |
| Frozen run revision | `df33cd43e2cbf2d5bd8481c83e51936c588a957f` |
| Fixture SHA-256 | `0fe6a0ba6c023ae2355dc2b28bbd2704841fca2d305442a9fd7f123e0bfec750` |
| Private journal SHA-256 | `3607692327a153278ff4efc64746dacd77451f403c1eecf951396bcd75cceb53` |
| Published metrics SHA-256 | `fc5b4b396d682f4fff98828f84cacdcf213fcb7fec8db6b2655ce2bc6dc530d8` |
