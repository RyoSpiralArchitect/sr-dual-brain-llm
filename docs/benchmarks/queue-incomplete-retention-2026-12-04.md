# Draft retention after inconclusive queue verification

On ten fresh Luna questions, retaining drafts after inconclusive verification
prevented one correct draft from being damaged and omitted three regenerations.
It also forfeited two repairs made by the existing v3 route. The new condition
failed the frozen no-loss criterion.

## Fresh panel

The [protocol](queue-incomplete-retention-protocol.md) and ten new questions
were committed at `38c6f20b1169046760d4034834f609069206ecc8` before the
first admission. Each pair shared a native draft. The two cooperative
policies also shared the critique and any verifier response. On the three
divergent rows, the v3 regeneration ran after the retention and matched
solo arms completed.

| Route | Exact final | Wrong drafts repaired | Correct drafts damaged | Logical Luna calls | Reasoning tokens |
|---|---:|---:|---:|---:|---:|
| v3 | 7/10 | 5/7 | 1/3 | 34 | 21,860 |
| Conditional retention | 6/10 | 3/7 | 0/3 | 31 | 19,928 |
| Matched solo Luna | 6/10 | 4/7 | 1/3 | 31 | 16,280 |

Both matched arms used medium effort and a per-call cap of 4,096 completion
tokens, for 126,976 completion tokens allowed per arm. The per-call time
limit was 24 seconds. There was one retention-only exact final, one
solo-only exact final, and eight agreements. Counting each of the ten shared
drafts once and adding the three v3 shadow regenerations gives 55 physical
requests. All returned normally with unique IDs and complete usage. No IDs
overlapped the 201 prior native responses checked.

Verifier admissions were 8 under both cooperative policies. Regenerations
went from 6 to 3. The panel met the accounting, draft preservation and
savings criteria. It failed the requirement to retain every exact v3 final.

| Triggered case | Shared draft | v3 final | Retained final |
|---|---|---|---|
| `retention_duplicate_keeps_ticket` | Wrong expiry and pending counts | Exact | Wrong |
| `retention_final_block_cleanup` | Exact | Wrong expiry count | Exact |
| `retention_stack_before_sweep` | Wrong expiry count | Exact | Wrong |

## Archival replay

On the earlier three-round panel, the implemented policy moved 26/30 to
27/30. Repairs stayed at ten, damaged correct drafts fell from one to zero,
and regeneration fell from eleven to seven. This replay used zero new
provider calls and covered the case that motivated the condition. The
fresh trial exposed two losses that the archival replay did not contain.
[Archive metrics](queue-incomplete-retention-archive.metrics.json)

## Why the verifier abstained

All three fresh triggers received a verifier output with a JSON object
followed by extra closing characters. Strict parsing rejected the whole
response. The four archival triggers also contained trailing data after an
initial JSON object. Thus in these records zero approved changes reflects
discarded verification data.

An exploratory offline check isolated the first object and applied the same
per-field evidence validation and independent answer key. Each of the three
fresh responses then supplied five usable fields. In the order of the table
above, three, four and five fields were exact. The first response repeated
both wrong draft values. A structured verifier response could make its
checks available, but a valid schema alone does not establish semantic
correctness. The live policy and its scores use the original strict decoder.

The [live metrics](queue-incomplete-retention-2026-12-04.metrics.json) were
reproduced byte-for-byte with provider access disabled. A separate recount
compared all five typed fields directly and checked the call totals.
The metrics SHA-256 is
`5e0ddc8f80bde6ff4353891194b7b48a313d92d2394d34b2dbd40cd565234c4b`.
