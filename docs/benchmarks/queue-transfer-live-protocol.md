# Live Luna test of the five previously missed queue wordings

The [previous wording test](queue-wording-routing-2026-12-04.md) left five
equivalent questions on the coordinated fallback route. Treat all five as
development examples now. Preserve the earlier parser under its original
policy ID. Test its successor on the same fixed controls before calling Luna.

The original live run used `bounded-wording-v2-transfer`. The current service
and `--transfer --live` use the stricter group-scope check (v3). Scoring an
archived journal selects its recorded policy. The v1 shadow also uses its
original interpretation of group scope.

## Questions and arms

Freeze ten new, distinct event traces and their answers before the run. Five
use the previously missed wordings, one uses an independently written new
wording, two use already supported rules, and two use rules outside the local
interpreter (LIFO and expiration at group start). Each answer was checked
against a separate list-based queue evaluator. The grammar author did not
receive the new questions. Profile labels and answers are available only to
the scorer. The [fixture](../../sr-dual-brain-llm/scripts/queue_transfer_cases.py)
digest is `0fe6a0ba6c023ae2355dc2b28bbd2704841fca2d305442a9fd7f123e0bfec750`.

Generate one natural draft per question with `gpt-6-luna` and share it
across the arms. Cooperation obtains a native critique, applies the local
check when possible and uses the established verifier and regeneration route
when needed. Solo Luna gets one ordinary revision per admitted post-draft
cooperative call, always working from its last complete answer. Solo prompts
contain only the question, its own draft and generic revision instructions.
The final answer in that sequence counts, including a regression.

Both arms use explicit medium effort, at most 4,096 completion tokens
including reasoning, and 24 seconds per request. Match the number of calls
on each question. Record consumed reasoning, completion and input tokens
separately from those allowances. Use the original seeded schedule, two
questions per wave, one draw, no transport retries or continuations, and the
existing fatal-stop rule. Record truncated, expired and failed stages.

## Measuring the old route

Once both main arms finish a question, reapply the previous wording policy to
the same native draft and critique. If only the new policy reached a local
answer, run the old downstream path, including regeneration only if its
verifier and routing decision require it. If both use fallback, share the
observed downstream responses. Locally answered questions incur zero such
admissions. A missing comparison after a failure stays unobserved.

Count the two main arms and these extra measurement calls separately. One
shared draft, up to three further cooperative calls and an equal number of
solo revisions cost at most seven physical calls per question. Extra
measurement calls occur only on the two-call cooperative branch, where the
physical total is at most five. The ten-question upper bound remains 70.

## Readout and replay

Report exact final answers (all five typed fields), wrong drafts repaired,
exact drafts damaged, and paired gains and losses. A directional advantage
requires a complete cohort and more exact answers. Report verifier and
regeneration admissions for both queue policies and their differences,
using the observed old downstream route on comparable rows. Report skipped
or incomplete comparisons explicitly. These ten questions measure behavior
on the selected queue rules. The single independently written wording is
one observation of transfer beyond the five known phrasings.

Run once from a clean frozen commit. Store native requests and responses in
a new private directory. Verify the fixture digest, reproduced route,
requested budget and response identity before publishing aggregate metrics.

New runs also keep write-once files under `checkpoints/`, identified by
schedule index and call number. A `before` file records intent immediately
before transport. Without an `after` file, remote execution and billing
remain unknown. An `after` file records the native response or the observed
transport failure or cancellation. Each completed pair has a separate
`row` file, including a sibling that finished out of schedule order.
After interruption, inspect these files alongside the contiguous rows in
`journal.json`. The runner refuses to reuse that directory or retry its calls.

```sh
python tests/test_queue_wording_transfer.py --extended
python sr-dual-brain-llm/scripts/benchmark_queue_matched.py --transfer --live /private/path/new-run
python sr-dual-brain-llm/scripts/benchmark_queue_matched.py --score /private/path/new-run/journal.json
```
