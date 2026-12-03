# Queue orchestration at a matched Luna budget

Compare the queue policy merged in [PR #118](https://github.com/RyoSpiralArchitect/sr-dual-brain-llm/pull/118)
with single-model iterative self-refinement. Measure the incremental value of the
critic, executable queue rules and coordinated fallback given the same initial
answer and inference allowance. Freeze this protocol, the cases, scoring code
and runner in a clean commit before calling the provider.

## Matched arms

Generate one natural Luna draft per question. The cooperative arm follows the
merged queue policy with its native critic and runs a verifier and regeneration
only when its route requires them. Give the baseline the same shared draft and
one generic review-and-revise call for each admitted post-draft cooperative
call. Each revision receives the question and the baseline's current answer.
Keep the latest complete revision. Use the existing answer when a revision
fails. The choice uses completion status only. The baseline receives no critic
output, rule label, trace interpreter, answer key or signal about correctness.

Both arms request `gpt-6-luna` at explicit `medium` reasoning effort, with
4,096 maximum completion tokens and a 24-second deadline per call. Check every
admission against its wire request. For a question using *k* calls per arm,
the allowance per arm is *k* × 4,096 completion tokens and *k* × 24 seconds
of call time, including the shared draft. Each arm has at most four calls.
Count the draft once in each arm's comparison and once in the physical total.
There are at most seven physical admissions per question and 70 in the run.

This matches available inference, conditional on the cooperative arm's routing
decision. The baseline spends the same number of calls and may choose different
amounts of reasoning within each allowance. Extract actual reasoning, completion
and input tokens from usage receipts. Reasoning tokens are included in completion
tokens. Mark missing usage explicitly, including for cancelled calls. Stage
latency sums describe the serial work along a path. The two arms share a draft,
and requests for different questions can overlap.

## Frozen cases and execution

Ten questions cover eight distinct event traces. Six questions use supported
rules in their canonical wording. Two rephrase a canonical question while
keeping its trace and correct answer. The last two use genuinely unsupported
rules, selecting the last pending insertion in a tie or sweeping before a
timestamp group. These controls distinguish new semantics from phrasing
that prevents the interpreter from recognizing familiar semantics. Each
wording gets its own natural draft. Comparisons within a wording pair are
descriptive.

Run one draw per question in the existing natural-cohort schedule (seed 1201,
two questions per wave). Use each response once and disable retries and
continuations. Establish the candidate's budget before running that question's
baseline. This fixed order also limits the interpretation of timing differences.
Preserve partial results and deadlines. Halt after the current wave on a fatal
provider or budget error. Never replace failed pairs. Keep raw requests and
responses in a new owner-only directory.

## Readout

For each arm report final exact answers, initially wrong drafts repaired, and
initially exact drafts degraded. List paired gains and regressions and retain
invalid or unavailable answers in the denominator. A directional accuracy
advantage requires a complete matched run and more exact finals. Report gains
and losses even when the two accuracies tie. These ten questions form a
diagnostic sample.

Use the following measurements to identify bottlenecks.

* Count recognized questions, route decisions and remaining errors by group.
  Compare the two pairs of identical traces across wordings. After live scoring,
  replay each paraphrase's recorded draft and critic with its paired canonical
  rule statement. Record whether the local check would return an exact answer
  and which downstream calls that would omit. This diagnostic uses the known
  pairing and measures the effect of the phrasing on the local check.
* Separate shared draft cost from critic, verifier, regeneration and baseline
  revision costs. Report stage calls, measured reasoning tokens with coverage,
  and observed latency. Identify the largest stage and where fallback added calls.
* Compare each draft with both final answers. Inspect any regression, failed
  stage or reversal across consecutive baseline revisions, and distinguish
  the recorded decision from a hypothesis about its cause.

Verify frozen fixture and journal hashes, reconstruct the routes and matched
requests, and reproduce the metrics byte for byte with provider access blocked.

At the frozen revision `8fc63f1`, the commands below use exact rule wording.
On the current branch, add `--exact-rules` to the live command to reproduce
that policy. The live default now checks equivalent wording. Scoring reads
the policy recorded in the journal and uses the original policy for journals
from the frozen revision. See the [wording experiment](queue-wording-routing-2026-12-04.md).

    python sr-dual-brain-llm/scripts/benchmark_queue_matched.py --live /private/path/new-run
    python sr-dual-brain-llm/scripts/benchmark_queue_matched.py --score /private/path/new-run/journal.json
