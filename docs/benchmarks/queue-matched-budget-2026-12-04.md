# Queue orchestration and solo revision at the same Luna budget

The cooperative route answered **9/10** questions exactly. A single Luna model
iteratively reviewing its own work answered **5/10**. Each arm started from the
same four correct and six wrong drafts and used the same number of admissions
on every question. All four paired gains occurred on canonical queue rules.
The known-rule wording controls exposed the only remaining cooperative error.

## What was matched

The [frozen protocol](queue-matched-budget-protocol.md) compares the policy merged
in [PR #118](https://github.com/RyoSpiralArchitect/sr-dual-brain-llm/pull/118)
with ordinary self-refinement. For every critic, verifier or regeneration call
on the cooperative path, the baseline got a fresh revision call on its current
answer. The baseline received the question and generic revision instructions.
Six pairs used two calls per arm and four used four. The ten shared draft calls
bring the physical total to 46. Every request used `gpt-6-luna`, explicit
`medium` effort, a 4,096-completion-token ceiling and a 24-second deadline.

| Measure | Solo revision | Cooperative route |
| --- | ---: | ---: |
| Exact finals | 5/10 | 9/10 |
| Wrong drafts repaired | 1/6 | 5/6 |
| Correct drafts degraded | 0/4 | 0/4 |
| Admissions including shared drafts | 28 | 28 |
| Available completion tokens | 114,688 | 114,688 |
| Observed reasoning tokens | 20,142 | 21,143 |
| Observed completion tokens, including reasoning | 21,346 | 25,361 |
| Observed input tokens | 16,699 | 18,189 |
| Sum of serial stage times | 227.80 s | 216.39 s |

The cooperative arm used 1,001 more reasoning tokens (5.0%). It used fewer
reasoning tokens on two of its four paired wins. All 46 requests returned a
stop completion and usage record. The largest completion used 2,281 tokens.
No request hit its output ceiling or deadline. Each question was sampled once.
The ten questions cover eight distinct traces, including two wording pairs.

## Where the four gains came from

| Question group | Correct drafts | Solo exact | Cooperative exact | Calls per arm per question |
| --- | ---: | ---: | ---: | ---: |
| Canonical rule statements | 2/6 | 2/6 | 6/6 | 2 |
| Same rules reworded | 1/2 | 1/2 | 1/2 | 4 |
| Outside the interpreter's rule set | 1/2 | 2/2 | 2/2 | 4 |

On canonical rules the interpreter repaired all four wrong drafts using the
event trace and kept both exact drafts. Two of the four repairs followed an
OK critique. Solo revision fixed none of these four. Both arms repaired the
timestamp-group-start problem outside the interpreter's rule set.

Additional solo revisions could reverse an earlier answer. The first revision
degraded two initially exact fallback drafts, which the second revision
restored. On the timestamp-group-start problem the first revision fixed the
draft, the second made it wrong, and the third fixed it again. Grading used
the last complete answer on each path.

## Bottlenecks

| Cooperative stage | Admissions | Reasoning tokens | Serial stage time | Median per call |
| --- | ---: | ---: | ---: | ---: |
| Shared draft | 10 | 7,510 | 78.77 s | 6.59 s |
| Critic | 10 | 6,636 | 64.75 s | 6.49 s |
| Verifier | 4 | 4,965 | 50.98 s | 12.21 s |
| Regeneration | 4 | 2,032 | 21.90 s | 5.39 s |

**Rule wording determined whether the candidate could use its strongest check.**
The FIFO paraphrase triggered fallback. The verifier agreed with the draft's
wrong served sequence, success count and failure count. Regeneration still
reported five successful serves, against six in the trace. In the prespecified
offline replay, restoring the canonical wording while keeping that exact draft
and critique fixed repaired all four wrong fields. The same replay on the
timestamp-end paraphrase preserved its already exact draft.

Together those two paraphrases used two verifier and two regeneration calls,
3,229 reasoning tokens and 35.22 seconds of serial stage time. Both replays
returned a local answer. Handling these two known phrasings would have removed
those four calls on the recorded paths. Generalization to unseen phrasings
requires a new test.

**The verifier had the highest per-call latency.** All four fallback questions
required regeneration after verification. On the exact timestamp-end
paraphrase the verifier's response failed validation for all five fields.
On the group-start problem its supported correction helped repair the draft.
These two outcomes matter when deciding where a verifier call earns its cost.

**The critic was the largest stage after draft generation by total time.**
On just the six canonical questions it used 3,688 reasoning tokens and
37.02 seconds. All six final answers came from the local check. The current
route requires a valid native critique before it can act. The next comparison
worth running is a tightly scoped wording recognizer on unseen paraphrases
and near-miss rules. Bypassing the critic would need its own ablation.

## Reproduction

The [case and stage metrics](queue-matched-budget-2026-12-04.metrics.json)
include the revision sequence, paired grades and receipt-derived costs. The
provider journal stays private. Rescoring it with provider transport blocked
reproduced the published metrics byte for byte. A second readout counted 46
distinct returned response IDs and confirmed the per-question budgets.

| Artifact | Identifier |
| --- | --- |
| Frozen benchmark commit | `8fc63f1ddd528d1b72c65251c01bcfbba7b2d7e8` |
| Fixture SHA-256 | `8a530d8c998cdb5e3bb050db3ac4a4de5cfa70498c7ec00a776a8538dfcebda7` |
| Private journal SHA-256 | `73044dc8db711a2a926d9261a77d4d5fa91811716e6cf3b9f8fc09489d7315dc` |
| Published metrics SHA-256 | `d764d6ad6d7fd3d5f6c1647748cbe576197b1df4fd3b45542030e26dc42d21f1` |
