# Quoted withdrawals and the time course of recall

**Opt-in only.** A quotation is evidence of someone saying something.
The text outside the quotation can specify a different decision. The
controller now checks speaker and subject before reading stored QA. It
keeps one partial association, scoped to a single source. The option
remains off by default. See the [protocol](unconscious-cue-dynamics-protocol.md),
[measurements](unconscious-cue-dynamics-2026-12-30.metrics.json) and
[later two-order replication](unconscious-cue-order-2026-12-30.md).

## The 16 saved misses

The [earlier result](unconscious-intent-echo-2026-12-30.md) remains
unchanged. We verified the retained ZIP, recovered the literal questions,
roles and histories, and reproduced the original three-arm traces byte for
byte with the old controller. The archived replay then ran exactly those
480 intent branches. This is a regression test with known answers.

| Frozen intervention | Correct out of 480 | Restored quoted requests | Omissions out of 240 | False out of 240 | Early out of 208 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous intent | 459 | 0/16 | 18 | 3 | 4 |
| Speaker-aware quotation alone | 475 | 16/16 | 2 | 3 | 4 |
| Graded association alone | 464 | 0/16 | 16 | 0 | 0 |
| Both | 480 | 16/16 | 0 | 0 | 0 |

The quoted subset includes en11–en18 and ja11–ja18. The two independent
changes recovered different branches. The joint version improved 21 and
lost none. No original returned on a repeat. There were no unwanted
original answer markers in either worker input on any of its 1,168
controller turns. The two later revisions preserved all 480 decisions.

## A question can bring an idea close without releasing it

A new local clue contributes four units once. An intervening unrelated turn
or a duplicate costs one. Changing the source or scope prevents pooling.
An actual withdrawal clears the pending association before QA preparation,
including on the draft failure path. The original source remains available
to a later explicit request. An attributed report alone can age an unscoped
clue without voting. Unbalanced quotes and unresolved decisions abstain.

Seven units permit a proposal on a distinct clue. Source identity,
incubation, support and the ordinary routing checks still apply. A
successful release spends the cue. A withheld proposal is visible in the
trace. The numbers are activation units, with no probability interpretation.
The opt-in stdio metric `brain.unconscious.cue` exposes the event, previous
level, end level, peak and threshold without the topic, seed or source ID.

## First new transfer failed intake

We froze the four controllers before writing the 32 scenes. Each
[scene](../../sr-dual-brain-llm/examples/unconscious_cue_dynamics.json)
had two real deposits, one neutral detour and 44 branches. The policy
saw only the utterances. Each branch forked the initial field, ran its
prefix and asked the same final question twice. The fixture and scorer
were frozen at `886f456` before execution. Both hash seeds failed ja35
at setup in every arm. One descriptive passive, `忘れられた銀杏の根付`,
was interpreted as a request to forget. This left 22 wanted and 22
unwanted decisions missing. No replacements enter the comparison.

| Jointly observed 31 scenes | Correct out of 1,364 | Missed out of 682 | Wrong source | False out of 682 | Both sides of a speech pair | All six timing contrasts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous intent | 1,033 | 283 | 30 | 18 | 24/124 | 0/31 |
| Quotation alone | 1,139 | 181 | 30 | 14 | 76/124 | 0/31 |
| Association alone | 1,109 | 242 | 1 | 12 | 24/124 | 23/31 |
| Both | 1,240 | 114 | 1 | 9 | 75/124 | 23/31 |

There were 969 distinct endings in the observed subset, 1,000 planned.
The joint arm improved 212 decisions and lost five against the baseline.
English omissions fell from 147 to 41 and false deliveries from seven
to three. Japanese omissions fell from 136 to 73 and false deliveries
from 11 to six. All four policy arms had byte-identical role observations
across hash seeds. They are paired contrasts within scenes.

A useful interaction appeared when a second clue followed a **reported**
cancellation. Quotation alone recovered 1/31, association alone 0/31,
and both together 27/31. A **direct** cancellation followed by the same
last clue yielded no original QA in 31/31 joint branches. None of the
1,674 history turns or 1,364 repeats in that arm delivered evidence.
All 4,402 event sequences and routing layers agreed. Nine unwanted
original answer markers reached the consult. No scripted reply leaked.

Four of the five lost correct decisions concerned the two senses of
“felt”. The last was a Japanese retraction of a quoted directive. Every
positive nested-quotation probe failed. Handwritten refusals accounted
for six false activations. These failures motivated a new independent
trial with the two deposit orders crossed within each scene.

### Separate intake diagnostic

Before grading the first observations, we specified two further checks
on ja35. The original joint policy scored 34/44 with only the source it
actually accepted. Replacing just `忘れられた` with `見つかった` in the
rejected source restored the second deposit and yielded 40/44.
The question strings and expected roles were unchanged. The diagnostics
are excluded from the table. The failed pairing, residual errors, losses,
and downstream context failures keep this study below its gate.

The [reproduction instructions](unconscious-cue-order-2026-12-30.md#reproduction)
cover the replay, diagnostics and the two later studies.
