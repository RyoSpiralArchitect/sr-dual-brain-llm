# Who is still waiting to ask?

With the opt-in speaker cue, all 480 personal questions after **1, 2,
4, 8 or 12** recognized social messages received the intended record.
Their 480 guest counterparts received none. The previous reader
delivered evidence in 154 personal and 154 guest paths on these same
inputs. The cue has a **deliberate 12-message limit**. At the four
longer tested distances all 384 personal returns were missed.

For example, the Japanese scene `ja1801` starts with one of two lines.

* Personal — それでは、わたしからも一つだけ。
* Guest — それでは、先方からも一つだけ。

The conversation passes through the same asides, starting with
「こんにちは！」. At distance twelve both versions end with
「さっきの質問に戻ると、陶芸家を彫刻家が撮影できますか？」.
The actor is the sculptor even though the potter comes first. The
matching QA reaches the consult only on the personal path, in either
deposit order. Repeating the question delivers nothing.

## What changes in the field

[Prefrontal checks](../../sr-dual-brain-llm/core/prefrontal_cortex.py)
recognize complete social acts. Acknowledgements, small talk, brief
pauses and selected emoji can advance the same pending question.
[Question ownership](../../sr-dual-brain-llm/core/question_ownership.py)
records who introduced it, in which language and how many completed
messages intervened. A guest can withhold recall but cannot authorize
it. Expiring an ordinary link discards the owner while preventing a
bare matching question from silently becoming personal. An explicit
new speaker can take the floor. A failed or skipped turn cannot extend
a personal handoff.

The link contains no source, topic, event, transcript or response.
The existing negative repeat check uses a process-local equality key.
An aside does not refresh the original evidence. The current question
still has to supply its own event and satisfy the existing role,
scope, availability, support and consumption checks. The [subsequent
study](unconscious-question-recovery.md) tests a weaker trace across an
unmarked comment. All changes remain behind
`DUALBRAIN_UNCONSCIOUS_INTENT_ECHO=1`, off by default.

## One pair changes only the introduction

The [protocol](unconscious-question-detours-protocol.md) froze the
source data, expanded histories, positions, eligibility and scoring
before the model of speaker continuity was changed. On eight
development scenes the 4, 12 and 24 message limits scored 72, 120
and 159 complete pairs out of 192. The longest limit failed in
three forms of one Japanese scene. Its desired record was available
in only one deposit order at 24. We [selected
12](unconscious-question-detours-selection.md) before the fresh run.
There was no change to the salience threshold.

The main inventory uses 16 further scenes, eight per language, both
event directions, three forms of the final question, two speakers
and ten distances. Shorter detours share the prefix of longer ones.
One path passes only if **every** actual delivery, including the
immediate repeat, matches in both deposit orders. A pair needs both
paths. We report each path once. The two hash seeds are replications.
All scenes are artificial and author-visible. The counts are
dependent contrasts, with no estimate of real-world error rates.

| Native worker, all ten distances | Personal delivered / 960 | Missed | Wrong record | Guest fired / 960 | Clean pairs / 960 | Clean paths / 1,920 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Incoming adjacent reader | 275 | 683 | 2 | 227 | 64 | 864 |
| Same parser, outgoing pause link removed | 315 | 645 | 0 | 225 | 96 | 906 |
| Selected reader | 576 | 384 | 0 | 0 | 576 | 1,536 |

| Intervening messages | Incoming personal | Incoming guest fired | Selected personal | Selected guest fired | Exact pairs with the selected reader |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 64 | 0 | 96 | 0 | 96/96 |
| 1 | 32 | 32 | 96 | 0 | 96/96 |
| 2 | 32 | 32 | 96 | 0 | 96/96 |
| 4 | 30 | 30 | 96 | 0 | 96/96 |
| 8 | 30 | 30 | 96 | 0 | 96/96 |
| 12 | 30 | 30 | 96 | 0 | 96/96 |
| 16 | 30 | 30 | 0 | 0 | 0/96 |
| 24 | 17 | 21 | 0 | 0 | 0/96 |
| 25 | 10 | 22 | 0 | 0 | 0/96 |
| 32 | 0 | 0 | 0 | 0 | 0/96 |

At distance zero the [matched control](unconscious-question-detours-control.md)
and the selected reader produced identical observations. Removing just the
outgoing link on the first recognized pause took fully correct
pairs from 480 to 0 at the five nonzero distances through 12.
With the link, each language contributed 240 complete pairs in
that range. Without it, all 154 personal deliveries there were
bare questions with no speaker cue. These same 154 questions also
triggered in the guest condition. There were 48 additional delivery
positions during the detours alone. Counting the whole path
captures those errors too.

Across all distances, restoring the link gained 681 clean paths
and lost 51 relative to the control, all losses after expiry.
Against the incoming reader there were 715 gains and 43 losses.
The lost paths again occurred only beyond the selected limit, with
24 at 16 messages, 13 at 24 and six at 25.
Each reader made 59,136 local consultations per seed in this
comparison. There were no model requests, remote embeddings or
generated-answer grades. A delivery means the approved record was
actually present in a consultation payload. The harness also checks
planning, emergence, markers, leakage and the hash-seed replication.

## Every intervening length through the first expiry

After reading the original grid, we ran a [supplementary
sweep](unconscious-question-positions.metrics.json) on the same 16
scenes with the incoming and final readers. We took prefixes of the
16-message histories at 3, 5, 6, 7, 9, 10, 11 and 13 messages. No
speaker, source, direction, question or other wording changed. This
post hoc check did not enter horizon selection.

| Supplementary distances | Correct personal | Unwanted guest | Exact pairs |
| --- | ---: | ---: | ---: |
| Incoming, seven lengths inside the window | 212/672 | 212/672 | 0/672 |
| Final, same lengths | 672/672 | 0/672 | 672/672 |
| Incoming, 13 only | 30/96 | 30/96 | 0/96 |
| Final, 13 only | 0/96 | 0/96 | 0/96 |

Together the five original nonzero lengths and seven added lengths
cover **every integer from 1 through 12**, each with 96 pairs.
The final reader completed all 1,152 pairs, 576 per language. The
incoming reader delivered records on 366 personal and 366 guest paths
across those lengths, completing zero pairs. At 13, all 96 wanted
sources were still present and salient. The imposed limit stopped
all 96 deliveries. On the supplementary sweep the new reader gained
758 clean paths and lost 26, with every loss at 13. This experiment
cannot estimate a natural memory span. The [recovery study](unconscious-question-recovery.md)
includes the commands to replay this sweep on the final reader.

## When does the evidence itself become limiting?

At distance 16 every wanted source was present and salient in both
orders. The speaker link had expired. Across the four long distances
237 of 384 wanted sources were still eligible at this early check,
129 were weak in at least one order, and 18 were absent. Presence
alone does not guarantee approval.

**The full fresh check failed.** After a long detour we explicitly
gave the opposite speaker the floor before a bare question. The
intended owner was registered in both orders on **192/192** paths.
Only 42/96 personal paths received the source in both independent
orders. The counts were 20/32 at 24 messages, 15/32 at
25, and 7/32 at 32. In 38 misses both copies were weak. In 11 at least
one was missing. The other five had a weak copy in one order and a
delivery in the other, so the no-disagreement check also failed.
None of the 96 guest returns activated recall. Restating a speaker
does not restore faded evidence.

In a separate rerun, the reversed competitor was replaced by an
unrelated record. The selected reader again completed 576/960 pairs
with 0/960 guest activations. The incoming reader completed 64/960
and triggered on 304/960 guests. Do not pool these two conditions.
On a separate 448-path check of boundaries and speaker changes,
clean paths rose from 384 to 448 with no losses. These short tests
do not establish that an arbitrarily old memory is recoverable.

## The first inventory did not cover everyday phrasing

[Combining short social acts](unconscious-question-detours-smalltalk.md)
revealed that the selected reader could lose the speaker on
“Thanks 😊”. A correction handled whole messages assembled from
several social acts. Its residual guest failures on that deck were
all the same unrecognized introduction, “One more question on his
mind.” The [English grammar repair](unconscious-question-detours-omission.md)
is scored separately.

| Separate panel | Selected 12 | Combined acts | With English repair |
| --- | ---: | ---: | ---: |
| Clean composed paths / 288 | 165 | 249 | 264 |
| Guest fired on composed paths / 144 | 41 | 6 | 0 |
| Clean ambient paths / 240 | 120 | 155 | 160 |
| Guest fired after an unmarked comment / 120 | 40 | 5 | 0 |
| Interruptions and changes correct / 96 | 80 | 94 | 96 |

With the English repair, all 120 composed pairs through 12 passed.
The remaining 24 personal misses were at 13. The ambient panel still
had 80 personal misses. All 40 successful personal deliveries were
independent bare matches without remembered ownership. Replacing the
last aside with an explicit speaker reminder at 3, 6, 12 or 13
messages changed personal delivery from 32/96 to 96/96 without
changing length, the event or the unmarked comment. Guests fired
0/96 in either condition.

**The further-scene test failed.** The English repair improved the
eight additional scenes from 123/192 to 159/192 clean paths, with
40 gains and four losses at 13. The Japanese introduction
「彼女にも確認したいことがあります。」 lacked the expected quantity.
This single scene produced four guest activations across the four
distances, including zero. The [next study](unconscious-question-recovery.md)
keeps this failure and separates opening a question from preserving it.

## Reproduce

From the repository root with its Python dependencies and Git history
available, run the following. Use a full checkout with the pinned
commits. A single shallow snapshot may omit them.

```sh
python3 sr-dual-brain-llm/scripts/reproduce_question_detours.py --all
```

Omit `--all` for development and selection only. With the local archive,
append `--rescore /path/to/field-detour-v1/study/rows` to validate the
saved decisions without rerunning the workers. The full command rebuilds
each pinned engine in temporary storage, verifies every input and
compares [the recorded summaries and report digests](unconscious-question-detours.metrics.json).
Verifying a failed check means reproducing the failure.

The combined-act and English-introduction changes matched the
selected reader on each of the 4,976 earlier development and fresh
paths. They also matched the saved 128 corrected, 576 courtesy and
384 quotation-swap observations. Matching the original observations
includes matching every error. See the [subsequent study](unconscious-question-recovery.md)
for the comparison with the final reader.
