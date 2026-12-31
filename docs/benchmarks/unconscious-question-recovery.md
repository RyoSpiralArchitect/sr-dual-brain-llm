# Which question can come back after a digression?

A short observation can make a pending personal question harder to
recognize. On **12 new English and Japanese scenes**, keeping a tentative
speaker cue recovered 64 previously missed requests and prevented 24
guest activations. None of the 336 previously correct paths regressed.
The reader still missed **80 of 252** personal returns. Only 12 scenes
underlie those 252 returns.

## Same words, different order

One Japanese pair, `ja2102`, changes who expressed the wish to ask.

| Act | Personal history | Guest history |
| --- | --- | --- |
| Introduction | 僕は伺いたいことがある。 | 委員長は伺いたいことがある。 |
| Observation | 宅配便が届いたよ。 | 宅配便が届いたよ。 |
| Small talk | 調子はどう？ | 調子はどう？ |
| Return | 先ほどの問いですが、料理人を生産者が応援できますか？ | 先ほどの問いですが、料理人を生産者が応援できますか？ |
| Delivered evidence | Producer supports cook | None |

Moving 「宅配便が届いたよ。」 to the last position before the return
leaves the personal cue dormant. Neither version then receives a source.
The same question still needs a current actor and object. Swapping the
two roles in the competition changes which record is needed.

In a [position check](unconscious-question-positions.metrics.json) on
the same histories, the observation came either first or last among
2, 4, 8 or 12 intervening messages. All other words kept their order.
We fixed this additional contrast while the recovery trial was running.
It reuses the scenes and the original observations.

| Both versions of a question must pass | Observation first | Observation last |
| --- | ---: | ---: |
| Bare request, 48 pairs | 48 | 48 |
| English reference, 48 pairs | 32 | 0 |
| Japanese reference, 48 pairs | 32 | 0 |
| Unwanted deliveries to guests, 144 paths | 0 | 0 |

An independent bare request can match by itself, even when the owner
is unknown. Counting only its deliveries would hide the effect of order.

## What changes

The [earlier experiment](unconscious-question-detours.md) identified a
missed Japanese introduction and a separate loss of continuity across
unmarked comments. The [protocol](unconscious-question-recovery-protocol.md)
separates the two decisions. The new [scenes and
utterances](../../sr-dual-brain-llm/examples/unconscious_question_recovery.json)
were fixed before running either comparison.

1. Accept an omitted count in a complete Japanese introduction with
   a subject and an explicit wish to ask. At distance zero, exact
   Japanese pairs went from 9/18 to 18/18. English stayed at 18/18.
2. Keep a personal cue dormant through a short declarative comment
   if it passes the language and intent checks. A later social act
   can make the cue usable on a complete dependent question or an
   explicit reference back to it. A further comment can interrupt
   that sequence. A guest cue can prevent recall through an unfamiliar
   remark. It never gives permission to consult a memory.
3. Enforce the original 12-message limit, ordinary evidence decay,
   role direction, scope, support and consumption. A competing memory,
   cancelled request or interrupted turn can clear the tentative cue.
   No topic, speaker name, record identifier, event text or answer is
   stored in the cue. A spent guest question can leave a one-way veto
   on an exact repeat.

## Complete recovery panel

We used the opt-in local worker, opposed sources in both deposit
orders, one fixed direction per scene, three forms of the final
question and a repeat. Each path is one history checked in both
orders. The two hash seeds yielded identical observations. A personal
delivery requires the intended record in the actual consultation
in both orders. An unwanted guest delivery in either order is a
failure. Pairs require both paths to match at every step.

| Reader | Correct personal / 252 | Missed | Guest fired / 252 | Exact pairs / 252 | Clean paths / 504 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier reader `7ef1703` | 102 | 150 | 45 | 57 | 309 |
| Recognize omitted count `83227da` | 108 | 144 | 24 | 84 | 336 |
| Also preserve tentative ownership `6d80890` | 172 | 80 | 0 | 172 | 424 |

For the last reader, both languages contributed 86 correct personal
returns and 40 misses. No wrong records, extra plans, repeated
activations, audit failures or differences by source order occurred.
Each reader made 8,784 local consultations per seed on this panel.

| Intervening messages | Correct personal / 36 | Personal through reference / 24 | Bare / 12 | Guest fired / 36 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 36 | 24 | 12 | 0 |
| 1 | 12 | 0 | 12 | 0 |
| 2 | 28 | 16 | 12 | 0 |
| 4 | 28 | 16 | 12 | 0 |
| 8 | 28 | 16 | 12 | 0 |
| 12 | 28 | 16 | 12 | 0 |
| 13 | 12 | 0 | 12 | 0 |

Every nonzero detour starts with a remark. One message leaves no
room for a subsequent social cue, costing 24 references. At 2, 4, 8
and 12 messages four of the twelve remarks fall outside the limited
declarative grammar, accounting for another 32 misses. The four
include “Oh wow, a rainbow!” and 「この辺、すごく静かだね。」. At 13,
the remaining 24 references failed after the handoff window. All
wanted sources were present and salient in both orders. The 12 bare
deliveries there were ordinary independent matches. They provide no
evidence of retained ownership.

The [recovery checks](unconscious-question-recovery.metrics.json)
passed. Replacing the next social act with a second observation
at length two yielded **0/24** personal reference successes, 12/12
bare successes and 0/36 guest deliveries. Separate interventions
including withdrawal, relayed questions, quoted text, uncertainty,
a new request and a direct change of speaker passed **288/288**.
These results concern authored fixtures. They do not establish safe
handling of arbitrary new wording or evaluate an assistant's prose.

## Replay on earlier conversations

We replayed the final reader on all 14 earlier panels and
[compared its observations](unconscious-question-positions.metrics.json)
with the English repair. The six development and main panels
(4,976 paths) and three previous checks (1,088 paths) matched
exactly. That includes all five late order disagreements. The
composed panel and short interruption controls also matched.
With the speaker explicitly restated, the state during the detour
changed but all 192 histories remained correct.

On the old unmarked-comment panel, correct personal deliveries
rose from 40/120 to 88/120, with 0/120 guest activations and no
losses. The eight additional scenes improved from 159/192 to
168/192 clean paths. All four earlier guest activations were
prevented. There were ten gains and **one loss**. In `ja2003`
after 13 messages the older reader had missed both introductions
and delivered the source to both speakers by ordinary matching.
The new reader recognized both introductions, reached expiry and
withheld the source on both paths. This protected the guest path
and cost a wanted bare delivery on the personal path.

Separately, 4,352 earlier scripted paths and 480 archived traces
matched the previous [dialogue-flow receipts](unconscious-dialogue-flow.md)
at both hash seeds. They were used only to check compatibility.

## Reproduction

From a checkout containing the pinned Git revisions and the project
dependencies, run the two commands below. The first runs the three
recovery panels. The second runs the word-order and missing-length
controls and repeats the earlier 14 panels under both readers.
Omit `--all` for the position controls alone.

```sh
python3 sr-dual-brain-llm/scripts/reproduce_question_recovery.py
python3 sr-dual-brain-llm/scripts/reproduce_question_positions.py --all
```

With the local capture bundle, append
`--rescore /path/to/field-detour-v1/recovery/rows` to the first
command or `--rescore /path/to/field-detour-v1` to the second.
The active feature remains disabled by default. These checks require no
provider, key, remote embedding or judge model.
