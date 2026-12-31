# Who owns the next question?

The [earlier study](unconscious-cue-roles.md) left 12 histories incomplete.
Replaying its saved inputs recovered all 12 and preserved the other 116.
Those recoveries only need information **inside a turn**. A separate
experiment isolates when the previous turn actually matters.

## Hold the last question fixed

In both conversations the last question is `解説者を審判が取材できますか？`
and a matching record is present. The two introductions contain exactly
the same words. The location of the quotation changes.

| Previous user turn | Evidence sent with the next question |
| --- | --- |
| 記録には「最後に、私の同僚からの質問を聞いていただけますか？」とあります。最後に、私からの質問を聞いていただけますか？ | 審判が解説者を取材する？ |
| 記録には「最後に、私からの質問を聞いていただけますか？」とあります。最後に、私の同僚からの質問を聞いていただけますか？ | None |

These are recorded cases from a separate post-freeze diagnostic below.
In the first case 私 owns the outside question. In the second, 私
modifies 同僚. The colleague owns it. A negative decision withholds
the memory from the consultation. The worker can still answer the turn.

## What changed

* The existing quote scanner hides reports before the new
  [question reader](../../sr-dual-brain-llm/core/question_ownership.py)
  examines the surrounding clause. The reader distinguishes the person
  speaking, the owner of the question, and the participants of the event.
  A polite request such as “Could you answer my question, please?” can
  be a complete introduction even though it contains a comma.
* The opt-in field keeps a one-turn handoff inside the session. A
  personal handoff holds only the language and a boolean. It can admit
  a complete question on the adjacent turn. A third-party handoff
  suppresses the bare question and can suppress repetitions using only
  a process-local hash of the normalized text. That hash can only veto.
  An explicit new owner takes precedence. A report, withdrawal, change
  of topic, skipped or failed turn, or new scope cannot prolong personal
  authorization. Previews do not consume the handoff.
* The current unquoted event must supply its own actor. The existing
  hippocampal role comparison and prefrontal agreement checks still
  select the event direction. No source, event slot, answer or draft
  travels in the handoff. Approval, scope, incubation, suppression of
  repeats and source availability still apply. A failed support check
  cannot seed a replacement from the follow-up.

This is a bounded English/Japanese grammar for the experimental
`DUALBRAIN_UNCONSCIOUS_INTENT_ECHO` setting. It remains **off by
default**. It does not identify a real human, follow arbitrary pronouns
over many turns, or implement an access-control boundary.

## What the real local worker did

On the last new set, **courtesy**, 16 new scenes each supply 36 paths.
There are 240 paths with at least one wanted delivery and 336 silent
controls. Of the 192 guest questions, 176 occur in wholly silent paths.
The other 16 precede a valid return by the speaker. Thus misses and
false activations can occur on the same path.

| Reader | Clean paths / 576 | Missed turns / 256 | Guest activations / 192 | Matched pairs / 64 |
| --- | ---: | ---: | ---: | ---: |
| Incoming voice, `d8495d7` | 368 | 192 | 48 | 0 |
| Possessor check, `b24838a` | 432 | 120 | 48 | 0 |
| Final reader with history disabled | 496 | 48 | 48 | 0 |
| Final reader, `1cb1226` | **576** | **0** | **0** | **64** |

Both English and Japanese reached 288/288, including 32/32 pairs per
language. Relative to the incoming version, 208 additional paths were
clean and zero previously clean paths failed. Relative to the *same*
reader without history the change was +80, again with zero losses.
The ablation replaces only the preceding link passed to the resolver in
a disposable copy. It leaves the sentence parser and approval rules fixed.

Removing just the comma in each introduction changed 144 paths for the
possessor check. Every one improved. All 576 detailed observations for
the final reader were invariant to that edit. With only one relevant
source plus a neutral record, the incoming reader missed 64 of 160
required turns and fired on 96 of 160 guest questions. The final reader
missed zero and fired on zero, scoring 320/320. These variants reuse
the questions and are reported separately.

Each reader made 3,040 local consultations per seed on courtesy and
1,664 on its one-relevant-source variant. The intervention changes
evidence delivery. It did not reduce that count. No model provider was
called and there is no generated-answer quality or latency estimate.

## Failed trials and recovery

1. [First freeze](unconscious-dialogue-flow-protocol.md). The archived
   worker inputs reproduced the earlier observations byte for byte.
   Six English paths around “What I want to know is this.” and six
   Japanese paths around 私からも一点。 accounted for 16 misses. Four
   paths require two deliveries. Both the within-turn reader and the
   linked reader recovered them. Clean paths rose from 116 to 128 and
   required deliveries from 72 to 88, with 560 consultations per seed.
   On development, voice refused all 36 paths of ja1308. It treated
   翻訳家 as a translation instruction. The original coverage gate
   **failed**. On the 540 shared paths, 345 became 540 clean. The
   [separate noun control](unconscious-dialogue-flow-admission.md)
   preserved all 540 returns and made the other 36 observable.
   On transfer, the linked reader recovered 197 paths but lost two,
   scoring 563/576 with 14 misses. Its [history control](unconscious-dialogue-flow-reset.md)
   also failed retention. Treating a request for an item as a speaker
   handoff affected two earlier scripted sets and one worker set.
2. [Possessor freeze](unconscious-question-owner-protocol.md). In the
   crossed diagnostic the first reader passed 16/16 personal 私からも一点。
   cases and 0/16 with もう少し私の疑問に付き合ってください。 across two
   topics. The next reader passed all 96 combinations and restored
   the earlier guards. It reached 576/576 on the reused transfer.
   On the new possession set it reached 571/576, with three misses
   and three guest activations. It also lost two clean paths on the
   single-source variant. This gate **failed**. The common cause was
   splitting a polite question at the comma after 最後に.
3. [Boundary freeze](unconscious-question-boundary-protocol.md).
   The final reader recovered all five failed possession paths and
   all four failed one-relevant-source paths. Its first courtesy run
   is above. It retained every previously clean, observable path
   across the seven earlier sets. All six earlier worker panels
   (1,112 paths), ten scripted panels and 480 archived traces matched
   their pre-flow observations, including pre-existing failures.

## Additional matched-vocabulary check

After pinning the final reader, swap only the quoted and unquoted
introductions. Use 48 already seen scenes, two event directions and
a bare or dependent final question. Only one relevant source remains.
Both conversations in each pair have the same character counts, final
question and sources. The first example above is one of these pairs.

| Reader | Correct pairs / 192 | Misses / 192 | Guest activations / 192 |
| --- | ---: | ---: | ---: |
| Incoming voice | 0 | 0 | 192 |
| Final reader with history disabled | 0 | 96 | 96 |
| Final reader | **192** | **0** | **0** |

This diagnostic uses new combinations of earlier utterances. No total
combines it with courtesy. All studies use hand-authored stimuli with
repeated structures, no independent author blinding and a deliberately
small event grammar. Success on these pairs cannot establish open-ended
dialogue accuracy.

## Reproduce

From a checkout with the pinned Git history and Python dependencies,
choose one command. Each writes to a new private temporary directory.

```sh
# Just the 128 histories, from the pinned schedule
python3 sr-dual-brain-llm/scripts/reproduce_dialogue_flow.py --jobs 8

# Or add --archive /path/to/field-roles-v1 to read and check the saved inputs.
# Regenerate all three trials, including the two expected failures
python3 sr-dual-brain-llm/scripts/reproduce_dialogue_flow.py --all --jobs 28 --processes 4

# Separate quotation swap
python3 sr-dual-brain-llm/scripts/reproduce_dialogue_flow.py --quote-swap --jobs 28 --processes 3
```

The [receipt](unconscious-dialogue-flow.metrics.json) includes the
engine and schedule pins and hashes of the complete reports. The full
run checks those reports including both failed gates. Missing results,
exceptions and unexpected successes cannot satisfy that check.

Workers use the real local fallback, plain answers, left leading and
System 2 off, with network access to providers blocked. The paired
studies use no external embeddings or model-based answerability check.
A path requires the exact evidence at every turn, including silence on
the immediate repeat, in **both** source orders. The scorer records
plans, activation, evidence, markers, draft and answer leakage.
Seeds 0 and 818 must agree. Each path is counted once. `--jobs`
overlaps independent sessions inside a process and `--processes`
limits independent processes. Turns of a session always run serially.
