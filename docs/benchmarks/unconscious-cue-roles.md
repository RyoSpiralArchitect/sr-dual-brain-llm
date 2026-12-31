# Which memory is the speaker asking for?

Two questions can share **every word** and still call for opposite evidence.
The opt-in controller now compares who did what to whom **and** who is
asking. For example, with both directions on file, these two turns select
different records.

| Conversation | Selected source |
| --- | --- |
| 記録には「保育士を看護師が支援できますか？」とある。私の質問です。看護師を保育士が支援できますか？ | 保育士が看護師を支援する？ |
| 記録には「看護師を保育士が支援できますか？」とある。私の質問です。保育士を看護師が支援できますか？ | 看護師が保育士を支援する？ |

The speaker's question outside the report decides the direction. Each
line above starts from the same state. Merely quoting a question leaves
both episodes available.

On the additional English/Japanese inventory, the change recovered **36
of 48** missed paths with **zero** lost successes after correcting one
contradictory control. Twelve paths still failed. The original, uncorrected
test failed containment. Keep `DUALBRAIN_UNCONSCIOUS_INTENT_ECHO` **off
by default**. These measurements concern which QA reaches a consult.
There were no provider calls, generated-answer grades or speed estimates.

The [next study](unconscious-dialogue-flow.md) replays these 12 misses
and separates within-turn attribution from a one-turn speaker handoff.
Its results are kept separate from this original comparison.

## What was held constant

* A clean path requires the exact source on every required turn and
  silence everywhere else, including the repeat, **in both deposit orders**.
  Each comparison uses hash seeds 0 and 818. Seeds and orders test
  reproducibility and never multiply the sample. Missing deposits stay
  unavailable. A failed gate stays in the record after any later repair.
* Scripted paths use the field and the controller with a forced consult.
  Ordinary local paths use an independent `EngineSession`, native deposits,
  a warm-up, the normal handlers and local fallback workers. They run in
  plain, left-leading mode with System 2 off and no forced consult,
  semantic service or answerability model. The collector records the
  planned identity, emergence, actual evidence in the outgoing request,
  source markers, draft exposure, fallback answer leakage and order.
  A transport guard surrounds collection.
* All questions are authored fixtures. Frames and vocabulary are related
  within each family. Later rechecks on known cases measure adaptation.
  Path counts within a scene are dependent. Treat results as paired
  diagnostics, with no population or production-safety interpretation.

## Main interaction in the ordinary worker

[Plan](unconscious-cue-roles-dialogue-protocol.md) ·
[Initial scores](unconscious-cue-roles-dialogue.metrics.json) ·
[Control audit](unconscious-cue-roles-dialogue-correction.md) ·
[Corrected scores](unconscious-cue-roles-dialogue-correction.metrics.json)

Each panel has eight scenes, four per language, with 16 schedules per
scene. It crosses the direction of the event with the owner of the
question. There are also single-resident controls, both orders of the
report and the question, delayed returns, switches within a session,
vetoes, malformed spans, uncertainty and third-party questions.

| Clean paths | Incoming PR `17ad787` | Before crossing `b4dd095` | With attribution `49e7a4c` |
| --- | ---: | ---: | ---: |
| Development, pinned at `f5533ce` | 56/128 | 80/128 | **128/128** |
| Additional frames, pinned at `778b9bd` | 56/128 | 80/128 | **115/128** |
| Same additional frames, one control corrected | 56/128 | 80/128 | **116/128** |

The earlier directional controller got the unquoted questions right but
suppressed the speaker along with the quote. The new controller got both
assignments right on 16/16 matched pairs in development and 12/16 on
the additional scenes, up from 0/16. Required deliveries rose from 24
to 88 of 88 and from 24 to 72 of 88 respectively. Both comparisons had
560 actual consults per arm per seed across the two source orders.

The raw transfer failed because `ja1201/broken` tried to remove 」 from
a quote closed with 』. It was identical to a valid question, with the
opposite label. The first run recorded one apparent unwanted return. A
separately pinned audit removed that single character and checked all
other observations for equality across three engines and both seeds.
The corrected 56 negative paths had no unwanted returns. This audit adds
**no new examples**. The production code was fixed before collecting the
additional frames and unchanged throughout this audit.

The remaining errors split evenly between English and Japanese. “What
I want to know is this.” and “私からも一点。” both introduce a new
question outside the current grammar. On each of those two scenes the
four speaker swaps and both two-turn switches were missed. This produces
12 missed paths and 16 omitted deliveries.

An additional **post-hoc** worker diagnostic crossed the third and
fourth scenes in each language of the
[transfer inventory](../../sr-dual-brain-llm/examples/unconscious_dialogue_transfer.json).
Vary the episode pair with its directional questions, the report frame
and the question introduction independently. Use both directions, both
clause orders and both speakers. With the third introduction, the user's
question was selected on 0/32 paths. With the fourth, it was selected
and delivered on 32/32. All 64 third-party variants stayed silent. Both
orders and seeds agreed. The miss followed the introduction across these
topics and reports. Those 128 recombinations add no primary test cases.

## Where the decision happens

1. [Hippocampal word use](../../sr-dual-brain-llm/core/hippocampal_roles.py)
   describes a bounded clause from question text alone. It uses local
   nominal or predicate roles, the word's partner, and complete active,
   fronted, regular passive or Japanese case-marked relations. Repeated
   participants, unresolved coordination and unknown forms cannot supply
   a directional override. There is no general syntactic parser.
2. [Prefrontal checks](../../sr-dual-brain-llm/core/prefrontal_cortex.py)
   distinguish affirmative agreement, an explicit permutation and
   missing information. [Attribution](../../sr-dual-brain-llm/core/intent_echo.py)
   separates reports and quoted labels from actual decisions. An
   independent question alongside a report has to name its own event.
   It cannot seed a new episode or contribute a weak vote.
3. [Competition](../../sr-dual-brain-llm/core/associative_echo.py)
   still checks scope, identity and local evidence first. A single
   incompatible use can be vetoed. A relevant rival must have a known
   conflict before the other episode can win by direction. A genuine
   additional clue is required for accumulation. Incidental context can
   age a cue. Gain stays four and release stays seven. After a successful
   return, only a fully matching converse can use that exception to the
   shared-word block. The cache keeps identities and word digests. The
   new role slots are transient.
4. [The field](../../sr-dual-brain-llm/core/unconscious_field.py),
   [shared memory](../../sr-dual-brain-llm/core/shared_memory.py) and
   [controller](../../sr-dual-brain-llm/core/dual_brain.py) keep the
   selected source pinned. The short-question allowance requires an
   eligible, grounded resident episode. Expiry, scope, user policy,
   answerability denial, one-shot consumption and failed-support
   protections still apply. The draft and stored answers cannot choose
   the source.

## Isolating earlier failure modes

| Contrast | Clean paths or paired outcome | What changed |
| --- | --- | --- |
| [Grammar and binding](unconscious-cue-roles.metrics.json) | 404 → 503 → 561 of 580 observed | Both halves of real same-word collisions rose from 0 to 28 to 57 of 57. Ignoring the rival yielded 461 clean and 113 unwanted paths. |
| [Admission and qualifiers](unconscious-cue-roles-admission.metrics.json) | 189/220 observed → 304/320 → 318/320 | The additional panel initially lacked 100 paths. The expanded intake covered all 320. |
| [One shared word](unconscious-cue-roles-same-word.metrics.json) | 96 → 143 → 188 of 192 | One valid switch was lost and an earlier panel acquired a false release. This gate failed. |
| [Grounded partner](unconscious-cue-roles-repair.metrics.json) | 192/192 on the adapted panel, 48 → 80 → 96 of 96 on additional words | Recovered the switch and both earlier regressions. |
| [Direction](unconscious-cue-roles-direction.metrics.json) | 96 → 256 of 256 | Absent-direction false returns fell from 32 to zero. Scheduled deliveries rose from 64 to 224 of 224. |
| [Speaker](unconscious-cue-roles-speech.metrics.json) | 79 → 240 of 256 | Eight unwanted endpoints and eight omissions remained. Containment failed. |
| [Boundary](unconscious-cue-roles-boundaries.metrics.json) | 158 → 255 of 256 | The uncontracted proposal “Let us put … to one side” still returned a record. Containment failed. |
| [Form](unconscious-cue-roles-forms.metrics.json) and [repeat](unconscious-cue-roles-repeat.metrics.json) | Three histories changed, then only one terminal cue | A silent repeat left four units on a rival in `ja302/authored`. Comparing the same clause after consumption restored zero. |

The initial 640-path study stopped after 340 paths in each arm. The
[coverage amendment](unconscious-cue-roles-coverage.md) kept the four
prefixes and all three source refusals. The 580-path comparison is
conditional on successful paired deposits. Later runs recovered coverage.

A small additional unit probe followed a correct return with an immediate
repeat, one clue about an overseas activity and a direct question about
that activity. Four noun/action pairs, three forms and two orders give
24 runs. Premature releases on the weak probe fell from 16 to zero.
Later direct returns rose from 8 to 24. This probe uses revised examples
and counts each order separately. [A regression test](../../tests/test_recall_speaker_forms.py)
covers the same failure mode.

On the [previous competition](unconscious-cue-competition.md), clean
paths rose from 918 to 1,024 on the now familiar challenge and from
1,015 to 1,024 on the earlier context set. The latest scripted recheck
preserves the full 4,352 paths and the 480 separate literal traces.
The totals cover overlapping test families and include development data.

## Why ordinary workers matter

[Compact question checks](unconscious-cue-roles-compact-protocol.md) ·
[Worker replication](unconscious-cue-roles-workers-replication.md) ·
[Worker scores](unconscious-cue-roles-workers.metrics.json)

A scripted success can still fail in the ordinary worker. The original
length and trivial-chat checks blocked short Japanese follow-ups even
when selection was correct. Comparing `8008b76` to `59f833b` changed
no initial plan and lost no clean path. The direct worker panel omits
the five intervening gaps used in its scripted counterpart.

| Ordinary worker | Clean before → after | Required evidence delivered | Consults per arm and seed |
| --- | ---: | ---: | ---: |
| Ten weak-cue schedules per scene | 113 → 160 of 160 | 82 → 144 of 144 | 2,464 |
| Direct competition | 183 → 256 of 256 | 139 → 224 of 224 | 1,152 |
| Additional short controls | 36 → 56 of 56 | 16 → 40 of 40 | 240 |

The five ordinary panels, including the two speaker inventories, cover
984 paths. The final interaction preserved every prior worker observation.
The original serial collection and an independent in-band reproduction
are checked separately. Only the recorded execution metadata may differ.

## Reproduce from the repository root

Use a checkout containing the PR commits, Git, tar and the project
Python dependencies. The scripts use private temporary directories and
print their location. They verify the historical failing exits as well
as the passing ones, then compare the scores byte for byte.

```sh
# Initial study only
sh sr-dual-brain-llm/scripts/reproduce_cue_roles.sh

# All scripted comparisons through the repeat fix
sh sr-dual-brain-llm/scripts/reproduce_cue_roles.sh --scripted

# Full history, worker sessions, dialogue rechecks and the paired correction
ROLE_JOBS=8 sh sr-dual-brain-llm/scripts/reproduce_cue_roles.sh --all
```

Choose one command. `PYTHON` can select an interpreter.
`ROLE_JOBS` defaults to 1 and accepts 1–32. It limits independent
sessions within a worker process. Turns in one session remain serial.
An exact replay requires the referenced commits even if a future squash
merge omits them from the default branch's history.
