# Intent before recall in the unconscious field

**Keep this experimental.** On new English and Japanese scenes the
field supplied the requested QA as verified evidence on 222 of 240
wanted probes and supplied a record on 3 of 240 unwanted probes. The
earlier selective policy scored 41 and 66 respectively on this path.
In the full consult input, the requested answer alone appeared on 119
probes with selective and 222 with intent. The new policy also withheld
18 requested answers that used to be present. All 64 pairs with opposite
instructions were distinguished correctly. The new policy still confused
some mixed subjects, activated too early once, and missed every explicit
continuation following a quoted veto in this split.

## Behavior

For a new stdio session, set `DUALBRAIN_UNCONSCIOUS_INTENT_ECHO=1`.
For a Python controller use `UnconsciousField(intent_echo=True)` with
question recall. The option defaults off and takes precedence over
`selective_echo` if both are enabled. The ordinary controls remain
available independently.

The controller parses only the current question before beginning the
memory turn. The `unconscious_intent` event contains the disposition
and role decisions without quoted text or named subjects. In stdio,
`metrics.brain.unconscious.intent` reports these decisions and
`emerged_via` lists the field routes. Consult delivery is audited separately.
An explicit return uses `question_intent`, a local association uses
`question_association`, and an association spanning turns uses
`question_accumulated`. A prepared semantic comparison can supply
`question_semantic`. A continuation
can name one source or bind a current request and an alternative.
Contradictions, unsupported references, explicit withdrawals and
ambiguous subjects can withhold access. A withdrawal restricts the
turn and clears the pending association. It does not erase the stored
QA. An explicit resumption can recover an eligible unconsumed source.

The field can also recognize two distinctive local terms without a
recall command. A single term from one candidate can prime a second
term on the next turn or after one intervening turn. The two terms must
belong to the same source and scope. Repetition alone is insufficient.
A lone Han character needs a longer second term linked by の in the
source. A consumed winner can leave a bounded set of shared term digests
to stop a remaining peer from winning on common words alone. Those
digests can only withhold a match.

The controller checks resident identity, scope, validity and support
before and after drafting. On the exclusive seed path the draft is
kept free of prior QA. A text-free availability signal lets the relay
consider the later consult. Its veto and evidence checks still apply.
Only checked final QA can accompany the idea. Explicit, caller-bound
whole-record replay has its own approval path. Use serial turns per
session. The parser is a bounded lexical grammar with a 2,048-character
limit. It cannot determine general conversational intent.

## Example from the transfer run

The stored subjects were 檜の日時計 and 絹のパラソル at the same farm.
The first question below had one clue. The unrelated question supplied
no evidence. The last question completed the pair without a return verb.

| Turn | Question | New QA evidence |
| --- | --- | --- |
| 1 | なんとなく檜が香る。 | None |
| 2 | 電話番号を読み上げるコツは？ | None |
| 3 | 日時計の針はどれくらい長い？ | 檜の日時計 |
| Repeat | 日時計の針はどれくらい長い？ | None |

The final question alone returned no record. Replacing the middle
question with 檜の日時計の件は中止で。 also returned none. In the
separate named controls, exchanging the resume and stop verbs switched
the delivered source. This example concerns the consult payload.
Replies in the experiment were scripted.

## First study and development replay

The [initial design](unconscious-intent-echo-protocol.md) and expectations
were committed separately at `0d5f44b`, with instrumentation at `9aa89c0`.
Policy `f96706c` was frozen independently. Their first native run at
`73b782e` aborted during setup. In `ja7` the description 置き忘れた人
was misread as a withdrawal, preventing deposit of a competing record.
The [amended assessment](unconscious-intent-echo-2026-12-30.initial.metrics.json)
at `2e66487` retained the native failure and isolated selection on identical
existing deposits. Both older controls matched the pre-integration
controller records exactly.

| First 16 scenes | Wanted hits / 240 | Omitted | Wrong source | False activations / 240 | Exact lists / 480 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 48 | 179 | 13 | 70 | 218 |
| Selective | 64 | 163 | 13 | 70 | 234 |
| First intent policy, equal deposits | 232 | 8 | 0 | 1 | 471 |
| Corrected intent policy, native deposits | 240 | 0 | 0 | 0 | 480 |

The first selector also supplied a different original source on 30
repeats. A shared location won after the stronger source was consumed.
The correction separates narrative verbs, accounts for consumed
competitors and requires locally linked cues across turns.
Its [development replay](unconscious-intent-echo-2026-12-30.development.metrics.json)
at `540cf95` had equal native and shared-deposit traces. These results
include known failures used during development.

## Separate transfer check

The [transfer protocol](unconscious-intent-echo-transfer-protocol.md) and
new scenes were committed at `4363d3d` after the correction. The policy
was unchanged. The [first transfer report](unconscious-intent-echo-2026-12-30.transfer.metrics.json)
retains the failed decision. Every arm admitted all native deposits.

| New 16 scenes | Wanted hits / 240 | Omitted | Wrong source | False activations / 240 | Exact lists / 480 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 41 | 187 | 12 | 66 | 215 |
| Selective | 41 | 195 | 4 | 66 | 215 |
| Intent | 222 | 18 | 0 | 3 | 459 |

Intent improved 247 first decisions and lost three against selective.
Both languages had 111/120 hits and nine omissions. Unwanted delivery
fell from 48 to one of 120 in English and from 18 to two in Japanese.
The withdrawal subset went from 48/96 unwanted deliveries to zero.
Both sides of the 32 current/alternative and 32 named-source contrasts
were correct, up from zero complete pairs. All 32 single-turn implicit
returns after six detours worked. Fourteen of 16 split associations worked
with a full unrelated turn between the clues. Neither older control
supplied field evidence on those 48 association probes. Ordinary
memory could still put the original answer into the consult.

- The 16 quoted-veto positives were all omitted. In English, removing
  the quoted clause also removed the sentence boundary before the
  actual directive. In Japanese a discourse prefix remained in the
  requested noun phrase.
- In `en15`, “looked” and “opaline” co-occurred in one source window.
  The first weak clue alone triggered a record. This produced one
  first-probe error and four additional premature deliveries on linked
  histories, including a missed split return. In `ja18`, 雲母 and 光
  were dispersed across clauses. No weak cue survived for the next turn.
- The other two false activations occurred on hybrid subjects in
  `ja12` and `ja14`. Tokenization treated parts of 滑り台 and 操り人形
  as independent cues for the competing record.

There were 1,168 scripted controller turns per arm, including histories
and repeats. All intent decisions were logged before memory access.
No original record appeared on any of the 480 repeat probes. The
first three false activations and four intermediate deliveries made
seven unwanted consult contexts. No unwanted original QA reached the
draft. The three delivery layers agreed. No unresolved draft or final
answer canary leaked into the plain reply, and no scripted reply changed.

### What the consult could see through all paths

The primary grade above checks the ordered list of validated seed
records in `memory_evidence`. As a secondary check, count original
answer markers anywhere in the same consult payload, including ordinary
memory. A marker indicates that an answer was present. It does not
establish that a complete QA was verified or used. These counts come
from the saved first-turn observations and do not change the decision.

| First probes | Selective | Intent |
| --- | ---: | ---: |
| Wanted marker alone / 240 | 119 | 222 |
| Wanted marker and competitor / 240 | 121 | 0 |
| Wanted marker absent / 240 | 0 | 18 |
| Any original marker when none wanted / 240 | 229 | 3 |
| Same measure on the withdrawal subset / 96 | 96 | 0 |

Across all 480 first probes, unwanted original content appeared on
350 with selective and three with intent. The cost of this filtering
was lower coverage of wanted answers, from 240 to 222. Both policies
showed the wanted answer alone on 46 of the 48 association probes.
On the other two, selective included both answers and intent omitted
both. A benefit on the field route alone cannot establish that the
whole system remembers more.

These are correlated forks of 16 authored topics per split with 402
distinct final question strings per split. This checks source delivery,
with no live model, no semantic backend and no inference about the quality
of generated replies. Keep quote boundaries and lexical independence as
separate questions for any future prospective trial.

## Reproduction

Use Python 3.12 with the project dependencies. The commands below run
offline. To reproduce a historical report including its code digests,
use the commit indicated in the table.

| Commit | Arguments to `benchmark_unconscious_intent_echo.py` | Expected exit |
| --- | --- | ---: |
| `2e66487` | none | 1 |
| `540cf95` | `--native` | 0 |
| `4363d3d` | `--transfer --native` | 1 |

```sh
python3 -m pytest -q tests/test_intent_echo.py tests/test_intent_echo_benchmark.py
PYTHONHASHSEED=0 python3 sr-dual-brain-llm/scripts/benchmark_unconscious_intent_echo.py --transfer --native
```

For the secondary check append `--rows transfer.rows.json` using a new
file. Count the markers in that file after the expected exit code 1.

```python
import json
from pathlib import Path

traces = json.loads(Path("transfer.rows.json").read_bytes())
withdrawals = {"withdraw", "aside", "other_head", "other_tail", "both_off", "revoked"}
for arm in ("selective", "intent"):
    rows = traces[arm]
    wanted = [(r["expected"][0], r["first"]["consult"]) for r in rows if r["expected"]]
    exposed = [r for r in rows if not r["expected"] and r["first"]["consult"]]
    print(arm, sum(got == [w] for w, got in wanted),
          sum(w in got and len(got) > 1 for w, got in wanted),
          sum(w not in got for w, got in wanted), len(exposed),
          sum(r["probe"] in withdrawals for r in exposed))
```

All three complete reports and their role-only traces reproduced byte
for byte with Python hash seeds 0 and 818. Earlier selective development,
transfer and directive diagnostics reproduced all observations apart
from changed source-file checksums. The original failed tests and reports
remain available.
