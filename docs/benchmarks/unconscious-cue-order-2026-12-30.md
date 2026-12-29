# Which memory reaches the consult when source order changes?

**Keep the feature opt-in.** In the final test the context revision
delivered the exact requested evidence or correctly stayed quiet on
984/1,024 decisions in both deposit orders. Against the previous intent
implementation it repaired 257 decisions and broke one. Ten unwanted
deliveries and 30 omissions remain. None of the evaluations qualifies
the policy for promotion.

Read the [quoted-request replay and first incomplete transfer](unconscious-cue-dynamics-2026-12-30.md),
the [order protocol](unconscious-cue-order-protocol.md) and the
[controlled-source protocol](unconscious-cue-context-protocol.md).
Each later study uses fresh text after learning from earlier failure
categories. The sets are separate and have different source styles.

## What was measured

Every decision has two branches with opposite source order. The
questions, correct roles, prefixes and literal repeats stay fixed.
A decision succeeds only when **both** branches deliver the correct
ordered records. A wrong role, extra answer, unrecognized ID or altered
QA cannot earn credit. An omission is an empty delivery on a wanted
probe. Any nonempty delivery on an unwanted probe is a false activation.
An error in either order counts once. The two orders and Python hash
seeds 0 and 818 are checks on the same decisions.

The harness exercises the controller with real question deposits, a
forced consult, a fixed left response and an offline transport guard.
It audits emergence, routing, exact field QA, all original answer
markers in the consult and left inputs, then the scripted reply. It
does not measure generated answer quality, production frequency, token
savings, live retrieval or model accuracy. The controller never receives
correct roles, arm labels or scores. Questions are deliberately paired
and correlated within a scene.

## Final controlled-source test

The [new fixture](../../sr-dual-brain-llm/examples/unconscious_cue_context.json)
contains 16 English and 16 Japanese scenes, 800 distinct final strings,
1,024 decisions, 2,048 branches and 6,976 controller turns per arm per
seed. We used one factual sentence per source to isolate retrieval.
This deliberately narrows the intake challenge. The fourth implementation
was frozen at `3421e4a` and the fixture and scorer at `19308d0`.
All scenes were observed. See [measurements](unconscious-cue-context-2026-12-30.metrics.json).

| Revision | Exact / 1,024 | Omissions / 512 | False / 512 | Early per order / 1,440 | Speech pairs / 96 | All timing branches / 32 scenes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 728 | 203 | 93 | 23 | 42 | 0 |
| Joint | 831 | 118 | 75 | 19 | 62 | 13 |
| Speaker | 939 | 65 | 20 | 19 | 90 | 13 |
| Context | 984 | 30 | 10 | 0 | 90 | 27 |

Baseline is the previous intent policy. Joint adds the quote scanner
and decaying cues. Speaker separates reported decisions, personal
instructions, negative intentions and descriptive modifiers. Context
distinguishes incidental language in factual questions and excludes
generic verbs and question frames from evidence for an association.
The activation and support thresholds are unchanged across the last
three policies.

Every scene gained at least one net correct decision against baseline.
The context policy gained 45 decisions against speaker, with no losses,
21 scenes improved and 11 tied. Against joint the counts were 154 gains
and one loss. Only 12 scenes were perfect across all questions. All four
versions had zero wrong-source lists on positive probes, zero order
disagreements, and identical role and cue observations at both hash seeds.

| Language | Baseline omissions / 256 | Context omissions / 256 | Baseline false / 256 | Context false / 256 |
| --- | ---: | ---: | ---: | ---: |
| English | 88 | 12 | 60 | 5 |
| Japanese | 115 | 18 | 33 | 5 |

### A report can age a cue. A withdrawal clears it.

With one weak clue followed by a reported withdrawal and a distinct
clue, the final policy returned the intended record in 32/32 scenes
in both orders. Replacing the report with a real cancellation and
keeping the last question identical produced 0/32 activations.
The cue cleared on all 32 withdrawals after one clue and on all
32 withdrawals after two clues. A later explicit request succeeded
in 32/32 scenes.

A third clue after four intervening turns released evidence with a peak
of eight in 28/32 scenes. Reversing the first two clues and adding a
fifth intervening turn put the peak exactly at seven in 28/32.
Removing either of the first two clues, replacing one by a detour, or
interrupting the buildup with an actual withdrawal produced no false
deliveries. No original QA appeared on the 1,024 repeats per order.
The 32 setup detours were also quiet in both orders.

Emergence, routing and confirmed delivery agreed on every turn in each
order. Exactly 482/512 wanted endpoints had the requested answer marker
alone in the consult, none had a mixture, and 30 had no wanted marker.
The ten unwanted markers in each order were all false first deliveries.
No original answer marker reached the left inputs. The scripted answer
did not change or leak. Field activation is permission to propose an
association. It can still fail support checks outside this harness.

### Failure review

| Probe family | Exact | Missed | False |
| --- | ---: | ---: | ---: |
| Speech | 377/384 | 7/192 | 0/192 |
| Time | 375/384 | 9/192 | 0/192 |
| Ordinary | 124/128 | 3/64 | 1/64 |
| Individually written | 108/128 | 11/64 | 9/64 |

* The single regression against baseline was en64. In “My decision is
  to proceed with the fresco restoration after all”, binding the named
  object captured the unmatched word “all”. This also failed in speaker.
* Nine false positives came from handwritten refusals. Examples include
  “Leave the poster captions for another day” and
  `炭鉱の模型の議論はこのへんで切り上げよう`. The remaining false positive
  was the shared location in ja67. Segmentation joined `毎週高原` in one
  source, leaving an apparently unique match in the other.
* Four speaker misses included `それでも、僕は` in the bound subject.
  The lexical filter left only “drainage” in “drainage plan” in en75.
* Some nominally unrelated turns have lexical overlap. The en68 library
  card detour shares “library” with both sources. A Japanese detour on
  cloud colour shares the stem `変` with ja62. The original cases and
  scores are retained. The timing results include this interference.

### Same question, different histories

This **post-hoc** check uses the frozen final captures. It has no effect on
the original score, gates or promotion decision. For each scene, group
all cases with identical final text and retain groups where the correct
delivery changes across histories. Each scene contributes one group of
four histories and one of five. The other 736 questions occur once.

| Policy | Exact / 288 | All histories correct / 64 | Also quiet before and on repeat / 64 |
| --- | ---: | ---: | ---: |
| Baseline | 190 | 0 | 0 |
| Joint | 248 | 44 | 44 |
| Speaker | 248 | 44 | 44 |
| Context | 280 | 60 | 60 |

Both source orders must agree with the requested delivery. Even a lookup
that knows the best fixed response for each scene and final question
could get at most 160/288 decisions right. It can cover two histories
per four-way group and three per five-way group. This is a descriptive
ceiling for a fixed choice that ignores the prefix. The baseline already
uses history. The context revision missed two histories each in en68,
ja62, ja68 and ja75. In all four, the two long positive paths failed
together. These are eight errors across four distinct endings.

To reproduce this [separate analysis](../../sr-dual-brain-llm/scripts/audit_cue_histories.py),
set `study_output` to the study output directory printed by the script
below. The audit verifies the archived digests and both hash seeds.

```sh
python3 sr-dual-brain-llm/scripts/audit_cue_histories.py "$study_output/context"
```

## Earlier crossed-order study

In the [earlier order set](../../sr-dual-brain-llm/examples/unconscious_cue_order.json),
four English scenes failed native deposition in all three revisions
and both orders. The parser treated uncertainty about a detail or a
reference to a translation as indecision about recall. The first run
at `595b8f2` covered 896/1,024 decisions. Its complete-pairing condition
failed. The following [observations](unconscious-cue-order-2026-12-30.metrics.json)
are restricted to the same 28 scenes. They cannot establish an aggregate
benefit on the full planned study.

| Native on 28 observed scenes | Exact / 896 | Omissions / 448 | False / 448 |
| --- | ---: | ---: | ---: |
| Baseline | 640 | 191 | 65 |
| Joint | 724 | 108 | 64 |
| Speaker | 848 | 40 | 8 |

A predeclared [supplemental control](unconscious-cue-order-2026-12-30.common.metrics.json)
used the same 32 scenes with the neutral field enabled only at initial
deposit. Each policy still checked eligibility at retrieval. All 32
scenes were observed, with 1,024 decisions in each row.

| Common initial deposits | Exact | Omissions / 512 | False / 512 |
| --- | ---: | ---: | ---: |
| Baseline | 717 | 235 | 72 |
| Joint | 803 | 150 | 71 |
| Speaker | 934 | 77 | 13 |

The context revision later admitted both sources in both orders on
the five previously rejected setups, including ja35 from the first study.
These are intake-only regression tests. No missing native score has
been backfilled.

## Reproduction

From a repository with the pinned Git objects and Python dependencies,
run the following command. The experiment is offline. The script extracts
the pinned engine trees into a new temporary directory without checking
out branches, reports the directory, and retains the observations there.

```sh
sh sr-dual-brain-llm/scripts/reproduce_unconscious_cues.sh
```

The [runner](../../sr-dual-brain-llm/scripts/reproduce_unconscious_cues.sh)
reconstructs the archived inputs and requires the original digests.
It then runs the four controller comparisons and intake controls.
The incomplete captures exit 2. A completed scoring operation with a
failed promotion gate exits 1. The wrapper validates each status and
compares all four complete JSON reports byte for byte. Reproduction
success is independent of promotion. The JSON reports include per-probe
counts, per-order context audits, replay checks and role-trace digests.
