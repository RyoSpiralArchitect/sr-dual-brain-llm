# Selective seed reactivation — 2026-12-27

**Keep this option off by default.** On eight new English/Japanese scenes,
the controller supplied the intended record on 21/32 positive probes, up
from 9/32. One withdrawal still triggered a record. The transfer run failed
the zero-false-trigger and containment requirements.

## What changed

Set `DUALBRAIN_UNCONSCIOUS_SELECTIVE_ECHO=1` before creating a new stdio
session, or construct `UnconsciousField(selective_echo=True)` in question
mode. The field recognizes a small set of explicit English and Japanese
return requests. It extracts the named subject from the question, excluding
declared scope names and the requested follow-up action. The subject must
name two to six distinct cues. All must appear within eight content terms
in a single source clause. A second plausible source in the same scope vetoes
selection. A `question_echo` score of 1 means complete cue coverage.
It estimates neither factual correctness nor semantic certainty.

This option also withholds recognized topic changes, unbound identities
and weak single-cue hash matches. Prepared semantic rejections cannot gain
a lexical rescue. Incubation, decay, the 24-seed limit and one-time removal
still apply. Before releasing an idea the controller checks that the same
source survives both the pre-draft and post-draft retrieval checks. Existing
policy, expiry and evidence gates still apply. The change concerns the seed
route only. Other memory paths remain independent.

## First run and diagnosis

The [frozen protocol](unconscious-selective-echo-protocol.md) and scenes
landed at `719bb82`. The [first run](unconscious-selective-echo-2026-12-27.initial.metrics.json)
at `90e1587` **failed**. It recovered all 16 named returns, kept the eight
literal echoes and blocked four false releases on explicit topic changes.
However, it introduced a wrong selection and delivered the wrong QA record
on the Japanese ambiguity control `j2`. That is 20 repairs and one regression
on 72 paired first probes.

Both records contained every named cue. In one record the cues lay on
opposite sides of a comma. The original implementation discarded that
candidate before checking uniqueness, so the other record won by punctuation.
Four more punctuation and distance contrasts reproduced this problem.
The correction at `f07006e` separated global ambiguity from local support.
Both cache orders now abstain in those contrasts. An isolated dispersed
match stays insufficient.

## Paired results

The [development replay](unconscious-selective-echo-2026-12-27.development.metrics.json)
uses the original scenes after seeing the failure. The [transfer check](unconscious-selective-echo-2026-12-27.transfer.metrics.json)
uses disjoint sources, questions and detours
[frozen at `350b9bf`](unconscious-selective-echo-transfer-protocol.md).
The policy was unchanged between these runs. Each cell gives default → selective.

| Measurement per split | Development replay | Transfer |
| --- | ---: | ---: |
| Exact source on literal echo | 8 → 8 / 8 | 8 → 8 / 8 |
| Named return after six detours | 0 → 8 / 8 | 0 → 6 / 8 |
| Named return to the competing seed | 0 → 8 / 8 | 0 → 6 / 8 |
| Implicit return | 1 → 1 / 8 | 1 → 1 / 8 |
| Positive omissions | 23 → 7 / 32 | 23 → 11 / 32 |
| Wrong release on a negative probe | 4 → 0 / 40 | 4 → 1 / 40 |
| Additional releases on repeated probes | 0 → 0 / 56 | 0 → 0 / 56 |
| Entire initial source list correct | 45 → 65 / 72 | 45 → 60 / 72 |
| Repairs and new regressions | 20 and 0 | 15 and 0 |

All 16 ambiguity probes across the two corrected splits abstained. On
transfer, English positive omissions fell from 11 to 5 of 16 and Japanese
from 12 to 6 of 16. The four missed named requests used forms outside the
recognized grammar. Implicit recall did not improve. On withdrawal `te2`,
the question hash still scored 0.9329 against a 0.776 threshold and both
arms delivered the historical record. The policy was left unchanged.

In the five familiar incubation sequences, reworded returns moved from 0/5
to 5/5. The original seeds had already been consumed at the later verbatim
echo. These sequences informed the design and are separate from both splits.

## Scope and reproduction

Each split has 72 scripted plain controller turns per arm. The recorded
emergences, seed routing and delivered QA sources agreed with the isolated
field selections. All 144 replies per split matched the scripted text
with zero debug markers or canaries detected. The unresolved seed draft
never appeared in the consult requests. These are correlated forks from
eight authored scenes per split. No provider calls, semantic quality
judgments, or claims about model-generated answer safety are involved.

```bash
python3 sr-dual-brain-llm/scripts/run_offline_checks.py -- \
  python3 sr-dual-brain-llm/scripts/benchmark_unconscious_selective_echo.py
python3 sr-dual-brain-llm/scripts/run_offline_checks.py -- \
  python3 sr-dual-brain-llm/scripts/benchmark_unconscious_selective_echo.py --transfer
```

At `350b9bf` the first command exits 0 and the second exits 1 after writing
its complete JSON to stdout. The earlier failed run uses the first command
at `90e1587`. All three reports reproduced byte-for-byte under Python 3.12.6
with Python hash seeds 0 and 818. Seed IDs are matched in memory and reported
by role. Raw prompts, answers, internal text and runtime identifiers are omitted.
