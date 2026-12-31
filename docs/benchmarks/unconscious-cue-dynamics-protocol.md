# Quoted requests and the time course of an association

## Saved replay

Freeze the existing intent policy at `83388af93aa8f53add5251675e32389185053584`.
The previous [transfer](unconscious-intent-echo-2026-12-30.md) remains a
failed test. This follow-up explicitly revisits its 16 quoted-veto omissions.
All 480 branches are now regression checks. Do not mix them into new results.

Before editing the policy, verify the retained ZIP and recover its questions
and role observations. Re-run the archived controller with native deposits
and no network. Require the exact original order, question strings,
expected roles, histories and repeat decisions. Verify these SHA-256 digests.

| Record | Digest |
| --- | --- |
| Prior local ZIP | `b82100378d3e1cdb829b0a3c6801c2f52e8c0e48c8481b8388f0a69336bdfb8a` |
| Transfer questions | `fa53abf24ea0e34c05f1019ad7c127ca607189cf07e663a9555050ae7dea47aa` |
| Transfer role traces, all three arms | `b549d5463410e03076069c631c472ae12aae983ae93449483e3ddffda806c422` |
| Prior fixture | `84e6ee06dd58039d50ee405d5c4265f77b9e041ab17cb152b633f3d6f282ac51` |

Replay the unchanged inputs from that ZIP through each new controller.
Measure restoration of the wanted source in each of the 16 failures.
Inspect gains and losses over all 480, count early or repeated deliveries,
and distinguish verified field evidence from answer markers anywhere in
the consult. A new success cannot revise the old decision.

## New paired benchmark

Test four code revisions from the same parent. The two interventions
are independently committed. Keep `intent_echo=True` and native question
deposits for every arm. Use the existing controller with a forced
consult, deterministic responders and the offline transport guard.
No language model, remote embeddings or external judge. The primary
comparison is both changes against the prior policy. The other arms
isolate the quotation parser and the cue mechanism. Use the same exact
stimuli in all four. Keep the default flag off.

Freeze all runtime code before authoring the transfer texts. Commit the
fixture and scorer before the first transfer execution. Use 32 new scenes,
16 per language. Each scene has two sources with a shared detail. Alternate
deposit order within each language. Fork a pristine scene for each of
44 branches. There are 704 wanted and 704 unwanted final probes.
A branch includes its entire prefix, its first final question and one
identical repeat. All prefixes should be quiet. The repeated final question
must not release either original source. Never pass gold labels, scene IDs,
arm names or evaluations to the policy. IDs used to bind stored sources
cannot vote on the choice. Count literal distinct final strings and report
the scene-level results. These are correlated contrasts.

| Family per scene | Wanted | Unwanted | What varies |
| --- | ---: | ---: | --- |
| Quotation and command | 8 | 8 | Speaker, polarity, order, named targets, quoted labels, nested and incomplete quotes, hedges and conflicts |
| Time and cancellation | 8 | 8 | Same final clue alone, short and long gaps, two partial histories, reinforcement by a third clue, repeats, withdrawal and explicit return |
| Ordinary controls | 4 | 4 | Literal and implicit returns, competing source, weak, mixed, shared or unrelated cues |
| Handwritten probes | 2 | 2 | New, less regular wording in each scene, outside the fixed templates |

Check equal word counts with opposite decisions in at least three
quotation pairs per scene. A pair scores only when both sides are exact.
Hold the final question constant across two opposite histories. Include
a positive three-clue trajectory separated by two unrelated turns at
each gap. Remove the first or middle clue and preserve the time axis
with unrelated turns. Include a withdrawal after the partial buildup.
Measure early evidence in addition to the last answer. A longer fixed
window cannot pass both two-gap silence and three-clue release by
counting any two words. Report reinforcement, decay and resets directly
where the code exposes a trajectory. Missing telemetry is unknown.

## Measures and decisions

The primary grade is the exact ordered list of final QA records supplied
as field evidence to the consult. Check the original seed and source IDs,
question and answer using the previous harness. Any nonempty delivery on
a negative is a false activation. A wanted empty list is an omission.
Other nonexact positive lists are wrong sources. Track field emergence,
routing and evidence separately, along with repeats, early releases and
changes to a previously correct decision.

Separately count which original answer markers appear **anywhere** in the
consult and left-model inputs, and whether a reply changes or leaks.
Report isolated and mixed wanted markers, missing wanted markers and
unwanted markers. These cannot improve the primary grade. On a correct
trajectory, all history steps are quiet, the assigned source alone reaches
the first consult if requested, and neither original returns on repetition.

Keep the first result and failures, including incomplete or invalid records.
Do not tune on this transfer set. Repeat with Python hash seeds 0 and 818
to audit determinism. Require complete pairing, fewer first omissions
and no increase in false activations in each language, zero false
activations, wrong sources or lost correct decisions overall, all opposite
pairs, all three-clue contrasts, silent prefixes and repeats, no unwanted
original answer context, correct event order, aligned routes and no
scripted reply leaks. Also require complete recovery of the 16, no
regressions on the old 480, and repeatability before considering promotion.
A failed condition keeps the work experimental. Passing would not establish
natural reply quality or authorization to change defaults.

## Code freeze and older regressions

The initial code pair `cac1471` restored 16/16 and had 480/480 on
the archived transfer. The earlier, separate development set fell to
479/480. In ja8 a location word on a peer overruled an otherwise
unambiguous compound. Before authoring any new stimuli, extend the
existing generic English cue exclusions to the corresponding Japanese
location, time, colour-question and detail words. The earlier development
set and the archived transfer now both have 480/480. All of these
outcomes are development evidence.

The initial cue change alone also lost two old correct decisions when
incidental stems of adjectives on peers counted as independent objects.
Restrict short-character competition to a linked noun in the source.
Keep the more conservative support veto. A separate local worker example
with a one-character last clue reached the activation threshold and
was still withheld by the support check.

| Frozen runtime | Git commit |
| --- | --- |
| Baseline | `83388af93aa8f53add5251675e32389185053584` |
| Quotes only | `58853d7e39fff0ce0ad282ce5b5c070219e54a3f` |
| Cue dynamics only | `32276e71e44fb96466ea94d2eea5f2a7d23fc042` |
| Both | `138fa6ef1f08bf2dc0b363e855b7b17de47b0c1a` |

Each independent eligible clue contributes four activation units once.
A duplicate or unrelated turn subtracts one. A new, distinct, locally
linked clue raising the total to seven permits a proposal. A quoted
report may age a pending unscoped clue without authorizing retrieval.
An actual withdrawal clears the pending state even if the draft fails.
Support and eligibility remain mandatory. For the planned three-clue
trajectory the end-of-turn levels should be 4, 3, 2, 6, 5, 4 and 0,
with peak 8 on release. A high score is not a probability.

## Intake failure and diagnostic plan

The first sealed run of `886f4564beac7553eb3a30ac8aadb0be31f61ebd`
failed before branching in scene ja35. All four revisions and both hash
seeds returned status 2. Each captured 1,364 of the 1,408 branches.
The second source contains `忘れられた銀杏の根付`, a forgotten ornament.
The parser reads the attributive passive as a withdrawal, so the native
field refuses the deposit. Keep the eight original records unchanged.
The complete-pairing requirement has failed. No aggregate can pass it.

Before examining the fresh branch scores, freeze this supplemental
analysis. Report counts for the 31 jointly observed scenes, with 22
positive and 22 negative endpoints missing across the planned set.
Show the missing terms separately. Never silently replace the scene or
credit its negatives as correct. Preserve the same roles and 44 branches
in two independent, diagnostic-only continuations of ja35.

* With the original sources, attempt both deposits and confirm the same
  refusal. Continue with the actual retained source only. Still grade every
  requested second source as wanted, even though unavailable.
* Replace only `忘れられた` with `見つかった` (found) in that second source.
  Require both native deposits. Keep every question and expected role
  unchanged. This tests sensitivity to intake wording after seeing failure.

Use both hash seeds in both diagnostics. Neither continuation enters
the primary comparison. Keep the four frozen runtimes unchanged.
