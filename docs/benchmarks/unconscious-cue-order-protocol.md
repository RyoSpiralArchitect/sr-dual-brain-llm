# Follow-up on speaker binding, withdrawal and order

The [earlier trial](unconscious-cue-dynamics-2026-12-30.md) remains failed.
Keep its code, results and incomplete scene unchanged. This is a separate
experiment motivated by its failure categories. Do not select thresholds
or policies by rerunning that transfer. Use separate synthetic development
sentences and the old regression checks. Freeze the follow-up policy before
writing new scenes and commit the scorer and cases before their first run.

## Hypotheses

* Attribution errors come from speaker frames attaching to a noun, or a
  continuation expressed inside somebody else's speech. Test both readings
  under word-preserving role swaps, nested quotation and governed names.
* A modifier describing an object can resemble a command. Test descriptive
  past forms and withdrawals on separate, new minimal pairs before transfer.
  Do not weaken the scope, eligibility, or downstream evidence checks.
* A negative or undecided intention must not leak a record. A weak cue
  can fade over a report but must be cleared on actual withdrawal.
  Once eligible sources compete, generic overlap should not settle a tie.
* Alternating order across scenes can hide order dependence. Ask every
  branch against both orderings of the same two original sources. Require
  the correct role in **both** orders for a robust success. A tie means
  abstention regardless of which record was first.

## Independent transfer

Compare the earlier baseline `83388af93aa8f53add5251675e32389185053584`,
the frozen joint policy `138fa6ef1f08bf2dc0b363e855b7b17de47b0c1a`, and
one follow-up policy. All use intent echo with native deposits,
the original offline controller harness, known QA identities, a forced
consult, and scripted responders. No external model. Keep the cue constants
and existing support checks. Each scene starts with one neutral detour.
Fork a fresh field for each history. Give the controller only raw utterances.
Append a literal repeat after every endpoint. Snapshot both orders under
Python hash seeds 0 and 818. Count the second run as a determinism audit.

Use 32 new scenes, 16 per language. Use 32 endpoints per scene, split
equally between wanted and unwanted evidence. Each of 1,024 decisions
is measured twice under the two deposit orders, for 2,048 branches per arm.
Separate the following groups. Keep full final strings, topic names and
source texts disjoint from the earlier suites. Report unique final strings.

| Per scene | Wanted | Unwanted | Challenge |
| --- | ---: | ---: | --- |
| Speech | 6 | 6 | Two or more paired role swaps, both positions of a quotation, a quoted name, nested speech, attribution, refusal and doubt |
| Time | 6 | 6 | Same final after a report or a withdrawal, adjacent and separated cues, reinforced and interrupted traces, repeated or removed clues |
| Ordinary | 2 | 2 | Both sources, shared detail and a collision |
| Individually written | 2 | 2 | Unscripted phrasing for each source and two reasons to abstain |

If an order fails intake, keep that failure and all other observations.
Never swap in substitute sources, replace failures with silent negatives,
or count a missing pair as correct. Report coverage and comparable pairs.
No aggregate improvement or promotion claim on incomplete coverage.

## Outcomes and gates

The primary grade is ordered field evidence reaching the consult, verified
by both IDs and both original texts. Record each order's hits, omissions,
wrong-source lists and false activations separately, plus their union
across orders per decision. Count first-decision gains and losses versus
both references, scenes improved and worse, order disagreements, and
all-or-nothing opposite pairs. A history success requires exact endpoints
and quiet prefixes and repeats under both orders. Count all early, repeat
and unwanted input markers. Audit transitions, layers, exposure and leaks.
Missing telemetry remains unknown.

Require complete and reproducible coverage, fewer omissions and no increase
in false activations per language versus each reference, no new losses
against either reference, zero false or wrong deliveries, perfect speaker
pairs and time controls, no order differences, no unwanted context,
consistent routing and quiet prefixes and repeats. The earlier saved 16
must still all return with no lost decisions on the saved 480.
Even complete success would not establish free-form reply quality.
Keep the feature off by default. Preserve all first observations.
