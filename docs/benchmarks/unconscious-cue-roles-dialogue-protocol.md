# Crossing speaker attribution with event direction

The last controller (`b4dd095`) distinguishes two event directions and
can obey a continuation outside a quote. In the absence of a command,
its report guard inhibits **every** literal question next to the report.
This predicts silence even with an explicit, independent question about
the opposite of the quoted event. Test the interaction separately.

## Proposed boundary

Permit one whole question in the current speaker's own voice next to an
isolated, attributed quotation. Require an overt event, full directional
agreement with one available episode, and the normal evidence checks.
The report must contribute no slots. No unbound questions, partial cue
accumulation, new record of the quotation or fallback to lexical similarity
on this route. Protect vetoes, malformed quotes, multiple speakers with
no question of our own and uncertainty. Do not privilege the first or the
last clause or relax the policy for replaying whole records.

## Test before collecting

Use two new inventories, each with four English and four Japanese scenes
and 16 complete schedules per scene. Freeze the first before implementation
and the second after pinning the new engine. The latter uses additional
speaker frames and vocabulary in the same design. No second update based
on the second panel. Preserve unavailable observations and failed checks.
Use the ordinary local worker with native deposits, no forced consult,
both orders, in-band hash seeds 0 and 818, the existing repeat, transport
guard and evidence audit. Hold the worker constant. Compare the incoming
PR, repeat and the new revision. Repeat is the primary comparator.
Count a schedule once, requiring both orders and the full path.

* Per scene, compare two directions without a report, two matched speaker
  assignments in each of two clause orders, and two switches. Also test
  reports without a question, another person's question, an unmatched
  direction with a quoted match, an unfinished quote, a decline, an
  unresolved choice, and a later direct return following a report.
* Require complete coverage, equal seed results, more clean paths and more
  fully correct assignment pairs in each language, zero new exposure or
  lost clean path, zero observed incorrect delivery, repeats, order
  disagreement or evidence audit discrepancy for the candidate. A miss
  on a new phrasing stays a miss. Report it even when the gain check passes.
* Preserve the observations on all ten scripted panels, the saved literal
  archive and the five existing worker panels. Check the original repeat
  state separately. The crossed panels measure selection of saved
  evidence in synthetic conversations. They cannot establish general
  attribution, semantic accuracy or answer quality.
