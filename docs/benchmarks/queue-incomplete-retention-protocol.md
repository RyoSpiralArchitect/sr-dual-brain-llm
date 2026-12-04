# Retaining complete drafts when verification is inconclusive

The [three-draw replication](queue-unseen-replication-2026-12-04.md)
recorded one correct draft damaged by regeneration after an incomplete
verification with zero approved changes. Test the conditional rule suggested
by that failure. When the existing coordinated policy reports
`verification_incomplete` for a complete usable draft and the approved
changes list is empty, return the original draft unchanged. Use the current
v3 path for all other decisions. Apply the condition in the research runner.

## Archive check

Replay the new decision against all thirty native records from the completed
replication. Keep the original draft, critique, independent field checks,
and prior v3 result. Compute exact grades, wrong drafts corrected, correct
drafts damaged, and admissions omitted. These results use the records that
suggested the condition.

## Fresh live panel

Use one fresh draw on ten new event-queue questions. Include questions outside
the v3 parser templates, where the verifier is informative for the experiment,
and supported controls. Resolve all expected fields using the independent
event ledger and hand answers before the run. Freeze the panel, scorer and
criteria in git. Use only each question's text in the provider prompt.

Use the same draft and native critic for both cooperative policies and reuse
the verifier response. Give solo Luna the same draft and one generic revision
per admitted post-draft candidate call. When the retention rule removes a
regeneration, make the v3 regeneration as a shadow call after the candidate
and matched solo results are sealed. The shadow comparison measures replacing
v3 on a common prefix. The solo comparison tests equal call budgets.

Every request uses `gpt-6-luna`, medium reasoning effort, a 4,096-completion-token
ceiling, and a 24-second deadline. Report actual reasoning usage and any
unknown costs. Use the established seeded schedule and two cases per wave.
Allow up to 70 physical requests. Admit at most one attempt per stage,
journal every admission, and stop later waves after a fatal wave. Retain all
errors and incomplete observations.

## Fixed criteria

Require all ten pairs and all ten v3 comparisons for a cohort decision, with
unique terminal response IDs and complete token usage for every admission.
Preservation requires at least one initially correct draft and one corrected
wrong draft, zero correct drafts damaged by the candidate, and zero cases
with an exact v3 final and a nonexact candidate final. Savings require
at least one regeneration omitted and equal verifier admissions. Report the
solo comparison directionally, including candidate-only and solo-only exact
finals and changes relative to the common draft. Report whether the new
condition was actually exercised.

## Frozen fixture

Canonical fixture SHA-256 is
`66b7ff2c30747618ca071f89a6bde25d737bbef751f7e1c91d0066041c2864a9`.
It contains four new wordings for supported queue semantics outside the
recognizer's templates, four scenarios with alternate semantics, and two
canonical controls. Each timestamp-rank and action sequence is new relative
to the 74 prior structures checked from eight source cohorts. A synthetic
draft check found that the eight first questions reach the verifier and the
two canonical controls are resolved locally.

Reproduce the archival result with
`python3 sr-dual-brain-llm/scripts/replay_queue_incomplete_retention.py ARCHIVE_DIR`.
Run the frozen live trial with
`python3 sr-dual-brain-llm/scripts/benchmark_queue_incomplete_retention.py --live NEW_PRIVATE_DIR`.
Use `--score PRIVATE_DIR` to reconstruct the scores from private receipts.
When scoring, pass `--exclude-journal PRIOR_JOURNAL` for each prior round to
check that live response IDs are disjoint from the archive.
