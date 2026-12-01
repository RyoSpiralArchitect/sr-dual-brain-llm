# Patch independently derived queue mismatches

Compare the existing queue route from PR #117 with an additional source
repair. Both require a complete native review and a complete typed
draft. Both use the same bounded interpreter for the exact question
format. A fully corroborated draft is returned byte for byte. If the
interpreter can prove every field, the new route applies just the
disagreements that it independently derived, including those the critic
missed. Record whether the patch came from supported critic proposals or
directly from the question. If the rules or draft are unsupported,
continue through the original coordinated fallback.

## Frozen comparisons

- Replay the saved December 1 natural trial `queue_deadline_peer` and
  the fixed `queue_batch_expiry` trial against this change. Preserve
  the archived baseline and grade the counterfactual offline.
- Eight fresh event traces use six supported questions and two controls
  with changed expiry or tie rules. Each fixed question has one exact
  draft with a false criticism and one single-field error. The supported
  wrong drafts have three injected native OK reviews and three reviews
  with only false proposals. No injected critic patch covers the
  deliberately wrong field. The frozen independent case oracles are
  evaluator-only.
- On the same eight new questions run one independent natural draft
  and critique per question. Keep the natural and fixed readouts
  separate. Shuffle each cohort with seed 1201 and use two rows per
  wave. Initial draft and critic are shared between paths.
- Use standard `gpt-6-luna`, 24 seconds and 4,096 completion tokens
  per model call, without retries, continuation, extra work products
  or local critic fallback. Cap each cohort at 32 provider admissions.
  Record the current wave and stop on a fatal model or authorization
  error. Keep incomplete responses and other failures.
- Run the original fallback when the original queue route needs it,
  including when the new route already has a local answer. Preserve
  its output for comparison. Skip verifier and regeneration when the
  original queue route already has a local answer. Count physically
  observed baseline admissions and the subset required by the new path.

## Readout

Record typed exact finals, initially wrong drafts repaired, initially
exact drafts degraded, paired exact gains and losses, individual field
repairs lost and incorrect local outputs. Claim a quality advantage on a
cohort only after a complete run with at least one baseline repair, a
paired exact gain, zero losses, zero lost field repairs and zero
incorrect local outputs. Track call savings with no paired loss
separately. Reconstruct the baseline from its actual stages and rescore
offline under a provider network block. Keep the replay and the two
fresh cohorts separate.

    python sr-dual-brain-llm/scripts/benchmark_queue_source.py fixed --live /private/path/fixed
    python sr-dual-brain-llm/scripts/benchmark_queue_source.py natural --live /private/path/natural
    python sr-dual-brain-llm/scripts/benchmark_queue_source.py fixed --score /private/path/fixed/journal.json
