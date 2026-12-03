# Run queue expiration after the action when the rule says so

Compare the four-profile queue route with one that also recognizes an
exact rule statement placing expiration after every event. For a
post-event question, first attempt the put or serve using the pending
jobs as they are, then sweep expired jobs at that event's time. This
includes the final event, newly inserted jobs, and failed actions.
Expiry uses the declared strict or inclusive boundary. Equal priority
uses the declared alphabetical direction. Pre-event questions preserve
their existing behavior. An unrecognized or conflicting rule uses the
existing fallback.

Both policies require a complete native critique and a typed draft
before using a local result. Both preserve a fully corroborated draft
byte for byte and patch only mismatched fields when supported by the
queue interpretation. The interpreter sees the question and field
names. It does not consult benchmark truth or profile labels.

## Frozen comparisons

- Replay the saved natural trial `rules_unknown_after_expiry` and its
  two fixed controls with network access blocked. Preserve the baseline receipt.
- Use ten new traces, six post-event questions spanning all four
  boundary and tie combinations, two pre-event controls, and two
  controls with unsupported rules. In the fixed cohort, inject an exact
  draft with a false issue and a one-field wrong draft with an OK or
  false-only critique for every question. Independent evaluator
  oracles and expected profiles are fixed before any call.
- For the separate natural cohort, ask Luna for one fresh draft and
  critique per question. Both arms share those samples. Shuffle the
  fixed and natural cohorts with seed 1201 and run two trials per wave.
- The baseline runs verifier and regeneration only where it needs
  them. The candidate chooses any local answer before reading the
  comparison. Compare physical baseline admissions with the subset
  needed by the candidate. Use standard `gpt-6-luna`, a 24-second cap
  and 4,096 completion tokens per call, no retries, continuation, work
  products or local critic fallback. Cap each cohort at 40 admissions.
  Preserve partial results and stop after the current wave on a fatal
  request or authorization error.

## Readout

Report exact finals, wrong drafts repaired, exact drafts degraded,
paired gains and losses, individual field repairs lost, incorrect
local outputs and profile mismatches. Require at least one baseline
repair and a paired gain for a quality advantage. Require saved calls
for an efficiency advantage. Both require a complete cohort with no
paired losses, lost field repairs, incorrect local outputs or profile
mismatches. Unsupported controls must keep the existing fallback.
Reconstruct the matched receipts and rescore offline.

    python sr-dual-brain-llm/scripts/benchmark_queue_post_expiry.py fixed --live /private/path/fixed
    python sr-dual-brain-llm/scripts/benchmark_queue_post_expiry.py natural --live /private/path/natural
    python sr-dual-brain-llm/scripts/benchmark_queue_post_expiry.py fixed --score /private/path/fixed/journal.json
