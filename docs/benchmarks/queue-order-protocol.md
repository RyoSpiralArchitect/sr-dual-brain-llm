# FIFO ties and expiration at the end of a timestamp

The comparison starts with the [eight-profile queue route](queue-post-expiry-2026-12-02.md).
The candidate also accepts two explicit rules, separately or together.
FIFO selects the first currently pending insertion among jobs with the lowest numerical
priority. A rejected duplicate keeps its position. A successful reinsertion takes a
new position. Timestamp-end expiration sweeps at the end of each consecutive run
of equal numeric timestamps in written order, including the final run. A sweep
uses that run's timestamp and the declared strict or inclusive boundary.

## Saved trials

Replay `post_unknown_fifo` and `post_unknown_end_of_timestamp` from the previous
natural journal using the saved draft and critique with provider access blocked.
Check the raw digest and reproduce the previous metrics before comparing the new
route. Report both changes, any saved downstream admissions, and any missing input.
Keep the archived questions out of the fresh evaluation.

## Fresh trials

Freeze ten new traces, their expected profiles and manually checked answers before
live inference. Six probe the new rules (two FIFO, two timestamp-end, two combined).
Two controls exercise existing profiles. Two more exercise unrecognized rules.
The reference and candidate share each question, draft and critique. The routing
code takes only the question, field names and native stages as inputs.

* Fixed cohort, 20 trials. For each trace, inject one exact draft with a false issue
  and one single-field error with an OK or false-only critique.
* Natural cohort, 10 trials. Obtain one fresh draft and one critique from Luna
  for each question. Preserve incomplete and failed stages in the denominators.
* Use standard `gpt-6-luna`, 4,096 completion tokens and 24 seconds per call.
  Disable retries, continuation, work products and local critic fallback. Use the
  existing seed 1201, two trials per wave and at most 40 admissions per cohort.
  Halt on a fatal response after the current wave. Use a new private directory per run.

The reference physically runs verification and regeneration as needed. The candidate
chooses its local answer before seeing the reference result and shares the reference
fallback whenever needed. Count observed baseline admissions and the subset required
on the candidate path. Record verifier and regeneration savings separately.

## Evaluation

Report final exact answers, wrong drafts repaired, initially exact drafts degraded,
paired exact gains and losses, lost field repairs, incorrect local answers and
profile mismatches. Check exact draft preservation separately from paired losses,
including on both unsupported controls. The previous quality gate requires a
complete cohort, a baseline repair and a paired gain with zero losses, lost field
repairs, incorrect local answers or profile mismatches. Its efficiency gate
requires the same safeguards and at least one omitted admission. Report whether
all initially exact drafts survived, with the observed denominator.

Run the scorer again with the provider network blocked and compare the serialized
metrics byte for byte.

    python sr-dual-brain-llm/scripts/benchmark_queue_order.py fixed --live /private/path/fixed
    python sr-dual-brain-llm/scripts/benchmark_queue_order.py natural --live /private/path/natural
    python sr-dual-brain-llm/scripts/benchmark_queue_order.py natural --score /private/path/natural/journal.json
