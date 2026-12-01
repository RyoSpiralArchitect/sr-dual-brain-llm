# Independent queue-state corroboration

Evaluate a routing addition after a complete native `ok` or `issues`
review. The checker parses the exact expiring priority queue question
format and executes the event list with bounded local state. The parser
receives the question and requested field names. The comparison uses a
complete typed draft. When every value agrees, return the same draft
bytes. When values differ, commit only if validated atomic critic
proposals cover every discrepancy with matching replacements. Discard
proposals against already correct fields. Otherwise use the existing
coordinated policy with its original draft and critique.

## Frozen evaluation

- Replay both archived trials of `ok_event_expiry_queue` from November
  30. Report the original final and local routing result without another
  provider call.
- Freeze eight fresh queue questions and their deterministic oracles.
  Six use the supported contract. Two change the expiry boundary or the
  tie rule and should abstain. Each question supplies two controlled
  trials. An exact draft faces a false issue. A one-field wrong draft
  faces either a clean `ok` (three trials) or a mixed true and false
  critique (five trials). The fixed conditions inject a draft and critic
  envelope and measure the remaining baseline stages against Luna.
- On the same eight fresh questions, generate a fresh Luna draft and
  critique once per question. Keep the natural and fixed readouts
  separate. Shuffle each cohort with seed 1201, two trials per wave.
- Use standard `gpt-6-luna`, 24 seconds and 4,096 completion tokens per
  call. Disable retries, continuation, work products and critic fallback.
  Allow at most 32 admissions per cohort. On a fatal request or
  authorization error, record the current wave and stop. Preserve
  timeouts and malformed results in the denominator.
- The benchmark runs the baseline even if the candidate returned
  locally, so it can detect lost repairs. Compare actual baseline
  admissions with the admissions on the candidate path. A retained
  baseline also skips regeneration.

## Criteria

Compare exact finals, initially wrong drafts repaired, initially exact
drafts degraded, paired exact losses/gains, lost field repairs and any
incorrect local output. Quality advantage requires a complete cohort, at
least one observed baseline repair, one or more paired exact gains, and
no paired losses, lost field repairs, incorrect local outputs, repair
count reductions or additional degraded drafts. Report avoided
admissions without paired loss separately. Keep a complete cohort with
no repair opportunities visible as such. Evaluate once per cohort and
recompute all results with provider networking blocked.

    python sr-dual-brain-llm/scripts/benchmark_event_queue_check.py fixed --live /private/path/fixed
    python sr-dual-brain-llm/scripts/benchmark_event_queue_check.py natural --live /private/path/natural
    python sr-dual-brain-llm/scripts/benchmark_event_queue_check.py fixed --score /private/path/fixed/journal.json
