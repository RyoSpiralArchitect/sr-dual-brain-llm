# Source-bound expiration and tie rules

Compare PR #118's queue route with one that recognizes two more exact
rule clauses. The question must specify when a pending job expires and
which name wins a priority tie. The candidate recognizes both choices
on each axis, including their combinations. The remaining contract and
event syntax are unchanged. The critic cannot select the rule profile.
An unknown, missing, or conflicting rule clause leaves the question on
the coordinated fallback. An eligible draft still needs a complete
native critique and a complete typed answer. The candidate preserves an
exact draft byte for byte and patches only independently derived
discrepancies.

## Frozen comparisons

- Replay the two natural misses from the PR #118 benchmark offline.
  Record whether the candidate retains the degraded exact draft or
  repairs the wrong one. Do not request model outputs during replay.
- Author eight fresh traces, two per expiry and tie combination, plus
  two traces with unsupported rules. Use independent evaluator
  oracles. Each switched rule must affect the trace in at least one
  measured field. For the fixed cohort, inject an exact draft with a
  false issue and a one-field wrong draft with an OK or false-only
  critique for each question. The evaluator labels are kept out of
  the runtime check.
- On the same ten fresh questions, generate one Luna draft and critique
  per question. Keep fixed and natural results separate. Randomize each
  cohort with seed 1201 and run two trials per wave.
- Compare matched initial stages. Run verifier and regeneration only
  when the original queue route needs them. The candidate selects any
  local output before reading those two stages. Count actual baseline
  calls and the subset needed by the candidate. Use standard
  `gpt-6-luna`, 24 seconds and 4,096 completion tokens per call, without
  retries, continuation, work products or local critic fallback. Allow
  at most 40 calls per cohort. Preserve partial results and stop after
  the current wave on a fatal request or authorization failure.

## Readout

Report the profiles recognized, exact finals, wrong drafts repaired,
exact drafts degraded, paired exact gains and losses, lost field
repairs and incorrect local outputs. The quality criterion requires a
complete run, at least one baseline repair, at least one paired exact
gain, and zero paired losses, lost field repairs, incorrect local
outputs or profile mismatches. The efficiency criterion requires calls
avoided without those losses or mismatches. Both unsupported controls
must stay on the existing fallback. Reconstruct matched receipts and
rescore offline. Keep historical replay, fixed controls and natural
drafts separate.

    python sr-dual-brain-llm/scripts/benchmark_queue_rules.py fixed --live /private/path/fixed
    python sr-dual-brain-llm/scripts/benchmark_queue_rules.py natural --live /private/path/natural
    python sr-dual-brain-llm/scripts/benchmark_queue_rules.py fixed --score /private/path/fixed/journal.json
