# Independent check after a native critic OK

Compare the current coordinated policy with one additional early return.
Use the original coordinated policy after any local abstention, mismatch,
or non-OK critic response. After a complete native OK with no issues or
fixes, eligible inline SQLite questions get one local, bounded,
read-only execution. Return the original draft bytes only when the result
covers every required field with exactly matching types and values. The
checker sees the question, field names, draft and critic metadata. It
does not receive the evaluator's answer values.

## Frozen comparisons

- Historical control: replay both saved `sqlite_filtered_peers` drafts
  and critiques from the November 27 verified-critic run. Check the
  earlier exact draft and the earlier missed repair separately. The
  historical verifier was skipped. A replay combining its neutral
  generation with a supplied verifier is a routing test.
- Fixed controls: one exact draft and one draft with the first field
  incremented by one per new SQL question, both with a valid injected
  critic OK. These are local controls, separate from the live denominator.
  Unsupported SQL may abstain. No wrong draft should be retained.
- Live holdout: twelve new questions, six SQLite and two each for Boolean,
  event and evidence tasks, at two independent drafts per question. All
  questions and oracles are fixed before any call. Shuffle each repetition
  using seed 3011 and run two trials per wave.
- Use standard `gpt-6-luna`, 24 seconds and 4,096 completion tokens per
  call, without retries, continuation, extra work products or critic
  fallback. Allow at most 96 live admissions. Stop on a fatal request
  contract, model or authorization error after recording the wave. Keep
  incomplete stages and other failures in the denominator.

Both policies share the live draft and critic. The new path commits its
original draft before any baseline verifier or regeneration is read. On
fallthrough it uses the same coordinated output, including the same
verifier and any regeneration. A retained baseline skips regeneration.
The benchmark measures the baseline even on locally confirmed drafts
so that it can detect a lost repair on the same sample. Report the
physical admissions separately from the new path's logical admissions,
including the exact baseline stages this path can skip.

## Readout

Report exact typed finals, wrong drafts repaired, exact drafts degraded,
paired exact losses, and repairs lost at the field level. Qualify on this
holdout only if the run is complete, contains both exact and wrong drafts
and at least one baseline repair, skips one or more admissions, and has
zero lost exact finals, zero lost field repairs and zero incorrect early
returns. Report the number of eligible SQL drafts and any natural false
OKs. Use the fixed and historical controls to show forced contradictions
even if the live model produces no false OKs on eligible inputs. Recompute
metrics offline from the private journal and do not retry for a pass.

## Supplemental forced-OK repair check

If the natural run yields no contradicted native OK on locally executable
SQL, measure the same six frozen, one-error SQL controls with the live
coordinated verifier and regeneration. Omit draft generation and inject
the same valid OK metadata used in the local controls. Include every SQL
question once in fixture order, including local abstentions, with a
separate cap of 12 Luna admissions and no retries. Score both outputs
against the frozen oracle, preserving each baseline repair, loss and
abstention. This control answers whether the route preserves repairs in
the presence of a forced critic miss. Keep it separate from the natural
run and its efficiency criterion.

    python sr-dual-brain-llm/scripts/benchmark_critic_ok_check.py --live /private/path/new-run
    python sr-dual-brain-llm/scripts/benchmark_critic_ok_check.py --score /private/path/new-run/journal.json
    python sr-dual-brain-llm/scripts/benchmark_critic_ok_check.py --live-forced-ok /private/path/forced-run
