# Can a blind rule read replace one regeneration?

The [field reconciliation replay](queue-field-reconciliation-2026-12-04.md)
left uncertainty about how to handle unfamiliar rule language without
damaging a valid draft. This is one prospective, paired engineering trial.
The extra grammar and reader are research options. Neither changes the
ordinary assistant or the default queue policy.

## Before acquisition

Freeze the parser and correction decisions at `5b18d9c` before authoring
the [hand ledgers](../../sr-dual-brain-llm/examples/queue_rule_read_v1.json).
The frozen SHA-256 of the forty ordered, rendered cases including answers
and labels is
`c4a39867bd6fa08698c339632798d30242fd17b49157fdff0e2c7ef25955e834`.
Each of four panels contains two or three items per stratum. Within each
panel use the existing natural trial schedule with seed 1201.

- Ten rulebooks are already recognized by the policy in PR #123.
- Ten leave just one clause unresolved, five each for expiry timing and ties.
- Ten leave both clauses unresolved.
- Ten change the meaning beyond the menu, five each for timing and ties.
  Examples include sweeping only before a put and using the first admission
  of a name across all lifetimes.

Each hand trace must match an independent insertion ledger. All thirty
in-menu traces must also match the earlier list simulator. Require a
different delivered answer on changing just the boundary inequality,
changing the timing to any other supported phase, or changing the tie
to any other supported order. Exclude prior rulebooks and event structures
(command sequence with the sign of each clock change) from the forty cases
in the replication, retention and verifier-JSON suites. Keep earlier data
out of the prospective counts.

The offline challenge includes the ten original projection probes, five
countermodels, reversed meanings, incomplete end-of-input rules and
correlated reader and verifier errors. Stop before live acquisition on
a wrong automatic correction. The frozen literal veto also rejects all
220 incorrect supported-label combinations on these forty fixtures when
given perfect quotes. It refuses two of twenty correct readings. These
are known limitations of this suite and preflight, not model results.

## Experimental arms

- **Reference** reproduces PR #123 with extended source derivation,
  structured verification and field reconciliation.
- **Grammar** adds whole-clause recognition of timing and tie direction.
  A fully resolved derivation can return after draft and critique.
- **Reader** substitutes one rule-only classification for the fourth call
  when the reference could not read the rules and admitted both verification
  and regeneration. The request contains eight numbered rulebook lines and
  the unresolved axes. It has no event trace, draft, claim, verification,
  revision, outcome, identifier or evaluator label. Require every requested
  label and exact source line. A scope conflict, unsupported label, bad
  quotation or ambiguity keeps the draft.
- **Combined** uses the grammar first. For remaining eligible cases it uses
  the identical blind request. A newly recognized partial clause can veto
  a conflicting label. A partial response cannot be completed locally.
- **Reader with spaces** and **combined with spaces** are secondary
  sensitivity checks on the same calls.

On the ordinary read path, require agreement on all five typed verifier
values with evidence, an independent calculation using the selected rules,
and a structural contradiction in the draft. An exhausted projection
search cannot authorize an edit. The spaces variant can also repair a
spaced answer when all four counts agree with the draft and verifier,
and splitting on individual ASCII spaces reproduces the exact ordered
names. It still requires a typed, evidenced verifier record for every
field. Its served string may disagree. Grade all delivered JSON fields
with exact types and reject duplicate keys.

## Admissions and audit

Use `gpt-6-luna` at medium reasoning effort. Cap each call at 4,096
completion tokens and 24 seconds. Use one fresh draft per case, one
critique and the reference's actual downstream calls. Collect a blind
rule read after the reference and ordinary solo chain, only when eligible.
A provider call used instead of regeneration counts in full. Fixed order
and shared calls make these paired contrasts dependent. Serial stage
timings do not establish end-to-end speedup.

For each arm use the solo prefix of exactly the same admitted length,
starting with the same draft. No solo answer can supply verification
or a coordinated final. Each arm has two to four calls. The physical
ceiling is eight per row, eighty per panel and 320 overall, within the
original allowance of 360. There is only one acquired reference
regeneration per row. Replay the PR #122 source and field factors as
secondary observations. Mark a different regeneration request or a
missing verifier unobserved, with no extra acquisitions.

Run in waves of two. Checkpoint each native request and terminal receipt,
then the completed row. Use a fresh private directory and a clean source
commit. Attempt each stage once, with continuations and critic JSON repair
disabled. Keep timeouts, malformed completions, interrupted prefixes and
unobserved rows. Stop later waves and panels after fatal HTTP, transport,
admission or checkpoint errors. Audit every question, request, completion,
revision prefix, delivered arm, physical count and response ID. Compare
IDs against the six previous journals covering 324 recorded responses.
Report input, completion and reasoning usage separately. Reasoning tokens
are part of completion usage.

## Decision

The primary comparison is combined against reference on all forty rows.
Require complete matched pairs, unique IDs, full token accounting, no
degradation of initially exact drafts, no lost reference exact answer,
strictly more semantic errors converted to exact answers, no additional
verifier calls and fewer total calls including rule reads. Require at
least one exact draft, semantic error, grammar shortcut and combined
reader substitution. An empty relevant denominator leaves that criterion
undetermined. Record paired wins and losses, status and costs per panel
and stratum, including both solo and reference. Evaluate the standalone
reader at equal calls and the grammar on its omitted calls. No adoption
decision follows from one run.

## Reproduction

Run from the repository root with project dependencies installed.

```sh
python3 -m pytest -q tests/test_queue_rule_reader.py tests/test_queue_rule_read_benchmark.py
python3 sr-dual-brain-llm/scripts/benchmark_queue_rule_read.py --score "$PRIVATE_RUN"
```

Append one `--exclude-journal PATH` per earlier journal to audit cross-run
IDs. The offline scorer disables provider networking. Only the explicit
`--live NEW_PRIVATE_DIR` mode acquires responses and incurs cost.
