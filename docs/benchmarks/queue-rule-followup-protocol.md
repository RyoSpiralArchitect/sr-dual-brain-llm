# Prospective follow-up on the 34 unsubmitted rule questions

This is a separate, one-attempt acquisition. Preserve the stopped original
archive, including the sixth question whose draft was admitted without
a native response ID. None of the first six questions is eligible.
Keep their outcomes out of the follow-up denominators. The original
forty-question decision stays incomplete.

The [pre-existing inventory](../../sr-dual-brain-llm/examples/queue_rule_followup_v1.json)
was written after the stop and before the follow-up. Its zero new requests
describes that point in time. Its SHA-256 is
`b867b3e601e5c293d1ce7aced836e31aaa2f3a3848140d105db39a13a7eff2fa`.
Reproduce all forty ledgers, the stopped journal and checkpoints, the
six comparison journals and their 353 distinct prior response IDs in
total before acquisition. Check the original ordered case digests for
all four panels. Invert the natural shuffle on the first four remaining
slots so the scheduler emits the original pairings. Leave the other three
panels unchanged. The concatenated pre-shuffle case digest is
`aa438959527106573886d7398eea57b652212c5d26316da248091820220ca9b0`.

Keep the [original protocol](queue-rule-reading-protocol.md) for all
prompts, policies, grades, order, thresholds, audit and failure handling.
Use gpt-6-luna, medium reasoning effort, 4,096 completion tokens and 24
seconds per admission. Allow at most four calls per arm and eight physical
admissions per question, shared across paired arms. Panel sizes are
4, 10, 10, 10, with physical caps 32, 80, 80, 80. The overall ceiling is
272 admissions in 17 waves of two. Stop later waves and panels after
a fatal error. Keep errors and missing usage. No continuation, retries,
repairs to critic JSON, substitutions of problems, or replacements of
failed requests.

Compare combined against reference within these 34, using the same
decision flags and the same per-arm solo prefix as before. Report grammar,
reader and space-sensitive variants separately. Report denominators,
paired gains and losses, call counts including reads, and input, completion
and reasoning tokens. An empty criterion remains unknown. A truncated
follow-up cannot pass. The follow-up cannot change the prior result
or authorize adoption.

## Reproduction

Use the stopped private directory as `--previous`. Supply one
`--exclude-journal` per earlier journal from the three replication rounds,
one retention run and two verifier panels. File order is immaterial.
The two commands below block network traffic.

```sh
python3 sr-dual-brain-llm/scripts/benchmark_queue_rule_followup.py \
  --previous "$STOPPED" --preflight "$@"
python3 sr-dual-brain-llm/scripts/benchmark_queue_rule_followup.py \
  --previous "$STOPPED" --score "$FOLLOWUP" "$@"
```

Here `"$@"` holds the six flag/path pairs. The separate `--live NEW_PRIVATE_DIR`
mode incurs cost and requires a clean commit. It refuses to open an existing
output directory. Run the offline regression tests with
`python3 -m pytest -q tests/test_queue_rule_read_benchmark.py`.
