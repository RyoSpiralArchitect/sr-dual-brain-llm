# Intent echo transfer check

Freeze the policy at `540cf95a233a34d2ebebcb87ac12937af187a575` before
writing the [new fixture](../../sr-dual-brain-llm/examples/unconscious_intent_echo_transfer.json).
The first study is now development evidence. Use the same three controllers,
gates and exact QA source grades as in the
[first protocol](unconscious-intent-echo-protocol.md). Keep this transfer
check separate. Retain the first outcome, including setup and gate failures.

Use 16 new scenes. There are eight per language, with all new requests,
competing subjects, detours and directive templates. Test that the literal
questions and history turns are disjoint from development. Keep the four
equal-token contrasts per scene. A pair counts only if both final evidence
lists match their assigned roles. The changed language includes passive
cancellation, quoted labels, indirect wording and conflicting directives.

The split-cue arm now puts a complete unrelated controller turn between
the two clues. Compare the same final question alone, after withdrawal
and after six intervening turns. Never supply the labels to the controller.
Per arm count 240 positive and 240 negative first probes, 208 intermediate
turns and 480 repeats for a total of 1,168 scripted controller turns.
There are 402 distinct final question strings. The repeated contrasts are
dependent. Count any original source on a repeat and require zero alongside
the earlier same-source check. Also require no difference between field,
route and verified evidence identity. Report any unsolicited model context
even if no seed is delivered.

Use native deposits as primary. If a policy rejects a deposit, the native
study is incomplete. In that case run the same questions on equal existing
deposits as a separate diagnostic and retain the deposit failure gate.
No further tuning on these 16 scenes. No live model, no semantic backend
and no change to default settings.

Run both Python hash seeds 0 and 818 from the root with dependencies installed.

```sh
PYTHONHASHSEED=0 python3 sr-dual-brain-llm/scripts/benchmark_unconscious_intent_echo.py --transfer --native
PYTHONHASHSEED=818 python3 sr-dual-brain-llm/scripts/benchmark_unconscious_intent_echo.py --transfer --native
```

The runner blocks HTTP transports. It prints a complete JSON report before
a failed decision gate exits with status 1. The optional `--rows NEW_FILE`
records source roles, event order and delivery checks without source text,
answers or native identifiers.
