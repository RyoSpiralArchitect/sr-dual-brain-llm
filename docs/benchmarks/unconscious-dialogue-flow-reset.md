# Isolate the previous speaker

Retain the original local control `64c6235`. Development tests exposed
two issues beyond handoff state. The earlier reader did not recognize
an inverted introduction such as “Here it is”, and one-resident
tests showed that it could fall back to a lexical match on reported
questions. The candidate `306e60a` also tightens these boundaries.

Before running transfer, introduce a paired control (reset) with
exactly that same parser, event reader, worker and retrieval policy.
In a separate extraction of the pinned engine, make the call in
`UnconsciousField.resolve_intent` pass `previous=None`. Verify
the source file set, exact edit and independent runtime hashes
with `scripts/build_dialogue_reset.py`. No runtime flag or alternate
path in production. Compare both orders, seeds and all turns.

On corrected replay the two readers must agree exactly. On each new
panel require no change to the single-turn questions and unrelated
controls, more clean identical-last-turn owner pairs for each language,
no loss, full coverage and reproducible seeds. Report the two earlier
controls even if this stricter comparison fails. This diagnostic does
not change the predeclared coverage gate. Do not edit the candidates
based on the transfer results.
