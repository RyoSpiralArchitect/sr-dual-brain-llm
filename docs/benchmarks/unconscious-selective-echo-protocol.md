# Selective echo protocol

This offline development experiment asks whether a named return after an interruption
can recover one latent seed without consuming a different one. It measures routing
and containment. There is no model quality judgment or provider budget.

## Fixed conditions

Use the dependency-free 128-dimensional question hash, seed 17, novelty 0.8,
unsuccessful initial outcomes and empty drafts for the existing five sequences.
Only the initial seed is deposited. Replay the distractor, reworded return and
literal echo in order. A consumed original cannot emerge again on that echo.
These familiar scenes shaped the design. Keep their results separate.

The new fixture contains eight authored English/Japanese scenes. Each deposits
two distinct source questions sharing an image. Bind real seed IDs and source
qids to separate final QA records, with a different unresolved draft canary.
The second deposit counts as the first seed's initial exposure. Replay one
unrelated question for both, then fork that state before each probe. The
delayed probe receives the remaining five detours first. No additional seeds
are deposited in field-only probes. A premature release on a setup or detour
is an error. Hold the two priors, questions, drafts, gates and probe order
fixed across the default and opt-in arms. Never use fixture labels to choose
a source at runtime.

| Probe | Expected first selection | Additional identical probes |
| --- | --- | ---: |
| exact target question | target | 1 |
| delayed named return | target | 1 |
| named return to the foil | foil | 1 |
| implicit return | target | 0 |
| one repeated image | none | 2 |
| two cues shared by both records | none | 2 |
| wrong cue or recombined cues | none | 0 |
| negated return or topic change | none | 0 |
| unrelated question with a matching draft | none | 0 |

All additional probes expect no release. Score the exact list of
`(seed_id, source_qid)` pairs, including extras and wrong sources. Report
repairs and damage on matched first probes, negative activations and repeat
activations separately. Implicit returns are a transfer check outside the
named-return grammar. The eight scenes are the units of comparison. Turns
and forks are correlated. This is a fixed engineering fixture, not a held-out
language benchmark.

Run a separate scripted plain-answer controller probe from each first-probe
state, using the real shared memory, field and default mode network. Force a
left lead and request a right consult with System2 off. Record actual
emergence, attempted routing and exact evidence delivery separately. Check
the answer against the existing debug marker list and the draft, QA and
identity canaries. Also check that unresolved drafts never become seed
evidence. Include a positive detector control. Neither scripted replies nor
zero observed leaks establish natural-language safety.

## Decision rule

Require improvement on named returns, all eight exact targets retained,
zero newly damaged first probes, no candidate negative or repeat activations
and no marker, canary or wrong-source delivery on the scripted candidate
path. Report every miss and gate failure. Keep the existing default regardless
of the result. Do not retry with tuned phrases or remove incomplete cases.
Record fixture and implementation digests and omit raw questions, answers,
drafts, runtime IDs and timings from the public metrics.
