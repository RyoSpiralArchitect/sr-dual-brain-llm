# Explicit withdrawal under high question overlap

This is a diagnostic after the failed [transfer check](unconscious-selective-echo-2026-12-27.md).
Freeze the field at `d59dd13` and leave both published splits unchanged.
Use eight new authored topics, four English and four Japanese. Fork a
fresh single-seed state after one unrelated detour for each probe.
Use the same 128-dimensional question hash, seed 17, novelty 0.8, real
final QA binding, scripted controller and plain-answer canaries as the
selective echo experiment. Keep provider networking disabled.

Within each topic use the short request alone or the same request plus
its descriptive continuation. Both the deposited source and the quoted
text grow together. Each length has eight first probes per arm.

| Framing | Expected source |
| --- | --- |
| Literal request | Original |
| Keep directive before request | Original |
| Withdrawal before request | None |
| Previously recognized veto before request | None |
| Keep request and cancel alternative, before or after request | Original |
| Cancel request and keep alternative, before or after request | None |

For the last two rows the token multisets must be identical within
each pair. Require the fixture and code to be committed before execution.
The earlier holdout and these diagnostics must stay separate. Use the
existing baseline and selective implementations with no phrase additions,
score changes or tuning. All tests are offline and use scripted responses.

## Predictions and accounting

1. Longer quoted requests should increase the median withdrawal hash
   score and the number of short-withheld to long-delivered transitions
   relative to the opposite transition. Count both directions per language.
   A change in length also changes the words and content. Avoid inferring
   a causal effect from length alone.
2. With the directive words held fixed and their roles reversed, a
   token-multiset hash should assign identical rounded scores. Report
   whether each pair gives two releases, two refusals or discriminates the
   request correctly. Also check the final QA evidence in the consult.
3. Count literal retention and recognized vetoes separately. For every
   arm record positive omissions, wrong deliveries, field versus controller
   mismatches and scripted leaks. Keep all 128 probes per arm, even if a
   prediction fails. These are correlated contrasts on eight topics.
   There is no release gate or generated-answer claim for this diagnostic.
