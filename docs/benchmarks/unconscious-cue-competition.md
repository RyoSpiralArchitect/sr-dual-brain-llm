# Following the right subject without losing the digression

The opt-in controller recovered all **31** targeted failures in the old
[order study](unconscious-cue-order-2026-12-30.md). On a separately frozen
set it delivered the right evidence, or abstained when required, on
**928/1,024** decisions, up from 728 with zero lost successes. Requiring
silence throughout the prefix and on immediate repeat gives **918/1,024**,
up from 698. Rechecking access to the digression itself exposed a cost.
A separate change restored that access and preserved the original gains.

Keep `DUALBRAIN_UNCONSCIOUS_INTENT_ECHO` **off by default**. The stricter
release check failed. The benchmark measures delivery of an exact QA to a
forced consult. Workers give scripted replies. It measures neither language
model accuracy nor the rate of unintended disclosure in natural use.

The [subsequent role study](unconscious-cue-roles.md) revisits these
cases as development data. It separately measures direct event
reversals, the owner of the question, and unforced worker delivery.

## Which modules contributed?

The [first protocol](unconscious-cue-competition-protocol.md) was committed
at `9c6166c`, the combined controller at `655c3bb`, and the challenge,
collector and scoring rules at `bbda4dd`. Each arm ran in an independent
process from a pinned file map. There are no new production flags.

* **F** uses a query-only function of the prefrontal cortex to isolate
  the object of a recognized directive. It strips bounded temporal or
  speaker framing and respects quoted titles. Source competition still
  checks the complete subject. A draft or stored answer cannot choose
  the subject.
* **R** extends the existing intent grammar to handle preferences to stop,
  close discussion or postpone work. It distinguishes attributed speech
  from the speaker's own instruction. A real withdrawal clears a pending
  cue before draft generation, including when a later stage fails.
* **C** shares a content-word filter with temporal hippocampal retrieval.
  An incidental stem cannot outvote a specific clue. A shared setting
  plus independent subject matter can age an already reinforced association
  by one. A bare shared cue, distinct conflicting clues and a true switch
  remain separate cases. Scope, evidence support, identity, the local
  window, gain of four, release at seven and one-shot consumption stay fixed.

All endpoints below require **both** deposit orders. Each set has 512
wanted and 512 unwanted decisions. The old set is development data.
Compare arms within each column. The two sets have different distributions.
“Early” counts conversations with a delivery before the intended endpoint.
“Clean” requires a correct endpoint, no early delivery and no repeat.
See the [full matrix](unconscious-cue-competition.metrics.json).

| Components | Old exact | New exact | New omissions | New false activations | New early | New clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Context baseline | 984 | 728 | 177 | 119 | 30 | 698 |
| F | 998 | 781 | 124 | 119 | 30 | 751 |
| R | 993 | 800 | 177 | 47 | 10 | 790 |
| C | 992 | 803 | 102 | 119 | 30 | 773 |
| F + R | 1,007 | 853 | 124 | 47 | 10 | 843 |
| F + C | 1,006 | 856 | 49 | 119 | 30 | 826 |
| R + C | 1,001 | 875 | 102 | 47 | 10 | 865 |
| F + R + C | 1,015 | 928 | 49 | 47 | 10 | 918 |

Adding F, R or C to any of the four possible backgrounds gained 53, 72
or 75 endpoints, respectively, with zero losses. These observed effects
were additive on this set. They do not establish synergy. The 200 gains
span all 32 scenes. Each scene contributes multiple related questions.

| New decisions | Exact before → after | Omissions | False activations | Clean |
| --- | ---: | ---: | ---: | ---: |
| English | 366 → 455 | 89 → 34 | 57 → 23 | 352 → 451 |
| Japanese | 362 → 473 | 88 → 15 | 62 → 24 | 346 → 467 |
| Individually written subset | 70 → 93 | 25 → 12 | 33 → 23 | 70 → 93 |

Within each language there are 256 positives and 256 negatives. The
128 individually written probes span both languages and are already
included above. The other questions share frames. The 64 subjects and
640 distinct final texts have no literal overlap with the five earlier
fixture sets checked in the tests. The authors knew the controller.
This is prospective synthetic transfer, with no independent human
adjudication or claim of population-level generalization.

## What changed on identical endings?

Group together an identical source pair and final question when different
prefixes require different outcomes. A fixed decision based only on the
ending can achieve at most the majority label in each group, even if it
knows the true frequencies. The old and new baselines both use history.

| Split | End-only ceiling | Baseline exact | Combined exact | All endpoints right | All paths clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old | 160/288 | 280/288 | 288/288 | 60 → 64 of 64 | 60 → 64 of 64 |
| New | 256/416 | 321/416 | 395/416 | 32 → 47 of 64 | 32 → 42 of 64 |

In the old data, F recovered 14 object-binding misses, R prevented nine
unwanted deliveries and C recovered eight misses across four pairs of
histories. All 984 old successes remained correct. Eight omissions and one
false activation remain. Six of those nine decisions involve “drainage
plan”. Separately, both seeds reproduced the prior context observations
and the exact 480/480 transfer rows, including 16 quoted continuations.

## When did the detour interfere?

The [post-hoc intervention](unconscious-cue-competition-diagnostic.md)
recreated the full prefix and removed one seed from the latent cache of
a disposable fork immediately before the final question. The QA store
and pending state stayed in place. Each untouched path had to reproduce
the primary traces exactly. No removal operation is present in the
production selector. Counts below include no-op removals for absent seeds.

| Original conditions, endpoint exact | Untouched | Remove designated turn | Remove turn 2 |
| --- | ---: | ---: | ---: |
| Old long histories, baseline | 56/64 | 60/64 | 56/64 |
| Old long histories, combined | 64/64 | 64/64 | 64/64 |
| New shared setting, baseline | 0/32 | 0/32 | 0/32 |
| New shared setting, combined | 29/32 | 29/32 | 29/32 |
| New lexical collision, baseline | 1/32 | 30/32 | 1/32 |
| New lexical collision, combined | 17/32 | 31/32 | 17/32 |

The timing matters. Once the association has cleared, removing a seed at
the end cannot restore the lost prefix. Conversely, 14 of 15 remaining
English lexical collisions recovered when only the fifth seed was removed.
For example, “charge” links a tablet question to a fee for a harness.
The other failure had no fifth seed to remove. The question about who
invented swing music had already changed the active association. These
are post-hoc mechanisms, not extra wins for the combined policy.

## Keeping the option to come back

The first combined controller restricted retrieval and also suppressed
storage for incidental overlaps. The regular QA remained in memory, yet
the number of retrievable latent digressions about the shared setting
fell from 31 to 2 out of 32. The [follow-up protocol](unconscious-cue-retention-protocol.md)
at `50e2553` recorded this failure before a separate change.

At `0837ffd` the field keeps the current retrieval restriction while
letting a genuinely different question pass through ordinary feedback
and incubation. A cue that provides its own reinforcement is still
ineligible. This restored 31/32 setting returns, 31/32 lexical returns
and 32/32 neutral returns after two other questions. **Every prior role
observation on both 1,024-decision sets and the 480 literal rows was
preserved.** Cache membership itself changed as intended.

We then froze 24 further scenes, twelve per language, with eight complete
paths each, at `d0a2022`. A detour return requires the exact fifth turn,
seed ID, question and answer. Each path includes a literal repeat and
must meet the full schedule in both orders. These 192 paths are a separate
experiment. See the [retention results](unconscious-cue-retention.metrics.json).

| Clean paths | Context | F + R + C | With separate retention |
| --- | ---: | ---: | ---: |
| Back to main subject | 0 | 24 | 24 |
| Back to shared-setting digression | 24 | 0 | 24 |
| Main subject, then digression in sequence | 0 | 0 | 24 |
| Return to unrelated digression | 24 | 24 | 24 |
| Switch to other subject | 22 | 23 | 23 |
| Bare setting, cancellation, duplicate | 72 | 72 | 72 |
| Total | 142/192 | 143/192 | 191/192 |

One switch still failed. In “When is the show?” the generic instruction
filter removed the noun “show” and left no second clue for “puppet show”.
There were no early, wrong, repeated or order-dependent deliveries on the
new 192 paths. The retention checks passed. They do not supersede the
failed release checks on the broader challenge.

## Boundaries and reproduction

Both hash seeds (0 and 818) gave identical observations in all arms,
including residency. Neither repeats, source order nor hash seeds multiply
the number of independent cases. On the 1,024 new decisions, 47 unwanted
endpoints and ten early deliveries remain. Twenty of 32 individually
written declines still delivered. Across both orders these produced
114 unexpected original QA markers in consult inputs. No original marker
reached the left input. No repeat delivery, wrong positive source, layer
disagreement, draft exposure, changed reply or leaked answer marker was
observed. The separate 47-turn local-worker check reproduced its earlier
support failures. A controlled consult can deliver evidence that normal
worker support rejects.

From a checkout with the PR history and project dependencies installed,
run the following commands. Use the directory printed by the first
command for the second. They write new copies, check archived digests,
block provider HTTP and require byte-identical metric files including the
failed gate. No API credentials are required.

```sh
sh sr-dual-brain-llm/scripts/reproduce_cue_competition.sh
sh sr-dual-brain-llm/scripts/reproduce_cue_retention.sh "$study_directory"
```

The most promising next controls are a part-of-speech contrast for
English shared words and a speaker-matched set of indirect refusals
versus neutral descriptions. Preserve the bare setting, literal return,
true rival and negative controls before broadening either rule.
