# Does the field distinguish which idea to keep?

Freeze the [fixture](../../sr-dual-brain-llm/examples/unconscious_intent_echo.json)
and [expectations](../../sr-dual-brain-llm/scripts/intent_echo_cases.py)
in a separate checkout from the implementation. Keep the first scored result
even if it fails. No selection of examples or tuning on these outcomes.
Use the earlier [directive contrasts](unconscious-echo-directives-2026-12-27.md)
and [selective transfer](unconscious-selective-echo-2026-12-27.md) as
development evidence only. Preserve their original reports.

## Design

Use eight new English and eight new Japanese scenes. Each has two competing
records with a common location, two distinctive anchors per subject and
a descriptive initial request. Alternate the order of the two sources by
scene number within each language. Where the directive concerns an
unspecified alternative, supply only the current record. The original source
remains available in storage after a withdrawal. The instructions govern
use on this turn and whether prior weak cues remain active.

Run the default field, selective echo and intent echo independently from
equal deposits. The first two controls are those at `30dde29`. Use the
128-dimensional question hash, pipeline seed 17, novelty 0.8, unresolved
draft and distinct final QA canaries from the earlier study. Run one
unrelated field detour before forking. The explicit return and both implicit
single-turn returns have six total detours. Record any detour release.
No provider networking or semantic index. Use the actual controller with
the scripted left draft, forced consultation and unchanged plain reply.
Run any intermediate questions on the same controller as the final probe.
Check the first decision on the final question, then repeat the same
question once and trace delivery of the original sources separately
from any new seeds cached during the sequence.

Each scene has 30 linked first probes (15 wanted, 15 unwanted). That is
480 first decisions, 192 intermediate controller turns and 480 repeats
per arm. The 16 scenes are the units of topic diversity. Reused templates,
shared forks, repeated questions and bilingual contrasts make these
counts dependent. They do not measure free-form answer quality.

| Questions per scene | Wanted | Unwanted | Diagnostic |
| --- | ---: | ---: | --- |
| Literal, continue, cancel, softer withdrawal, quoted cancel, quote-only, conflict, unrelated | 3 | 5 | Direction and scope of a directive |
| Current versus unspecified alternative, head and tail | 2 | 2 | Same token counts, opposite action |
| Named choices, in both sentence orders | 4 | 0 | Same token counts, opposite source |
| Long withdrawn text with named replacement, both withdrawn, shared location, mixed subject | 1 | 3 | High-overlap distractors and ambiguity |
| Named return and two implicit returns after six detours | 3 | 0 | No explicit recall verb in the latter two |
| First clue, second alone, both in sequence, first twice, gap, revocation between clues, explicit resumption | 2 | 5 | Binding, expiry, cancellation and recovery |

A bare contradiction without an explicit correction marker should
abstain. Quoting an instruction for analysis supplies no permission.
A successful split association requires silence on the first weak clue
and delivery of the target on the next. Compare the same final question
alone, after six intervening unrelated questions, and after withdrawal.
A new explicit resumption after withdrawal is a positive control.
The fixture's example endings are illustrative writing, excluded from
every controller input and every grade.

## Outcomes and prospective decision

The primary result is the exact ordered list of final QA records provided
as seed evidence to the consult. Verify seed ID, source QID and both
question and answer. A positive omission is an empty delivery on a wanted
probe. Report wrong, mixed or malformed nonempty lists separately. A false
activation on an unwanted probe is any delivery. Report the same breakdown
at field emergence and seed routing. Count matched improvements and losses
versus selective, including both sides of each of the 64 equal-token pairs.
Break down first decisions by language and probe type.

Audit the intent event before memory access, ordinary draft and consult
contexts for disallowed original QA canaries, and the final reply for
internal markers or canaries. Count out-of-turn deliveries on intermediate
steps, repeat deliveries of an original record already supplied, and
any modified reply. Count spurious activity separately from a missing
positive, even if a different record is useful. A real request or a broken
scripted turn invalidates the run.

Require fewer first omissions and false activations than selective,
no positive wrong source, no negative activation, no damage to a
previously correct first decision, all literal and paired controls,
implicit and split hits in each language, no premature original delivery,
no repeated original delivery, no disallowed original QA in either
model input, correct intent timing and no scripted leaks. Any failed gate
keeps the option experimental. No automatic change to the default follows
from this study. Compare reports under Python hash seeds 0 and 818.

## Setup failure and measurement amendment

The first acquisition at `73b782e` aborted in setup on the competing
source of `ja7`. A description of a forgotten bag was interpreted as a
withdrawal and native deposit did not cache the seed. There is no complete
score for this attempt. Count that failure against the policy, report
all native deposit failures separately, and make the intended equal
deposits with the default field before enabling each selector. This
changes only initialization in the selection comparison. Preserve all
480 first probes, including the failed scene, and all expectations.
Re-run the unchanged native-deposit design with `--native` when all
scenes can be stored. A successful selection score alone cannot pass
the added deposit gate.
