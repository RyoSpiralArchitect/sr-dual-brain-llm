# Recognizing queue rules before verification

Two questions in the [matched Luna run](queue-matched-budget-2026-12-04.md)
described rules the interpreter could execute. Both reached the model verifier
because their wording differed. The new route reads the original question,
selects the insertion and expiration rules, and replays the written events.

## Where the check runs

* The service's `RightBrainModel` uses the core interpreter as a local critic.
  A complete, typed five-field draft receives an OK or specific corrections.
  With an external critic configured, the existing sanity check can override
  an erroneous OK. The usual critic, fallback and source-completion settings
  still govern that path.
* The matched benchmark runs the same interpreter after the native critic and
  before verification. It keeps the bytes of an exact draft, corrects differing
  fields from the trace, or hands control back to the existing coordination
  route. Selecting a profile uses the instruction text alone.

The recognizer checks the whole rule statement, event syntax and output
contract. FIFO resolves equal numerical priorities using the current entries'
insertion order. A removal and reinsertion gives the job a new position.
Timestamp-end expiration follows each consecutive group in written order,
including the final group. A later return to an earlier time starts another
group. Reversed tie direction, global timestamp grouping and exceptions to
the final sweep are distinct instructions.

## Original Luna responses

The private journal reproduces the published score byte for byte. Replaying
the new decision on the unchanged questions, drafts and native critiques
gives the following results. On the two questions whose rules remain outside
the interpreter, the replay uses the original downstream responses.

| Across ten recorded questions | Original cooperative route | Wording-aware route |
| --- | ---: | ---: |
| Exact finals | 9 | 10 |
| Initially wrong drafts repaired | 5/6 | 6/6 |
| Initially correct drafts preserved | 4/4 | 4/4 |
| Candidate admissions including shared drafts | 28 | 24 |

The FIFO repair changes `served`, `successes`, `expired` and `ignored`.
The timestamp-end question keeps its correct draft. The four omitted stages
were two verifier and two regeneration calls. Their original receipts contain
3,229 reasoning tokens, 4,531 completion tokens including reasoning, 2,787
input tokens and 35.21 seconds of summed serial stage time. This replay made
zero provider requests. Those stage times describe the recorded calls.

### Matching the shorter budget

For each question, truncate the recorded solo revision sequence to the number
of post-draft calls the new cooperative route would use. Select the last
complete answer within that prefix, including any regression. There are eight
two-call pairs and two four-call pairs. Both arms have 24 admissions and a
98,304-completion-token allowance in total.

| Matched historical responses | Solo revisions | Wording-aware cooperation |
| --- | ---: | ---: |
| Exact finals | 4/10 | 10/10 |
| Initially wrong drafts repaired | 1/6 | 6/6 |
| Initially correct drafts preserved | 3/4 | 4/4 |
| Observed reasoning tokens | 17,583 | 17,914 |

The first solo revision damaged the correct timestamp-end answer. A later
revision restored it in the original, longer run. This retrospective result
uses one recorded trajectory per question, including the two wordings that
motivated the change.

## Transfer to new wording

The first recognizer at `01db23c` handled 3/16 equivalent wordings on panels
A and B, including 0/7 FIFO-only items. It abstained on all 20 unsupported
variants. Those two panels then became development material for the clause
grammar. The final grammar recognizes 16/16 on them and still abstains on
20/20. All six known wording controls also pass.

A separate author froze [panel C](../../tests/test_queue_wording_transfer.py)
in `6890fb6` before the grammar was revised. The grammar author did not see
its phrases. We tested the fixed implementation at `b1b3685` and kept its
first results. These 23 questions share one new trace, with reinsertion,
repeated nonconsecutive timestamps and a pending job due at the final time.

| Panel C rule | Correct local decisions | Sent to coordinated fallback |
| --- | ---: | ---: |
| Equivalent FIFO wording | 3/6 | 3 |
| Equivalent timestamp-end wording | 2/3 | 1 |
| Both reworded together | 1/2 | 1 |
| Unsupported change to the rules | 0 local decisions | 10/10 |
| Different supported rule (strict expiry or alphabetical tie) | 2/2 | 0 |

Across the eight locally decided questions, all eight correct drafts were
retained byte for byte and all eight single-field errors were corrected.
The first recognizer, applied retrospectively to C, recognized 0/11
equivalent wordings. The final grammar recognizes 6/11. It accepts
“the order in which the tied jobs entered the queue, oldest first” and
still abstains on “whichever of the tied jobs still pending was inserted
first.” The coverage figures apply to English rule slots in this fixed
queue question format.

## Reproduction

From the repository root, run the public paired-draft panels and the integration
tests. Each positive panel item supplies a correct draft and a draft with one
wrong field. The expected fields come from independent traces. Replaying a
full model response requires access to the original private journal.
The [replayed grades and stage costs](queue-wording-routing-2026-12-04.metrics.json)
have SHA-256 `d2756198ae3d8efb18d8c33702eb9c9061e72117e12f2989c68fdcf3a1780b2a`.

```sh
python tests/test_queue_wording_controls.py
python tests/test_queue_wording_holdout.py
python tests/test_queue_wording_transfer.py
python -m pytest -q tests/test_queue_wording*.py tests/test_replay_queue_wording.py
python sr-dual-brain-llm/scripts/replay_queue_wording.py /path/to/original/journal.json
```
