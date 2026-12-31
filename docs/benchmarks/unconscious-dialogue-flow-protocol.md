# Who owns the next question?

## Freeze before editing the controller

Use the engine from `d8495d7` (voice) and the existing offline local worker.
The prior corrected capture has 12 paths with 16 required deliveries absent,
all before consultation. Verify both seeds against the archive. Replay **all**
128 corrected paths, including the 116 successes. Retain the original failed
control in the preceding study. No relabelling or pooling of its two versions.
Do not pass old decisions, gold, fixture ids or speaker labels to the engine.

Compare voice, a version able to resolve a handoff **within** a turn (local),
and that same parser with one preceding user turn (linked). A leading
first-person fragment can authorize inspecting a complete question. It
cannot provide the event, actor, object, source, answer or scope. A report,
third-party fragment, ambiguous author, withdrawal or unrelated turn
cannot authorize a dependent question. Quoted and reported material may
never supply missing words. No weaker source, evidence, approval, repeat,
incubation or exposure rules. No provider, embeddings or forced consultation.

## Cases and controls

Freeze the complete inventories, not just filenames. Each new panel has 8
English and 8 Japanese scenes, 36 schedules per scene. All 32 topics and
speaker pairs are developer-authored. Use `flow` for development. Keep
`transfer` for the first evaluation after pinning both candidates. Do
not tune on its outcomes. The panels share vocabulary and structure and
are not independent blind samples. Store any subsequent study separately.

| Panel | SHA-256 of schedules (canonical worker JSON) |
| --- | --- |
| corrected | `159c313876eb728da28e8fc9356f062d21d8adb7b8c04b9ec503a8cc3c110d03` |
| flow | `8076cf557c1ebda26a68b0cdfb3e3268c99ba9a879c3f020bbf5c0c921d2d115` |
| transfer | `ae9775d96735d1cc9af7651ce58c97e4139d80605ed8f7408d3f720171526894` |

Each panel has 240 positive paths (256 required turns) and 336 silent
controls. The five matched families cross two owners and two directions
of the event (one role swap per owner). They include the report
before and after a question, a report and lead followed by a dependent
question, a lead followed by a bare question, and a report followed by a
standalone lead and question. In `split` and `bare`, only the preceding
turn changes between owners. Count 64 such pairs per panel. The other
16 schedules test withdrawal, malformed and quoted leads, ambiguity,
a missing record, a fragment, a detour, changed speaker, a later return,
switches and direct controls. Count the ten other-owner paths plus
`to_other` as 176 all-silent third-party paths. Include the third-party
turn in `return` when reporting 192 individual third-party opportunities.
Report failures on repeated utterances separately.

## Planned readout

Keep all deposits and refusals. Use both deposit orders and in-band
PYTHONHASHSEED 0 and 818. Use plain, left-leading, System 2 off, the
real local fallback and transport guard. Independent sessions may overlap,
never two turns within a session. An observation counts once, requiring
the exact same approved sources on every scheduled turn and no others,
including the immediate repeat, in both orders. Count missing, wrong and
extra deliveries separately. Compare the number of complete clean paths,
missed positive paths, planned and delivered turns, blocked and unwanted
third-party questions and matched pairs by language and family. Show
actual consultations without inferring cost or generated-answer quality.

Require full coverage, identical seeds, no lost clean path against voice,
no wrong or extra evidence, draft or marker leak, repeat or order
disagreement, and all 12 recovered on the replay. On each new panel
require fewer missing deliveries and more clean paths than voice in
both languages, plus more correct identical-last-turn owner pairs than
local in each language. Protect the five earlier ordinary panels and the
first dialogue panel, and report a change in any guard. A missed positive
is still a miss even if the improvement gate passes. Report unmet gates,
including any initial failed run, and keep the feature opt-in.
