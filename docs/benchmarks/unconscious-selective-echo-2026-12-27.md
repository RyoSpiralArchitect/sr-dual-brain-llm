# Selective seed reactivation — 2026-12-27

## First run

The [frozen protocol](unconscious-selective-echo-protocol.md) and scenes
landed at `719bb82`. The [first run](unconscious-selective-echo-2026-12-27.initial.metrics.json)
at `90e1587` **failed**. It recovered all 16 named returns, kept the eight
literal echoes and blocked four false releases on explicit topic changes.
However, it introduced a wrong selection and delivered the wrong QA record
on the Japanese ambiguity control `j2`. That is 20 repairs and one regression
on 72 paired first probes. A different Python hash seed produced an identical
JSON file. The failed run remains part of the evidence.

Both records contained every named cue. In one record the cues lay on
opposite sides of a comma. The original implementation discarded that
candidate before checking uniqueness, so the other record won by punctuation.

## Diagnostic follow-up

Freeze the question vocabulary, windows, thresholds, cases and labels. Test
one change. A second bound, in-scope seed containing all the named cues
anywhere should prevent a unique selection. The single remaining candidate
must still meet the original same-clause, eight-content-term proximity
requirement. Test both cache orders with punctuation and distance contrasts
in English and Japanese. An isolated dispersed match must remain insufficient.

Any replay on these same scenes is a development check after seeing the
failure. The original decision stands and the feature stays off by default.
