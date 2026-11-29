# Independent SQLite check after a critic OK — 2026-11-30

The [protocol](critic-ok-check-protocol.md) adds a local early return to
the [coordinated policy](coordinated-critic-2026-11-28.md). When a valid
native critic returns OK and a bounded SQLite execution confirms every
typed answer value, the candidate returns the original draft bytes. It
uses the existing coordinated path for a mismatch, an abstention or
critic issues. The experiment tests this change in the benchmark runner.

## Natural holdout

All 24 pairs completed on standard `gpt-6-luna`. Each of the 12 new
questions had two separate drafts. Both paths shared each draft and
critique, and the candidate committed a local return before the baseline
ran its verifier.

| Path | Exact finals | Wrong drafts repaired | Exact drafts degraded | Luna admissions |
| --- | ---: | ---: | ---: | ---: |
| Coordinated | 22/24 | 2/2 | 2/22 | 83 observed |
| Coordinated with the local OK check | 22/24 | 2/2 | 2/22 | 71 on the candidate path |

The predeclared holdout criterion passed. There were zero paired exact
losses or gains, zero lost field repairs and zero incorrect early
returns. Ten direct returns removed ten verifier and two regeneration
admissions, a reduction of 14.5%. The benchmark still measured all 83
baseline calls. The omitted stages accounted for 7,946 input and 14,160
completion tokens in the observed receipts. Local confirmation had a
median duration of 0.43 ms on the ten retained trials.

All 12 SQL trials had an exact draft and a native OK. The check confirmed
10 drafts and abstained in both repetitions of the compound-CTE
question because its read was outside the local allowlist. The two
natural repairs were a logic draft with critic issues and a source
reachability draft with a false OK. Both followed the existing
coordinated path. Both repetitions of the expiring-queue question
started exact and ended wrong under both paths. The local check abstains
on non-SQL tasks.

## Historical SQL replay

Both archived `sqlite_filtered_peers` critiques from November 27 said
OK. The local check confirmed the exact draft. It found that the other
draft used `leading_ids=37` instead of `30` and `no_away=5` instead of
`2`, then deferred to the coordinated route. The historical protocol
skipped verification on that trial. With a supplied SQLite-derived
verifier and the saved neutral regeneration the routing replay returned
the archived exact repair. This replay used zero Luna calls.

## Forced critic misses on the new SQL questions

The local controls paired an exact and a one-error draft for each SQL
question with a supplied OK. The checker retained five exact drafts,
detected the wrong field in five erroneous drafts, and abstained on the
two compound-CTE drafts. Across the six erroneous inputs, it retained
zero.

The natural cohort contained no false OK on executable SQL, so the
supplemental live control passed all six one-error drafts and supplied OKs
to the existing coordinated verifier and regeneration. Both paths
repaired all six, including the abstention. The two paths shared all
12 Luna admissions in this control. This isolates the fallback after a
critic miss. The OKs and errors in this control were supplied fixtures.

The eligible shape is limited to exactly framed inline SQLite with one
fully typed result row. Python 3.10 lacks the SQLite connection limits
required by the checker, so it defers SQL to the coordinated route.

## Reproduction

The natural run used source `0b827547d851f4873237da9d2232ce007633057b`.
The supplemental forced-OK control used
`d65734a0629c541938710a1dfcec858ca8b33bc0`. Both used the fixture digest
`e9a758759742c5ca9d2bff18c3c9b42387af5976f46aef75d0b860fd1aa88f2c`
and SQLite 3.45.3. Both metric files matched offline rescoring byte for
byte with provider networking blocked.

| Private artifact | SHA-256 |
| --- | --- |
| Natural journal | `c9b39064cffbbb29b509f6400d30edb9b33c283784d6542a78dc864cbcc487fe` |
| Natural metrics | `ee17f41cc733aa58a055f0862613b37ed5dc901408fe7c1977ae428c10aa237c` |
| Forced-OK journal | `53ad8aa6da9d2b1569ffdf67f61b69bcd983d31002871c037049b72af94762f3` |
| Forced-OK metrics | `f7ee2d89f1b01f2020e8a353ed4b47d9f95f357e79b073a2d239a384fc99cc19` |
| Fixed local controls | `a2cc614a9d3605ed97af195828d8bcc757f915dd7b8ef439adcd2e63d3af3ed9` |
| Historical replay | `5e8a6875990ab219dd9b408143945a5b58d3d278edb3896718f60c97a21edb47` |
