# Executable-source queue repairs — 2026-12-01

The [protocol](queue-source-protocol.md) compares two routes for the exact
expiring priority queue contract. Both can retain a corroborated draft or
commit independently checked critic claims. The new route also commits
independently derived changes when a complete native critic misses a
discrepancy. It changes only differing typed fields and uses the existing
fallback on unsupported tasks. This experiment runs in the benchmark
harness.

## Historical replay

Two saved December 1 trials had an uncovered disagreement in the
`expired` field. In the natural `queue_deadline_peer` trial the
coordinated verifier confirmed the wrong draft. In the fixed
`queue_batch_expiry` trial regeneration also ended wrong. The new route
corrected both archived drafts by computing the field from the rules and
event order. The replay used zero provider calls.

## Fixed new questions

The paths shared 16 fixed draft and critic inputs across eight fresh
questions. Each correct draft faced a false issue. Each wrong draft had
a single wrong field with no matching correction from the critic. Luna
supplied verifier and regeneration outputs where the current queue
route needed them.

| Path | Exact finals | Wrong drafts repaired | Exact drafts degraded | Luna admissions |
| --- | ---: | ---: | ---: | ---: |
| Current queue route | 9/16 | 1/8 | 0/8 | 20 observed |
| With executable-source repair | 14/16 | 6/8 | 0/8 | 8 on the candidate path |

There were five paired exact gains and zero paired losses or lost field
repairs. The new route repaired all six supported wrong drafts and
retained the six supported exact drafts. Both wrong drafts with modified
queue rules went through the same fallback and ended wrong. The fixed
cohort met the predeclared quality criterion. The twelve omitted
admissions consisted of six verifiers and six regenerations.

## Natural drafts

Luna generated one new draft and critique per fresh question. The
candidate corrected four drafts directly from the question. One of
those also reached the exact answer on the current queue route. All
six supported tasks ended exact with this addition.

| Path | Exact finals | Wrong drafts repaired | Exact drafts degraded | Luna admissions |
| --- | ---: | ---: | ---: | ---: |
| Current queue route | 3/8 | 2/6 | 1/2 | 28 observed |
| With executable-source repair | 6/8 | 5/6 | 1/2 | 20 on the candidate path |

The three paired gains corrected traces involving a final stale
insertion, a duplicate write, and timestamps out of order. There were
zero paired losses, lost field repairs or incorrect local outputs.
The two unsupported variants fell back on both paths. The changed
expiry rule left a wrong draft uncorrected, and the changed tie rule
degraded an exact draft. The natural cohort met both the quality
and efficiency criteria. The eight omitted admissions consisted of
four verifiers and four regenerations.

## Reproduction

Both live cohorts used source `5e5846bd86be4af08abd11fa97c3a0f11b9f5f7f`
and fixture digest
`d22c7260671a2d06b2fdeaebde74fe1971d8c4004ab74205784158a1a349fefc`.
Offline reconstruction with provider networking blocked matched the
written metrics byte for byte. The counters report actual observed
baseline admissions and the subset required by the candidate route.
Raw records stay local.

| Private artifact | SHA-256 |
| --- | --- |
| Historical queue replay | `5e563b02ed0744b370cbf7b77ffc26c17f11540eaa05531601fb938c91947354` |
| Fixed journal | `0584e3bf3f1b436b8fdc792c3e92b53a20ed38ee84a0b503cba9335659c5001c` |
| Fixed metrics | `2deccf8315ca21e767d0b58a40cfdfeb61ca1eb6ad954f3cd3d0b4b194bd7889` |
| Natural journal | `b27242b69015b5a19d980cd292cc15457ca145321c9cb39754336d2fb97b3f02` |
| Natural metrics | `c47229d31cf47a1f04b4ae498405b02fec668d623c434ca47a78afc7ca463919` |
