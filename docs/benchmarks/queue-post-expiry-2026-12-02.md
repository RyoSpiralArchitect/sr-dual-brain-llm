# Queue expiration after each event — 2026-12-02

The [protocol](queue-post-expiry-protocol.md) compares the previous
[four-profile queue route](queue-rules-2026-12-02.md) with a route that
can also expire jobs after each event. The local interpreter selects
the timing, boundary and alphabetical tie-break from the complete
rule statement. In the post-event profiles it attempts the action
first and then sweeps expired jobs, including after a failed action or
the last event. Unrecognized rules use the existing fallback. The
change applies to the benchmark harness.

## Historical replay

The previously wrong natural trial, `rules_unknown_after_expiry`,
serves `past` at time 2 before the sweep removes `mild`. The saved
draft omitted that first serve, and the previous verifier confirmed
the wrong draft. The new route derives the correct answer from the
question and changes four fields in that draft. Replaying the previous
natural cohort increases exact finals from 9/10 to 10/10 and omits one
verifier call on that path. In the two saved fixed trials for the same
question it retains the exact draft and repairs the one-field error.
The replay makes no new model calls.

## Fixed new questions

Each of the ten new traces supplied one exact draft with a false
criticism and one one-field wrong draft with an OK or false-only
critique. Six traces use post-event profiles, two use pre-event
profiles, and two use unsupported rules. Luna provided verifier and
regeneration output where the previous route needed it.

| Path | Exact finals | Wrong drafts repaired | Exact drafts degraded | Provider admissions |
| --- | ---: | ---: | ---: | ---: |
| Previous queue route | 7/20 | 4/10 | 7/10 | 31 observed |
| With post-event expiry | 17/20 | 8/10 | 1/10 | 7 on the candidate path |

There were ten paired exact gains, from four extra repairs and six
preserved exact drafts. No exact finals or repaired fields were lost.
All sixteen supported results were locally exact. The four unsupported
trials took the same fallback on both paths. One baseline regeneration
reached its 24-second deadline and remained in the denominator. The
cohort met the frozen quality and efficiency criteria, omitting twelve
verifier and twelve regeneration calls on the candidate path.

## Natural drafts

Luna generated a fresh draft and critique for each of the ten questions.
The candidate selected the correct profile for all eight supported
questions. It retained one exact draft, applied two corroborated critic
repairs, and made five source-derived repairs.

| Path | Exact finals | Wrong drafts repaired | Exact drafts degraded | Provider admissions |
| --- | ---: | ---: | ---: | ---: |
| Previous queue route | 3/10 | 3/9 | 1/1 | 33 observed |
| With post-event expiry | 8/10 | 7/9 | 0/1 | 23 on the candidate path |

Five paired gains came from four additional repairs and one preserved
exact draft. All eight supported answers were exact, with zero paired
losses, lost field repairs, incorrect local outputs or profile
mismatches. Both unsupported variants used the same fallback and
ended wrong. Those variants choose ties by insertion order or sweep
once after a group of events at the same timestamp. The candidate
omitted six verifier and four regeneration calls. The cohort met the
frozen quality and efficiency criteria.

## Reproduction

Both runs used standard `gpt-6-luna` and frozen source
`552372d876409bd00a95972465521ab7e69c6cd3`. The fixture digest was
`7ec8ad6e983eb46753fd1768d9ac73d0750a78f85ee09303d4675a2dc1b9d046`.
Offline reconstruction matched both stored metric files byte for
byte. The previous eight metric files also reproduced byte for byte
with their original configurations. Raw provider records stay local.

| Private artifact | SHA-256 |
| --- | --- |
| Historical replay | `03d557dbf442a92712c48aebcc47085fb477670157b8fec6ca652d9cab6a993a` |
| Fixed journal | `6a17c655bd3d4c15c516309cf976fcc27d18963748342993fcd7cdc8252cda81` |
| Fixed metrics | `c62d94dc7590bc681e74f2986aa7e976e3a07e0a06c6db301498e12da3a67c47` |
| Natural journal | `f7f37d2e0cb5530e288c30aa09cff9c88e5d9c3f2df35e9de6f0be8320635e80` |
| Natural metrics | `858578ef8c831e080c34289dda8eaa1a4c3ee45a2fcfa9a9fd2c7e3c98059b5f` |
