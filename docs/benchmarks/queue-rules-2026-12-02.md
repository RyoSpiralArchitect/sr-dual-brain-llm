# Source-bound queue rule profiles — 2026-12-02

The [protocol](queue-rules-protocol.md) compares the previous
[executable-source queue route](queue-source-2026-12-01.md) with a route
that reads the expiration boundary and the name tie-break from the
question. It checks the full rule statement before executing the inline
trace. Expiry can be strict or inclusive, and a priority tie can favor
the alphabetically earliest or latest name. These two axes produce four
profiles. An unrecognized rule statement uses the existing fallback.
The change applies to the benchmark harness.

## Historical replay

On the two remaining natural misses from December 1, the inclusive
profile repaired `served` and `ignored` in one draft. The latest-name
profile preserved the other exact draft byte for byte. The offline
counterfactual raised the earlier natural result from 6/8 to 8/8 and
the earlier fixed result from 14/16 to 16/16. It added no model calls.

## Fixed new questions

The ten fresh questions represent each recognized profile twice, with
two controls that use insertion order for ties or expire jobs after
each event. Each question contributed an exact draft with a false
critique and a one-field wrong draft with an OK or false-only critique.
Luna ran the verifier and regeneration for the existing route where
needed.

| Path | Exact finals | Wrong drafts repaired | Exact drafts degraded | Provider admissions |
| --- | ---: | ---: | ---: | ---: |
| Previous queue route | 12/20 | 5/10 | 3/10 | 31 observed |
| With rule profiles | 18/20 | 9/10 | 1/10 | 8 on the candidate path |

The candidate gained six exact finals in paired comparisons, including
four repairs and two preserved exact drafts. There were zero paired
losses or lost field repairs. All sixteen supported results were
locally exact, with two retained drafts and two patched drafts per
profile. Both unsupported cases always used the shared fallback.
The cohort met the predeclared quality and efficiency criteria. Twelve
verifier calls and eleven regenerations were omitted on the candidate
path.

## Natural drafts

Luna generated a fresh draft and critique for each of the same ten
questions. The candidate selected each of the four profiles twice.
On those eight questions it retained one exact draft verbatim, applied
two corroborated critic repairs, and made five source-derived repairs.

| Path | Exact finals | Wrong drafts repaired | Exact drafts degraded | Provider admissions |
| --- | ---: | ---: | ---: | ---: |
| Previous queue route | 6/10 | 4/8 | 0/2 | 34 observed |
| With rule profiles | 9/10 | 7/8 | 0/2 | 22 on the candidate path |

Three paired gains came from the strict/latest, inclusive/earliest
and inclusive/latest profiles. There were zero paired losses, lost
field repairs, incorrect local outputs or profile mismatches. Both
unsupported variants used the same fallback. Insertion-order ties
ended exact, and expiration after each event remained wrong. The
cohort met the predeclared quality and efficiency criteria. The
candidate omitted six verifiers and six regenerations, or 35.3% of
the baseline's admitted calls.

## Reproduction

Both runs used `gpt-6-luna` and frozen source
`8a62ef11f6da8a66e9b5f22e93593c1e4d6a2fef`. Fixture digest:
`b66d21f78f7a8ce9851776f4f57bedb55335e3c9da8f20ceb8cdea3e8567b664`.
Both sets of metrics matched an offline reconstruction from the native
call records byte for byte. The default configuration also reproduced
all six previously recorded SQLite and queue metric files. Raw
provider records stay local.

| Private artifact | SHA-256 |
| --- | --- |
| Historical replay | `31b89504fbac3cccabe96aa3ddb3b48ea1bf58a2909e31c2609fca1169f91e62` |
| Fixed journal | `563b2a33dd1560c8f96a4051d0ecddce60a0e343dfecd996fb08aba55f2c9062` |
| Fixed metrics | `81d9a746c0548e54f24ddfbc0df1a4cc64439c0d727ea9e19b42557f3529ef0e` |
| Natural journal | `78ea0f00c3bd1524fc96b036ee5cee2bcab99d9b698fd5a51c581ecc62e42497` |
| Natural metrics | `9246ff15afef0071918557791a4b7deefb0d41f6316c7e313ce7457486126fcd` |
