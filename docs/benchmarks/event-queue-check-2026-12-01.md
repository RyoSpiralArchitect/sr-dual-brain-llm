# Independent queue-state corroboration — 2026-12-01

The [protocol](event-queue-check-protocol.md) adds a local check to the
coordinated benchmark for one explicitly defined family of expiring
priority queues. It reads the rules and inline events. After a complete
native review it keeps a fully corroborated draft verbatim, or applies
only critic proposals that account for every independently established
discrepancy. On an unsupported question or uncovered discrepancy it
continues through the original coordinated path.

## Historical regression replay

Both archived trials of `ok_event_expiry_queue` had the exact initial
answer `badcb` with five successes and one expiration. A job served at
its expiry time is eligible, and a served job cannot expire later.

- The first critique said OK. The verifier produced a trailing marker,
  miscounted expirations and mismatched a citation. Neutral
  regeneration changed the service order and two counts.
- The second critique reported issues. The critic and verifier agreed
  on two wrong replacements. One mismatched citation sent the result
  to regeneration, which applied those errors. Repairing the citation
  alone would have allowed the wrong coordinated patch.

The queue check kept both exact drafts byte for byte in offline replay.

## Fixed new questions

Across eight new questions, both paths saw each exact draft with a
false critique and each one-field wrong draft with an injected clean OK
or a mixed critique. Luna supplied the baseline verifier and any
regeneration.

| Path | Exact finals | Wrong drafts repaired | Exact drafts degraded | Luna admissions |
| --- | ---: | ---: | ---: | ---: |
| Coordinated | 13/16 | 6/8 | 1/8 | 28 observed |
| With queue-state corroboration | 15/16 | 7/8 | 0/8 | 11 on the candidate path |

There were two paired exact gains, zero paired exact losses and zero
lost field repairs. The candidate kept six proven drafts despite false
claims and committed four supported patches from mixed reviews. Both
paths still left one wrong draft uncorrected after a clean OK supplied
no patch. The two unsupported rule variants always deferred to the
baseline. The fixed cohort met the predeclared quality criterion.

The benchmark made all 28 baseline requests. In the candidate path, the
local decisions omit ten verifier requests and seven regenerations.

## Natural drafts

Luna generated a new draft and critique once for each of the same eight
questions. Three drafts began wrong. The candidate kept three proven
drafts and accepted one supported patch. The two unsupported rule
variants and two uncovered discrepancies all used the matched baseline.

| Path | Exact finals | Wrong drafts repaired | Exact drafts degraded | Luna admissions |
| --- | ---: | ---: | ---: | ---: |
| Coordinated | 6/8 | 2/3 | 1/5 | 29 observed |
| With queue-state corroboration | 6/8 | 2/3 | 1/5 | 23 on the candidate path |

The candidate omitted four verifier requests and two regenerations,
20.7% of the baseline calls. There were zero paired losses, zero lost
field repairs and zero incorrect local outputs. The same unsupported
tie-rule control degraded on both paths. Another draft had a supported
question and a local mismatch, and remained wrong on both paths after
the critique failed to cover the discrepancy and the baseline verifier
incorrectly confirmed the draft. The natural cohort met
the efficiency criterion. It produced no paired exact gains.

## Reproduction

Both cohorts used source `1070d856ee5e252724c92b2a9c0ca7a03d556726` and
fixture digest
`459a544b3f863ffa65ec2d73c593591ac8652c352e356b6fb9f8a19e1483a2b3`.
The metrics matched offline rescoring byte for byte with provider
networking blocked. Raw provider records stay local.

| Private artifact | SHA-256 |
| --- | --- |
| Historical queue replay | `33ad403b57c385af86de031cdb46077404f86b1f92eeb02c572f64ab3b30ac5b` |
| Fixed journal | `6fd1012cecadd9574f98f7efbef54026493896e213602e6378a52455e3995650` |
| Fixed metrics | `e07fa2bbcc2721d43b5c71f0d250d56f1730931f7a5f9eb692f2f9182bb5ef6c` |
| Natural journal | `a603474e6e59094d3ee96915efa2c8633d7d22efb7edb28f636ec59892f35761` |
| Natural metrics | `122fd107f245ac487994036b762dcc3ab8f8f9535bd8500f98e1361429e19d43` |
