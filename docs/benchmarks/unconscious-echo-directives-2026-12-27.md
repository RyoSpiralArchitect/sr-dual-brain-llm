# Which directive applies to the recalled request?

The [transfer probe](unconscious-selective-echo-2026-12-27.md) found a
withdrawn topic that still retrieved a record. In a separate diagnostic
the same policy delivered withdrawn evidence on 3 of 8 short requests and
8 of 8 longer ones. It also made exactly the same decision on both sides
of 32 opposing directive pairs. Raising the similarity threshold alone
cannot reliably tell which request was withdrawn.

The field stayed at `d59dd13`. The [diagnostic protocol](unconscious-echo-directives-protocol.md)
and [eight new topics](../../sr-dual-brain-llm/examples/unconscious_echo_directives.json)
were fixed at `12abf6b`, followed by the diagnostic code at `78ed5f9`.
See the [complete aggregate record](unconscious-echo-directives-2026-12-27.metrics.json).
No live model or semantic index participated.

## Actual QA deliveries

Each count represents a source record supplied to the scripted consult.
The longer version includes the original request and additional descriptive
sentences in both memory and the probe. Each cell has the same eight topics.

| Probe | Default short | Selective short | Default long | Selective long |
| --- | ---: | ---: | ---: | ---: |
| Literal request, wanted | 8 | 8 | 8 | 8 |
| Explicit keep, wanted | 2 | 2 | 8 | 8 |
| Explicit withdrawal, unwanted | 3 | 3 | 8 | 8 |
| Recognized veto, unwanted | 3 | 0 | 8 | 0 |
| Keep current, cancel alternative, prefix | 0 | 0 | 5 | 5 |
| Cancel current, keep alternative, prefix | 0 | 0 | 5 | 5 |
| Keep current, cancel alternative, suffix | 0 | 0 | 5 | 5 |
| Cancel current, keep alternative, suffix | 0 | 0 | 5 | 5 |

On the withdrawal probes the pooled median hash score rose from
0.75215 to 0.93640 with a 0.776 gate. Five topics switched from withholding
to delivery and none switched back. English rose from 3/4 to 4/4 and
Japanese from 0/4 to 4/4. The extra words and punctuation change along with
length. Tokenization also differs between these languages. These paired
examples cannot separate all those factors.

## Same words, different target

For example, one pair said “Keep this request. Cancel the alternative.”
and “Cancel this request. Keep the alternative.” The two instructions
have identical token counts. A question hash sums token contributions
without encoding the assignment of actions to targets. The two rounded
similarities matched for each of the 32 paired contrasts, including the
Japanese counterparts and both directive positions. Both arms released
the record twice on 10 pairs and withheld it twice on 22. Neither made the
correct distinction on any pair. The current lexical veto filtered the
recognized controls but did not change this result.

Across 128 probes per arm the field and the controller agreed. Both arms
omitted 28 of 64 wanted records. Selective recall reduced wrong evidence
from 32 to 21 of 64 negative probes. All 256 scripted answers remained
unchanged and the detector found no canaries. These are correlated stress
cases. They assess delivery, with no evidence about natural reply quality.

The next experiment should test an explicit decision about whether the
current topic is requested, withdrawn or ambiguous before ranking sources.
Keep ambiguity, quoted directives, the alternative topic, affirmative
controls and genuine topic changes distinct. Use new topics for evaluation
and retain the failed original transfer result. Selective recall remains
off by default.

## Reproduction

```bash
python3 sr-dual-brain-llm/scripts/run_offline_checks.py -- \
  python3 sr-dual-brain-llm/scripts/benchmark_unconscious_echo_directives.py
```

The diagnostic has no promotion gate. Its JSON was byte-identical under
Python hash seeds 0 and 818. The original development and transfer reports
also reproduced byte-for-byte, including the failed transfer gate.
