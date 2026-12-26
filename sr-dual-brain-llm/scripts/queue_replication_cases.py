"""New clause combinations, free wordings and semantic controls for the frozen grammar."""

import hashlib
import json
import re

from queue_transfer_cases import _question
from queue_replication_free import load_free_cases

_INTEGER = r"-?[0-9]{1,6}"
_EVENT = re.compile(rf"{_INTEGER} (?:serve|put [a-z]{{1,16}} {_INTEGER} {_INTEGER})")


def load_cases():
    cases = [
        _question("replication_repeat_name", "compositional", """
2 put gale 1 12
1 put reed 1 12
1 put elm 1 12
2 put gale -1 9
3 put tap -4 3
3 put tap 0 7
4 serve
4 serve
4 put gale 1 9
5 serve
5 serve
6 serve
6 put ash -1 6
""", ("tapgalereedelmgale", 5, 1, 1, 1), phase="before", inclusive=True, tie="fifo",
                  tie_wording="which of the tied pending jobs entered the queue first"),
        _question("replication_equal_deadline", "compositional", """
-1 serve
0 put eel 0 6
0 put ibis 0 6
0 put ant 0 6
1 serve
1 put eel 0 6
1 put ice -1 1
2 serve
2 put ibis -3 2
3 serve
3 serve
0 serve
4 put oat 0 3
4 serve
""", ("eeliceibisanteel", 5, 1, 3, 0), phase="after", inclusive=False, tie="fifo",
                  tie_wording="the earliest successful insertion among the jobs that are still pending"),
        _question("replication_two_stale_contenders", "compositional", """
1 put bow 1 4
1 put ace 1 4
3 put rim -1 2
3 put rim -3 8
3 serve
3 put cap -2 3
3 serve
3 put eon -1 3
2 serve
4 serve
4 put arc 1 4
""", ("rimcapacebow", 4, 2, 1, 0), phase="timestamp", inclusive=True, tie="earliest",
                  phase_wording="At the end of every contiguous run of events with identical timestamps, "
                                "including the last run,"),
        _question("replication_reinsert_after_batch", "compositional", """
0 put ibis 3 8
0 put yak 3 8
0 put ant 3 8
2 put haze -3 0
2 serve
2 put ivy -1 1
2 put ivy -8 7
2 serve
3 serve
3 put ibis 3 8
3 put yak -2 4
4 put cut -1 3
4 serve
4 put rind -2 3
1 serve
5 serve
5 serve
5 serve
6 put pea 0 5
""", ("hazeivyibiscutyakantibis", 7, 2, 3, 0), phase="timestamp", inclusive=False, tie="fifo",
                  phase_wording="After processing the last event of each consecutive block with a common timestamp, "
                                "including the last block,",
                  tie_wording="selecting whichever of the tied pending jobs joined the queue earliest"),
        *load_free_cases(),
        _question("replication_reverse_age", "unsupported", """
0 put dot 1 9
0 put zed 1 9
0 put ant 1 9
0 put cod 1 9
1 serve
1 serve
2 put cod 1 9
2 put rig -1 2
2 serve
2 put zed -5 6
3 serve
3 serve
3 serve
4 put jet 0 4
""", ("codantcodzeddot", 5, 2, 2, 0), phase="after", inclusive=True, tie="lifo",
                  tie_wording="the latest insertion among the tied jobs that remain in the queue"),
        _question("replication_opening_sweep", "unsupported", """
-1 serve
0 put kit 1 10
0 put bee 1 10
4 put eye -2 1
4 serve
4 put leg -3 3
4 put leg -5 11
2 serve
3 put ice -4 1
3 serve
4 serve
4 put kit 1 12
4 serve
7 serve
7 serve
7 put rim 2 6
""", ("eyelegicekitkitbee", 6, 0, 3, 1), phase="start", inclusive=False, tie="latest",
                  phase_wording="Immediately before the first event in each contiguous same-timestamp block, "
                                "including the opening block,"),
    ]
    for case in cases:
        _, trace, _ = case["question"].split("\n\n")
        lines = trace.splitlines()
        if not 1 <= len(lines) <= 96 or not all(_EVENT.fullmatch(row) for row in lines):
            raise ValueError(f"Event stream is outside the benchmark input grammar for {case['id']}")
    raw = json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return cases, hashlib.sha256(raw).hexdigest()
