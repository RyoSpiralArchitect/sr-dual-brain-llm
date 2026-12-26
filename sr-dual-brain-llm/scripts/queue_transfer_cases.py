"""Ten new event traces for the live wording-transfer comparison."""

import hashlib
import json

from queue_matched_cases import _case
from queue_order_cases import _PHASES, _TIES, _oracle


# Evaluator labels for the two v3 negative controls. Preserve the frozen
# transfer inputs and digest. Only the stack rule is explicit enough to solve.
# "at one timestamp" does not define a restart on a backwards time jump.
RECONCILIATION_PROFILES = {"transfer_stack": "strict_lifo", "transfer_backtrack_start": None}


def _question(name, group, trace, manual, *, phase, inclusive, tie, phase_wording=None, tie_wording=None):
    case = _case(name, trace, manual, phase=phase, inclusive=inclusive, tie=tie)
    case["group"] = group
    # The prompt alone goes to the trial. The profile and manual answer are evaluator labels.
    for clause, wording in ((_PHASES[phase], phase_wording), (_TIES[tie], tie_wording)):
        if wording is not None:
            if case["question"].count(clause) != 1:
                raise ValueError(f"Missing unique wording slot for {name}")
            case["question"] = case["question"].replace(clause, wording)
    alternatives = []
    if tie == "fifo":
        alternatives.extend((phase, inclusive, other) for other in ("earliest", "latest", "lifo"))
    if phase == "timestamp":
        alternatives.extend((other, inclusive, tie) for other in ("before", "after"))
    if any(_oracle(trace.strip(), *other) == manual for other in alternatives):
        raise ValueError(f"Trace does not distinguish the tested semantics for {name}")
    return case


def load_cases():
    cases = [
        _question("transfer_reentry", "prior_miss", """
0 put iris 1 6
0 put zen 1 6
0 put ash 1 6
1 serve
1 put iris 1 6
2 serve
2 serve
3 put dew -1 3
3 serve
4 serve
5 put end 1 5
""", ("iriszenashiris", 4, 1, 1, 1), phase="before", inclusive=True, tie="fifo",
                  tie_wording="earliest entry into the queue among the tied pending jobs"),
        _question("transfer_backward_arrival", "prior_miss", """
3 put mid 2 9
1 put axe 2 8
1 put zed 2 8
3 put mid -2 8
3 put ice -4 3
4 serve
4 serve
4 put mid 2 10
2 put ash -4 1
3 serve
3 serve
3 serve
3 serve
""", ("icemidaxezedmid", 5, 1, 2, 0), phase="after", inclusive=False, tie="fifo",
                  tie_wording="whichever of the tied jobs still pending was inserted first"),
        _question("transfer_empty_open", "prior_miss", """
0 serve
1 put pear 0 7
1 put pear 2 8
1 put plum 0 7
1 put apr 0 7
2 put lid -2 2
2 serve
2 serve
3 serve
4 serve
4 put pin 1 3
""", ("lidpearplumapr", 4, 0, 2, 1), phase="before", inclusive=False, tie="fifo",
                  tie_wording="which pending job in the tie was enqueued first"),
        _question("transfer_swept_names", "prior_miss", """
1 put tan 3 6
1 put red 0 2
2 put ice -2 1
2 serve
2 put red -4 8
2 put cut -1 2
3 serve
3 put cut 3 5
1 put now -5 0
1 serve
1 put rim 1 1
5 serve
5 put cap 4 5
""", ("icetannowcut", 4, 4, 1, 0), phase="timestamp", inclusive=True, tie="earliest",
                  phase_wording="Once every event in a consecutive equal-time group has run, "
                                "including in the last group,"),
        _question("transfer_split_group", "prior_miss", """
0 put kelp 2 8
0 put mint 2 8
0 put bark 2 8
1 put wax -3 1
1 put wax -5 11
1 serve
1 put kelp -3 1
1 serve
1 put kelp 2 8
4 put pit -2 1
4 serve
4 serve
4 put bug -1 3
1 serve
6 serve
6 serve
6 put col 1 6
""", ("waxkelppitmintbarkkelp", 6, 2, 3, 0), phase="timestamp", inclusive=True, tie="fifo",
                  phase_wording="After each contiguous group of events at the same timestamp, "
                                "including the final group,",
                  tie_wording="which pending job in the tie was enqueued first"),
        _question("transfer_moving_front", "novel", """
2 put lark 1 7
1 put owl 1 7
1 serve
1 put lark 1 7
1 put ant 1 7
2 put ash -1 2
2 serve
2 put owl 0 4
5 serve
5 serve
5 serve
5 put bud -1 5
""", ("larkowlowllarkant", 5, 2, 0, 0), phase="after", inclusive=True, tie="fifo",
                  tie_wording="whichever tied job was enqueued earliest among those still pending"),
        _question("transfer_name_control", "recognized", """
0 put ash 0 8
1 put ivy 0 9
2 serve
3 serve
3 serve
""", ("ashivy", 2, 0, 1, 0), phase="before", inclusive=False, tie="earliest"),
        _question("transfer_batch_control", "recognized", """
0 put ore 0 4
0 put rye 2 3
3 serve
3 put ray -2 3
3 serve
4 serve
""", ("oreray", 2, 1, 1, 0), phase="timestamp", inclusive=True, tie="earliest",
                  phase_wording="After every consecutive block of events with the same timestamp, "
                                "including the final block,"),
        _question("transfer_stack", "unsupported", """
0 put jay 2 9
0 put ant 2 9
0 put yak 2 9
0 put cod 2 9
0 serve
0 put cod 2 8
1 put ant -2 4
1 serve
1 serve
2 put pea -3 2
2 serve
3 serve
4 serve
4 serve
4 put ox 1 2
""", ("codcodyakpeaantjay", 6, 0, 2, 1), phase="before", inclusive=False, tie="lifo"),
        _question("transfer_backtrack_start", "unsupported", """
0 put gum 2 8
0 put koi 2 8
3 put spur -2 1
3 serve
3 put jaw -3 2
3 put jaw -2 7
1 serve
4 put dust -3 2
4 serve
4 serve
5 serve
5 serve
5 put ink 0 5
""", ("spurjawdustkoigum", 5, 0, 2, 1), phase="start", inclusive=True, tie="latest"),
    ]
    raw = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return cases, hashlib.sha256(raw).hexdigest()
