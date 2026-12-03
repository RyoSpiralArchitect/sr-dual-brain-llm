"""Fresh event traces for the equal-budget queue comparison."""

import hashlib
import json

from event_queue_cases import FOOTER, RULES
from queue_order_cases import _FIELDS, _PHASES, _RECOGNIZED, _TIES, _oracle


def _case(name, trace, manual, *, phase, inclusive, tie, pair_id=None):
    trace = trace.strip()
    # The evaluator's list ledger is independent of the candidate's interpreter.
    if _oracle(trace, phase, inclusive, tie) != manual:
        raise ValueError(f"Hand trace disagrees with the evaluator for {name}")
    rules = RULES.replace(_PHASES["before"], _PHASES[phase]).replace(_TIES["earliest"], _TIES[tie])
    if inclusive:
        rules = rules.replace("strictly less than", "less than or equal to")
    supported = (phase, inclusive, tie) in _RECOGNIZED
    if not supported and any(_oracle(trace, *variant) == manual for variant in _RECOGNIZED):
        raise ValueError(f"Unsupported rule fails to distinguish the answer for {name}")
    prefix = "" if phase == "before" else phase + "_"
    return {
        "id": name, "group": "canonical" if supported else "unsupported", "pair_id": pair_id,
        "profile": f"{prefix}{'inclusive' if inclusive else 'strict'}_{tie}" if supported else None,
        "question": f"{rules}\n\n{trace}\n\n{FOOTER}", "expected": dict(zip(_FIELDS, manual, strict=True)),
    }


def _paraphrase(case, old, new):
    if case["question"].count(old) != 1:
        raise ValueError("A wording pair must change one rule clause")
    return {**case, "id": case["id"] + "_reworded", "group": "paraphrase", "profile": None,
            "question": case["question"].replace(old, new), "expected": case["expected"].copy()}


def load_cases():
    fifo = _case("budget_fifo_tail", """
0 put rye 1 9
0 put beet 1 9
0 put yam 1 9
1 put gray -1 2
1 put husk -3 1
2 serve
2 put rye -5 12
3 serve
3 serve
3 put rye 1 9
4 put grit -2 2
4 serve
5 serve
5 serve
5 serve
6 put end 4 7
""", ("huskgrayryebeetyamrye", 6, 1, 2, 1),
                phase="after", inclusive=False, tie="fifo", pair_id="fifo_tie")
    group = _case("budget_group_return", """
0 put kiln 2 12
0 put keel 2 12
1 put vein -1 2
2 put dune -3 2
2 serve
2 put dart -2 2
2 put dart -5 9
2 serve
2 put tide -1 2
3 put vein 2 7
3 serve
1 put pale -4 0
1 serve
4 serve
4 put knot 2 4
2 serve
2 serve
7 put pore 3 3
""", ("dunedartveinpalekilnkeel", 6, 4, 2, 0),
                  phase="timestamp", inclusive=True, tie="latest", pair_id="timestamp_sweep")
    cases = [
        _case("budget_pre_boundary", """
0 put nova 1 4
0 put nori 1 4
1 put pine -1 1
1 put pine 0 9
1 serve
2 put pike -1 2
3 serve
3 put pine 1 5
4 serve
4 put nova -2 4
5 serve
5 serve
6 put tern 4 3
""", ("pinenorinovapine", 4, 2, 2, 1), phase="before", inclusive=False, tie="earliest"),
        _case("budget_pre_reinsert", """
0 put cord 0 5
0 put core 0 5
1 put core -2 7
1 put knot -2 2
2 serve
2 put core 2 7
2 put cord -3 5
3 put fin -1 3
3 serve
2 serve
5 serve
6 put grit 0 6
""", ("corecordcore", 3, 2, 3, 1), phase="before", inclusive=True, tie="latest"),
        fifo,
        _case("budget_post_reopen", """
-1 put halo 1 8
-1 put hake 1 8
0 put oak -1 1
1 serve
1 put veer -2 1
1 put veer 0 3
2 serve
3 put haze 1 6
3 serve
3 put hake 1 4
4 put hake -3 9
4 serve
5 serve
5 serve
""", ("oakveerhakehalohaze", 5, 2, 2, 0), phase="after", inclusive=True, tie="earliest"),
        group,
        _case("budget_group_fifo", """
-2 put fig 0 10
-2 put bit 0 10
-2 put zed 0 10
-1 put cob -2 0
1 put hem -3 0
1 serve
1 put cob -8 4
1 serve
1 serve
1 put fig 0 10
1 put old -1 0
0 serve
2 serve
2 serve
2 put dry -2 1
2 serve
2 serve
3 put end 0 3
""", ("hemcobfigbitzedfigdry", 7, 1, 2, 1), phase="timestamp", inclusive=False, tie="fifo"),
        _paraphrase(fifo, _TIES["fifo"], "which tied job was inserted first among those still pending"),
        _paraphrase(group, _PHASES["timestamp"], "After each consecutive run of events with the same time, "
                    "including the final run,"),
        _case("budget_last_pending", """
0 put tar 2 14
0 put am 2 14
0 put wax 2 14
0 put min 2 14
1 put ash -1 4
1 serve
1 put min -4 8
2 serve
2 put min 2 10
2 serve
2 serve
3 put ant -5 2
3 serve
4 serve
4 serve
5 put rip 0 5
""", ("ashminminwaxamtar", 6, 1, 2, 1), phase="before", inclusive=False, tie="lifo"),
        _case("budget_first_group", """
0 put sun 2 12
0 put sow 2 12
1 put jam -1 1
3 put hat -2 2
3 serve
3 put may -1 2
3 put may -3 8
3 serve
3 put flu -3 2
1 serve
1 put peg -1 1
1 serve
4 serve
4 put gum -2 3
4 serve
4 serve
4 serve
4 put ice 0 3
""", ("hatmayflupegsowgumsun", 7, 1, 2, 1), phase="start", inclusive=False, tie="earliest"),
    ]
    raw = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return cases, hashlib.sha256(raw).hexdigest()
