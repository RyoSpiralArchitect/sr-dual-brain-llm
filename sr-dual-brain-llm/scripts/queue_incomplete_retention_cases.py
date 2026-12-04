"""Fresh queue questions for measuring retention after inconclusive verification."""

import hashlib
import json

from queue_transfer_cases import _question


def load_cases():
    cases = [
        _question("retention_opening_only", "different_semantics", """
0 put per 1 9
0 put zen 1 9
0 put ad 1 9
2 put brink -1 2
2 serve
2 put rim -2 0
2 put rim -4 12
2 serve
1 serve
4 serve
4 put nub -9 1
4 put haze -6 1
4 serve
""", ("brinkrimadpernub", 5, 0, 1, 2), phase="start", inclusive=True, tie="earliest",
                  phase_wording="Just as each uninterrupted stretch of equal times opens, before its first action,"),
        _question("retention_timestamp_returns", "different_semantics", """
2 put jet 0 2
3 serve
1 put vel -2 0
1 serve
3 put ose -1 3
3 put zen 1 8
3 put alp 1 8
3 serve
2 put kit -3 2
3 serve
3 put kid -5 2
3 serve
3 put sty -4 2
""", ("velosezenkid", 4, 2, 1, 2), phase="start", inclusive=False, tie="latest",
                  phase_wording="On entering a block (the first row or any row with a new time compared "
                                "with the immediately previous row), and before executing its first action,"),
        _question("retention_last_admission", "different_semantics", """
4 put aba 1 20
1 put zam 1 20
1 put med 1 20
1 put aba -4 9
2 serve
2 put med 1 20
3 put due -2 3
3 serve
4 serve
4 serve
4 put zam 1 20
5 serve
5 serve
5 serve
5 put fin 1 4
""", ("medduemedzamzamaba", 6, 0, 2, 1), phase="before", inclusive=False, tie="lifo",
                  tie_wording="the location of each tied job's current successful put in the input "
                              "(prefer the one on the last such line)"),
        _question("retention_stack_before_sweep", "different_semantics", """
5 put aam 4 10
1 put zim 4 10
1 put hem 4 10
2 put elm -2 2
2 put zay -2 2
2 serve
2 put zay -2 2
2 serve
2 put rim 2 1
3 serve
3 serve
1 put bee -1 1
1 serve
5 serve
5 serve
5 put fin 1 5
""", ("zayzayhemzimbeeaam", 6, 3, 1, 0), phase="timestamp", inclusive=True, tie="lifo",
                  phase_wording="Once a run of rows stops sharing the same time, using the time of the "
                                "completed run (also do this at end of input),",
                  tie_wording="favoring the last accepted member of the tie in input order"),
        _question("retention_advance_to_next_line", "free_wording", """
0 put ram 1 8
0 put zed 1 8
0 put arc 1 8
3 put dur -5 1
3 serve
3 serve
3 put ram 1 8
3 put dart -4 3
3 put dart -7 8
4 serve
4 serve
4 put left -5 0
2 serve
2 serve
2 serve
2 put mist 2 2
""", ("durramdartzedarcram", 6, 1, 2, 1), phase="timestamp", inclusive=False, tie="fifo",
                  phase_wording="Finish the current row and look ahead. If there is no next row or its "
                                "time differs from the current row's time,",
                  tie_wording="the row number of the put that began each tied job's current stay "
                              "(smaller row number wins)"),
        _question("retention_final_block_cleanup", "free_wording", """
2 put rim 1 6
2 put doe 1 6
6 put fin 0 5
6 put fad -3 6
6 serve
6 put fad -3 4
6 serve
6 put old -4 0
3 serve
3 put doe 1 7
6 serve
6 serve
6 put fin -1 6
6 put aft -4 5
""", ("fadfaddoedoerim", 5, 3, 0, 1), phase="timestamp", inclusive=False, tie="earliest",
                  phase_wording="Treat each maximal sequence of adjacent rows sharing a time as one "
                                "batch. Run the batch without any removals for expiry. After its last "
                                "row, even if the input ends there, use the batch's time to"),
        _question("retention_duplicate_keeps_ticket", "free_wording", """
0 put nuc 1 9
0 put zed 1 9
-1 put aye 1 9
-1 put zed -4 11
2 put lux -3 2
2 serve
2 serve
2 put nuc 1 9
1 put sty -3 0
1 serve
3 serve
3 serve
3 serve
5 put zap -5 3
""", ("luxnuczedayenuc", 5, 2, 2, 0), phase="after", inclusive=False, tie="fifo",
                  tie_wording="a ticket issued at each successful put. Tickets increase in input order. "
                              "Choose the smallest ticket among the tied jobs"),
        _question("retention_before_current_row", "free_wording", """
-3 put pup 1 8
-2 put alt -1 -2
-2 serve
-1 put alt -1 -2
-1 put alt 1 9
0 put vet 1 8
0 serve
-4 put alt 1 6
-4 serve
2 serve
2 serve
2 serve
3 put rye -9 2
""", ("altaltaltpupvet", 5, 1, 1, 1), phase="before", inclusive=False, tie="earliest",
                  phase_wording="When about to execute a line, read its time. Using that time and before "
                                "applying any change from that line,"),
        _question("retention_recognized_post_event", "recognized", """
-4 put nub 0 7
-4 put kit 0 7
-3 put sub -1 -3
-3 put sub 0 6
0 serve
0 put nub -2 6
0 serve
-1 put old -3 -2
-1 serve
-1 serve
7 put fin 0 7
""", ("subnubkit", 3, 3, 2, 0), phase="after", inclusive=True, tie="latest"),
        _question("retention_recognized_fifo_batch", "recognized", """
-2 put bob 1 8
-2 put zen 1 8
-2 put ant 1 8
2 put sap -2 0
2 serve
2 put jet -2 2
2 serve
2 serve
2 put bob 1 8
3 put wet -3 3
3 serve
3 put wet -3 2
2 serve
2 serve
2 serve
2 serve
4 put fin -5 4
""", ("sapjetbobwetzenantbob", 7, 2, 1, 0), phase="timestamp", inclusive=True, tie="fifo"),
    ]
    raw = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return cases, hashlib.sha256(raw).hexdigest()
