"""Two stratified 10-question queue panels for measuring the verifier decoder."""

from benchmark_critic_reviewer_only import canonical, sha
from queue_transfer_cases import _question


def _first_panel():
    return [
        _question("verifier_open_then_reenter", "different_semantics", """
0 put rim 1 8
0 put ash 1 8
1 put sap -1 2
2 serve
2 put rag -3 0
2 serve
2 put rag -2 2
2 put rag -6 9
3 serve
1 serve
4 serve
4 put fin 1 1
""", ("ashragrim", 3, 2, 3, 1), phase="start", inclusive=True, tie="earliest",
                  phase_wording="At the opening of each stretch of consecutive rows with equal times, before the opening action,"),
        _question("verifier_wrap_at_lower_time", "different_semantics", """
1 put gem -3 1
1 put tusk 1 12
3 put wasp -4 2
3 serve
3 put kite -2 3
3 serve
2 put pine 1 5
2 put oak 1 5
2 serve
3 serve
3 put dusk -7 0
3 serve
4 serve
4 put dust 0 1
""", ("waspkitetuskpineduskoak", 6, 1, 0, 1), phase="start", inclusive=False, tie="latest",
                  phase_wording="Before a row that starts a distinct time run, including the first row and backward jumps in time,"),
        _question("verifier_recent_surviving_put", "different_semantics", """
0 put gale 2 9
-1 put zed 2 11
-1 put ad 2 14
1 put joy 2 7
1 put zed -9 1
2 serve
2 put joy 2 3
2 put rim -5 1
2 serve
3 serve
3 serve
4 serve
4 serve
4 put end 1 4
5 put end -1 9
""", ("joyjoyadzedgale", 5, 2, 3, 0), phase="after", inclusive=False, tie="lifo",
                  tie_wording="choosing the job whose successful insertion for its current pending stay appears latest in the input"),
        _question("verifier_stack_through_end_sweep", "different_semantics", """
1 put mok 1 12
0 put zen 1 9
0 put ace 1 8
0 put run 1 10
2 put teg -2 2
2 put van -2 2
2 serve
2 put van 2 9
2 put peg -4 1
2 serve
3 serve
1 serve
1 put ace 1 10
3 serve
3 serve
3 serve
5 put ash 2 4
""", ("vanpegrunaceacezenmok", 7, 2, 0, 1), phase="timestamp", inclusive=True, tie="lifo",
                  phase_wording="On finishing the tail row of each adjacent equal-time run, even the one at end of input,",
                  tie_wording="using a stack for equal priorities: give precedence to the most recently accepted put still pending"),
        _question("verifier_first_still_in_line", "free_wording", """
-2 put elm 1 21
-2 put zum 1 20
0 put aly 1 20
0 put elm -3 7
0 serve
1 put elm 1 2
1 put fox -2 1
1 serve
2 serve
1 put twig -3 0
1 serve
2 serve
2 put zip 1 2
""", ("elmzumaly", 3, 3, 3, 1), phase="before", inclusive=True, tie="fifo",
                  tie_wording="reading the input from the start and taking the first successful put that accounts for a currently tied job"),
        _question("verifier_sweep_with_outgoing_clock", "free_wording", """
1 put lem 2 8
1 put lark 2 8
2 put haz -3 1
2 serve
2 put haz 0 1
2 put nub -2 2
2 serve
2 put wren 1 1
3 serve
1 serve
1 put lark 2 8
3 serve
3 put tang -1 2
""", ("haznublemlarklark", 5, 3, 0, 0), phase="timestamp", inclusive=False, tie="latest",
                  phase_wording="Complete the whole uninterrupted sequence at the current time. At a time change or EOF, using the time just completed,"),
        _question("verifier_ticket_not_clock_time", "free_wording", """
1 put ivy 1 9
-2 put zap 1 9
-2 put ash 1 9
0 put elm -1 1
1 put elm -3 8
1 serve
1 put ivy 1 4
2 serve
2 put ash -2 2
2 serve
3 serve
4 put sky 1 4
3 serve
5 serve
""", ("ivyzapashivy", 4, 2, 4, 0), phase="after", inclusive=True, tie="fifo",
                  tie_wording="the smallest input position of the surviving jobs' successful puts, regardless of the clock values on those rows"),
        _question("verifier_close_after_last_equal_row", "free_wording", """
0 put jet 3 10
0 put zon 3 10
-1 put dab 3 10
2 put fern -5 2
2 serve
2 put jet -5 4
2 serve
2 put jet 3 8
2 put mud -3 1
2 serve
3 serve
1 serve
1 serve
4 put ray 1 4
4 put ray 0 9
4 serve
""", ("fernjetmudzondabjetray", 7, 0, 2, 0), phase="timestamp", inclusive=True, tie="fifo",
                  phase_wording="Do all consecutive actions with a common time first. At the end of each such sequence, using that common time,",
                  tie_wording="the registration sequence of currently outstanding tied jobs, taking the oldest registration first"),
        _question("verifier_exact_pre_inclusive", "recognized", """
-1 put sky 2 8
-1 put jay 2 8
0 put gus -2 1
1 serve
1 put sky 4 8
2 put oak -2 2
2 serve
2 put oak 1 9
3 serve
3 serve
3 serve
4 put aft -1 0
""", ("skyjayoaksky", 4, 2, 1, 1), phase="before", inclusive=True, tie="latest"),
        _question("verifier_exact_group_tail", "recognized", """
0 put ski 1 7
0 put bob 1 7
2 put rye -3 1
2 serve
2 put crux -1 2
2 put crux 3 9
2 serve
2 put un -6 0
-1 serve
-1 put bob 1 9
1 serve
1 serve
3 serve
3 put ze 0 3
""", ("ryecruxskibob", 4, 1, 4, 1), phase="timestamp", inclusive=False, tie="latest"),
    ]


def _second_panel():
    return [
        _question("verifier_block_open_repeated_time", "different_semantics", """
3 put xan 1 8
1 put bead -2 0
3 put brae 1 8
3 serve
3 put tide -3 2
3 put tide 4 9
3 serve
1 put tide 0 1
1 serve
2 put oat -7 1
2 serve
2 put last -1 0
""", ("braetidetideoat", 4, 1, 1, 2), phase="start", inclusive=False, tie="earliest",
                  phase_wording="On the first input line and whenever a line's time is different from the line above it, before processing that line,"),
        _question("verifier_open_sweep_before_duplicate", "different_semantics", """
0 put fox 3 9
0 put ape 3 9
2 put trig -3 3
2 put veil -5 2
2 serve
3 put trig 1 4
3 serve
3 put weld -2 3
3 serve
3 put weld 0 3
2 serve
4 serve
4 put map 1 4
""", ("veiltrigweldweldfox", 5, 1, 0, 2), phase="start", inclusive=True, tie="latest",
                  phase_wording="Take a run to be a maximal adjacent sequence with one time. Before executing a run's opening row,"),
        _question("verifier_stack_after_batch_restart", "different_semantics", """
0 put mount 4 17
0 put zed 4 17
0 put ash 4 17
0 put knot 4 17
3 put cave -3 2
3 serve
3 put rose -3 3
3 put bolt -3 3
3 serve
3 put rose -7 10
1 serve
1 serve
1 put knot 4 17
3 serve
3 serve
3 serve
3 put tail 0 3
""", ("caveboltroseknotknotashzed", 7, 0, 1, 2), phase="timestamp", inclusive=False, tie="lifo",
                  phase_wording="Only on leaving a stretch of adjacent equal-time lines or reaching the end, using the time of that stretch,",
                  tie_wording="reverse input order of the successful puts that created the current pending entries"),
        _question("verifier_recent_successful_occurrence", "different_semantics", """
0 put east 1 12
-1 put zod 1 12
-1 put aby 1 12
4 put near 1 12
4 put near -4 9
3 put moss -5 3
3 serve
3 put near 1 12
5 put peal 0 6
6 serve
2 serve
7 serve
7 serve
7 serve
7 put tar -4 7
""", ("nearnearabyzodeast", 5, 2, 2, 1), phase="before", inclusive=True, tie="lifo",
                  tie_wording="the greatest line number among the successful put lines corresponding to the tied jobs that are still present"),
        _question("verifier_reused_name_new_rank", "free_wording", """
-2 put lot 1 10
-2 put zed 1 11
-3 put ash 1 11
1 put fro -3 0
1 put lot -4 12
2 serve
2 put lot 1 4
2 put fig 0 3
3 serve
4 serve
4 put ash -8 8
4 serve
5 serve
-1 put bone -6 -2
-1 serve
""", ("lotfigzedashlot", 5, 2, 3, 0), phase="after", inclusive=False, tie="fifo",
                  tie_wording="the lowest sequence number among tied jobs. Give each successful put the next number, even when a name is reused"),
        _question("verifier_due_added_in_last_run", "free_wording", """
0 put rime 9 16
0 put flap 9 16
2 put west -3 2
2 serve
2 put gnu -2 0
2 put purr -4 2
2 serve
1 put gnu 0 7
1 serve
1 put flap 9 16
3 serve
3 serve
3 put late 1 3
3 put late -4 9
""", ("westpurrgnuflaprime", 5, 2, 2, 0), phase="timestamp", inclusive=True, tie="earliest",
                  phase_wording="Finish the actions at each uninterrupted clock value before checking expiry. After the last row at that value, including the final run,"),
        _question("verifier_admission_age_at_service", "free_wording", """
1 put nori 3 10
1 put zen 3 10
0 put ami 3 10
0 serve
2 put nori 3 10
2 put ash -4 2
2 serve
2 put zen -3 10
3 serve
3 put zen 3 7
-1 serve
3 serve
4 serve
4 serve
4 put ash 0 3
""", ("noriashzenaminorizen", 6, 0, 2, 1), phase="before", inclusive=False, tie="fifo",
                  tie_wording="the job that has waited through the most input rows since its current admission"),
        _question("verifier_next_row_starts_run", "free_wording", """
1 put ember 3 12
0 put zip 3 12
0 put ack 3 12
4 put grim -4 3
4 put fox -4 4
4 serve
4 put grim 1 9
4 serve
4 serve
1 serve
1 put ember 3 12
4 serve
4 serve
4 serve
3 put tail -4 2
""", ("grimfoxgrimemberzipackember", 7, 1, 0, 0), phase="timestamp", inclusive=False, tie="fifo",
                  phase_wording="If a row is the last input or the next row has a different time, then after the current action and with its time,",
                  tie_wording="the job whose current period in the queue began at the earliest successful put line"),
        _question("verifier_exact_post_fifo", "recognized", """
1 put birch 1 10
-1 put zom 1 10
-1 put ale 1 10
3 put kite -3 2
3 serve
3 put birch 1 4
3 serve
4 put bell -2 4
4 serve
5 put birch 0 9
5 serve
3 serve
3 serve
7 put ale 0 7
""", ("birchzombellale", 4, 2, 3, 1), phase="after", inclusive=False, tie="fifo"),
        _question("verifier_exact_pre_strict", "recognized", """
0 serve
0 put flit -1 1
0 put grin 2 8
0 put gnu 2 8
1 serve
2 put ivy -3 2
2 put ivy 0 7
2 serve
3 serve
3 put gnu 3 9
3 serve
2 serve
2 put end 0 1
""", ("flitivygnugringnu", 5, 0, 2, 1), phase="before", inclusive=False, tie="earliest"),
    ]


def load_panels():
    """Return the two fixed ten-question panels and their digests."""
    return tuple((panel, sha(canonical(panel))) for panel in (_first_panel(), _second_panel()))


def load_cases():
    cases = [case for panel, _ in load_panels() for case in panel]
    return cases, sha(canonical(cases))
