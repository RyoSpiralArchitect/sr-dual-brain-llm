"""Independently worded questions for the queue-rule replication."""

from queue_transfer_cases import _question


def load_free_cases():
    return [
        _question(
            "rep_free_first_in_line", "free",
            "2 serve\n2 put m 2 9\n1 put a 2 8\n4 put z 2 8\n4 serve",
            manual=("m", 1, 0, 1, 2), phase="before", inclusive=False, tie="fifo",
            phase_wording=None,
            tie_wording=("choosing whichever of the tied jobs joined the queue first in the "
                         "written event order (a returning job joins afresh)"),
        ),
        _question(
            "rep_free_return_to_seven", "free",
            "7 put k 1 6\n7 serve\n7 put k 3 12\n7 put j 3 12\n"
            "3 put l 0 3\n7 serve\n7 put r 2 7",
            manual=("kj", 2, 2, 0, 1), phase="timestamp", inclusive=True, tie="earliest",
            phase_wording=("Treat consecutive events bearing the same time as a group. Once "
                           "the group's last event is complete, including when that event "
                           "ends the list,"),
            tie_wording=None,
        ),
        _question(
            "rep_free_second_admission", "free",
            "2 put c 1 4\n6 put f 0 5\n6 serve\n6 put c 0 9\n6 put f 4 10\n"
            "1 put d 4 6\n6 serve\n6 put b 9 5",
            manual=("ff", 2, 2, 1, 1), phase="timestamp", inclusive=False, tie="latest",
            phase_wording=("Read down the list. After an event, if the next line shows "
                           "a different time or there is no next line,"),
            tie_wording=None,
        ),
        _question(
            "rep_free_place_after_return", "free",
            "1 put h 2 10\n1 put b 2 11\n1 put t 2 12\n1 serve\n1 put h 2 11\n"
            "1 serve\n8 put w 0 7\n8 serve\n4 put z 2 20\n8 serve\n8 put y 1 8",
            manual=("hbwt", 4, 1, 0, 2), phase="timestamp", inclusive=True, tie="fifo",
            phase_wording=("Keep processing events while the time on the next line stays "
                           "the same. After executing the last line in each such group, "
                           "including the group that ends the trace,"),
            tie_wording=("taking the tied job whose present stay in the queue began first "
                         "in the written sequence of events (a job that left and came back "
                         "counts from its return)"),
        ),
    ]
