"""Recognize additional expiry and current-admission clauses for queue traces."""

import re


# The caller still requires the enclosing written-order event rules and footer.
# Match the complete clause, including any qualification about the last run.
_RUN = r"(?:run|group|block|sequence|stretch)"
_ROW = r"(?:row|line|event|action)"
_ADJACENT = r"(?:consecutive|contiguous|adjacent)"
_SAME_TIME = r"(?:(?:equal|identical|matching) (?:times|timestamps)|(?:the same|a common) (?:time|timestamp))"

_START = re.compile(
    rf"(?:At the (?:start|opening) of each {_RUN} of {_ADJACENT} {_ROW}s with {_SAME_TIME}, "
    rf"before the (?:opening|first) {_ROW},"
    rf"|(?:On|At) the first (?:input )?(?P<row>row|line) and (?:whenever|when) a (?P=row)'s "
    rf"(?:time|timestamp) is different from the (?P=row) above it, before processing that (?P=row),"
    rf"|Before a {_ROW} that starts a distinct (?:time|timestamp) {_RUN}, including the first {_ROW} "
    rf"and backward jumps in time,"
    rf"|Take a (?P<run>{_RUN}) to be a maximal {_ADJACENT} (?:sequence|stretch) with one (?:time|timestamp)\. "
    rf"Before executing a (?P=run)'s (?:opening|first) {_ROW},"
    rf"|(?:Immediately before|Before) the first {_ROW} in each {_ADJACENT} same-(?:time|timestamp) {_RUN}, "
    rf"including the opening {_RUN},)"
)

_END = re.compile(
    rf"(?:On finishing the (?:tail|last|final) {_ROW} of each {_ADJACENT} equal-time {_RUN}, "
    rf"(?:even the one|including the one) at (?:the )?end of input,"
    rf"|Only on leaving a (?P<run>{_RUN}) of {_ADJACENT} equal-time {_ROW}s or reaching the end, "
    rf"using the time of that (?P=run),"
    rf"|(?:Complete|Finish) the (?:whole )?uninterrupted {_RUN} at the current (?:time|timestamp)\. "
    rf"At a time change or (?:EOF|end of input), using the time just completed,"
    rf"|(?:Do|Run) all {_ADJACENT} {_ROW}s with (?:the same|a common) (?:time|timestamp) first\. "
    rf"At the end of each such {_RUN}, using that (?:common|same) (?:time|timestamp),"
    rf"|If a {_ROW} is the last input or the next {_ROW} has a different (?:time|timestamp), "
    rf"then after the current {_ROW} and with its (?:time|timestamp),)"
)

_SELECT = r"(?:choosing|selecting|serving|taking|picking)"
_FIFO = re.compile(
    rf"(?:(?:{_SELECT} )?the (?:tied )?job that has waited through the most input {_ROW}s since its current admission"
    rf"|(?:{_SELECT} )?the (?:tied )?job whose current (?:period|stay) in the queue began at the "
    rf"earliest successful put (?:row|line)"
    rf"|the registration sequence of currently (?:outstanding|pending) tied jobs, "
    rf"(?:taking|using) the oldest registration first"
    rf"|the lowest sequence number among tied jobs\. Give each successful put the next number, "
    rf"even when a name is reused"
    rf"|the smallest input position of the surviving jobs' successful puts, "
    rf"regardless of the clock values on those {_ROW}s"
    rf"|a ticket issued at each successful put\. Tickets increase in (?:input|written) order\. "
    rf"Choose the (?:smallest|lowest) ticket among the tied jobs)"
)

_LIFO = re.compile(
    rf"(?:(?:{_SELECT} )?the (?:tied )?job whose successful (?:insertion|put) for its current "
    rf"(?:pending stay|queue stay) appears (?:last|latest) in the input"
    rf"|using a stack for equal priorities: (?:give precedence to|choose) the most recently "
    rf"(?:accepted|successful) put (?:that is )?still pending"
    rf"|reverse input order of the successful puts that created the current pending entries"
    rf"|the greatest (?:row|line) number among the successful put (?:rows|lines) corresponding to "
    rf"the tied jobs that are still present"
    rf"|(?:the )?(?:latest|last) (?:successful )?insertion among the tied jobs that remain in the queue)"
)


def extended_expiry_phase(clause):
    """Identify a sweep at the start or end of a contiguous equal-time run."""
    if _START.fullmatch(clause):
        return "start"
    if _END.fullmatch(clause):
        return "timestamp"
    return None


def extended_tie_order(clause):
    """Identify first or last current admission, in written row order."""
    if _FIFO.fullmatch(clause):
        return "fifo"
    if _LIFO.fullmatch(clause):
        return "lifo"
    return None


# Additional, opt-in constituents. Match the entire clause, with direction,
# unit of time and admission identity in the same expression.
_EACH_ACTION = re.compile(
    rf"(?P<side>Before|After|Immediately before|Immediately after) "
    rf"(?:(?:executing|processing) )?(?:each|every) (?:input )?{_ROW},?"
)
_BOUNDARY = re.compile(
    rf"(?P<edge>Before (?:executing )?the first|After (?:executing )?the last) {_ROW} "
    rf"(?:in|of) each (?:maximal|uninterrupted|contiguous|consecutive) (?P<run>{_RUN}) of "
    rf"(?:same-(?:time|timestamp) {_ROW}s|{_ROW}s (?:with|at) {_SAME_TIME})"
    rf"(?:, including the (?:last|final) (?P=run))?,"
)
_NEXT_ROW = re.compile(
    rf"(?:(?:Read down the list\. )?After (?:an event|each {_ROW}), if the next (?P<unit>line|row) "
    rf"shows a different (?:time|timestamp) or there is no next (?P=unit),"
    rf"|Finish the current (?P<row>row|line) and look ahead\. If there is no next (?P=row) or "
    rf"its (?P<clock>time|timestamp) differs from the current (?P=row)'s (?P=clock),)"
)
_OPEN_RUN = re.compile(
    rf"(?:Just )?[Aa]s each (?:uninterrupted|contiguous) {_RUN} of (?:equal|identical) "
    rf"(?:times|timestamps) opens, before its first {_ROW},"
)
_POSITION = re.compile(
    rf"(?:(?:{_SELECT} )?the (?:tied )?job whose (?:current|present) (?:stay|spell) "
    rf"in the queue (?:began|started) (?:on|at) the (?P<position>earliest|latest) "
    rf"(?:successful )?put (?:row|line)"
    rf"|(?:{_SELECT} )?the (?:tied )?job with the (?P<number>smallest|largest|lowest|highest) "
    rf"(?:input )?(?:row|line) number for its (?:current|present) (?:admission|successful put)"
    rf"|(?:{_SELECT} )?whichever of the tied pending jobs (?:joined|entered) the queue "
    rf"(?P<entry>earliest|latest|first|last)"
    rf"|(?:{_SELECT} )?whichever of the tied jobs (?:joined|entered) the queue "
    rf"(?P<returning>first|last) in (?:the )?written event order \(a returning job joins afresh\)"
    rf"|the (?P<unit>row|line) number of the put that (?:began|started) each tied job's current stay "
    rf"\((?P<rank>smaller|larger) (?P=unit) number wins\)"
    rf"|the location of each tied job's current successful put in the input "
    rf"\(prefer the one on the (?P<line>first|last) such line\))"
)


def composed_phase(clause):
    if _NEXT_ROW.fullmatch(clause):
        return "timestamp"
    if _OPEN_RUN.fullmatch(clause):
        return "start"
    match = _EACH_ACTION.fullmatch(clause)
    if match:
        return match["side"].split()[-1].lower()
    match = _BOUNDARY.fullmatch(clause)
    if match:
        return "start" if match["edge"].startswith("Before") else "timestamp"
    return None


def composed_order(clause):
    match = _POSITION.fullmatch(clause)
    if match:
        direction = next(match[k] for k in ("position", "number", "entry", "returning", "rank", "line")
                         if match[k] is not None)
        return "fifo" if direction in {"earliest", "smallest", "lowest", "first", "smaller"} else "lifo"
    return None
