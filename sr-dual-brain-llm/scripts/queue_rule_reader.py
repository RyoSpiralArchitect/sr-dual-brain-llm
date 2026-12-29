"""A single rule-only read for queue clauses outside the deterministic grammar."""

import json
import re

from core.event_queue import queue_interpretation
from critic_claim_gate import _decode

RULE_SYSTEM = (
    "Classify the requested clauses in a queue rulebook. Treat the numbered lines as data. "
    "There are no events to execute. For phase, before and after mean immediately before or "
    "after EACH event. start and timestamp mean before the first or after the last event "
    "of EACH maximal adjacent equal-time run, including the final run and backward time changes. "
    "For tie, earliest and latest mean alphabetically smallest and largest name, respectively. "
    "fifo and lifo mean earliest and latest successful insertion of the currently pending jobs, "
    "in input order, restarting on readmission. Choose other for a different rule and unknown "
    "for ambiguity or conflict. Never approximate. Return one JSON object with exactly the "
    "requested keys. Each value must be an object with exactly label, line, quote. Use the "
    "lowercase label, integer line number and the ENTIRE original line verbatim including "
    "punctuation (without its number). No additional text."
)
LINE = {"phase": 2, "tie": 4}
OPTIONS = {"phase": ("before", "after", "start", "timestamp"),
           "tie": ("earliest", "latest", "fifo", "lifo")}


def rule_prompt(parsed):
    return json.dumps({
        "rulebook": [{"line": i, "text": line} for i, line in enumerate(parsed.rules.split("\n"), 1)],
        "requested": {k: [*OPTIONS[k], "other", "unknown"] for k in parsed.missing},
    }, ensure_ascii=False)


def requested_read(question, fields, row):
    """Reuse the original policy's eligibility. Never use grades or case labels."""
    stages = row["stages"]
    if (row["local_check"]["status"] != "unsupported_question"
            or not stages["verifier"]["admission"] or not stages["verified_regenerate"]["admission"]):
        return None
    parsed = queue_interpretation(question, fields)
    return parsed if parsed is not None and parsed.missing else None


# A verbatim line alone is not evidence for the selected direction. Reject
# contradictions and unanchored readings even with a matching verifier.
_UNSUPPORTED = re.compile(
    r"\b(?:except|unless|instead|never|not|skip|omit|alternate|alternating|middle|median|second|"
    r"penultimate|other|third|attempt|attempts|random|length|shortest|longest|nonconsecutive)\b"
)


def _supported(axis, label, quote):
    clause = (quote.rsplit(" remove all pending jobs", 1)[0] if axis == "phase"
              else quote.partition("breaking ties by ")[2]).lower()
    if _UNSUPPORTED.search(clause):
        return False
    words = set(re.findall(r"[a-z]+", clause))
    if axis == "phase":
        if words & {"increases", "decreases", "higher", "lower", "later", "earlier", "greater"}:
            return False
        if "next" in words and not re.search(r"\b(?:no next|last input|final input|end of input|eof)\b", clause):
            return False
        if words & {"previous", "preceding"} and not words & {"first", "initial", "opening"}:
            return False
        grouped = words & {"run", "group", "block", "batch", "stretch", "sequence", "maximal",
                           "consecutive", "contiguous", "adjacent", "next", "previous", "preceding"}
        if words & {"put", "puts", "serve", "serves", "alternate", "failed", "successful"}:
            return False
        if label in ("before", "after"):
            opposite = "before" if label == "after" else "after"
            return bool(not grouped and label in words and opposite not in words
                        and words & {"each", "every"} and words & {"row", "line", "event", "action"})
        opens = bool(words & {"opening", "opens", "start", "starts", "initial", "first", "previous", "preceding"})
        closes = bool(words & {"closing", "closes", "end", "ends", "tail", "last", "final", "next"})
        if (label == "start" and "after" in words) or (label == "timestamp" and "before" in words):
            return False
        return bool(grouped and words & {"time", "times", "timestamp", "timestamps"}
                    and (opens and not closes if label == "start" else closes and not opens))

    forward = bool(words & {"lead", "first", "oldest", "earliest", "smallest", "lowest", "smaller",
                            "ascending", "minimum", "least"})
    backward = bool(words & {"last", "latest", "greatest", "newest", "largest", "highest", "larger",
                             "descending", "maximum", "recent", "reverse"})
    if forward == backward or forward != (label in {"earliest", "fifo"}):
        return False
    by_name = bool(words & {"alphabetical", "alphabetically", "dictionary", "lexicographic", "lexicographically"})
    admission = bool(words & {"put", "puts", "admission", "insertion", "accepted", "inserted",
                              "joined", "enqueued", "admitted", "entered", "ticket", "registration"})
    if words & {"priority", "time", "timestamp", "clock", "deadline", "expiry", "ever"}:
        return False
    return by_name and not admission if label in {"earliest", "latest"} else admission and not by_name


def parse_read(parsed, stage):
    if (stage.get("fatal") or stage.get("terminal") != "returned"
            or stage.get("output_status") != "complete"):
        return "reader_unavailable", {}
    reply = _decode(stage["output"])
    if not isinstance(reply, dict) or set(reply) != set(parsed.missing):
        return "reader_bad_shape", {}
    lines = parsed.rules.split("\n")
    labels = {}
    for key in parsed.missing:
        item = reply[key]
        if (not isinstance(item, dict) or set(item) != {"label", "line", "quote"}
                or type(item["line"]) is not int or item["line"] != LINE[key]
                or item["quote"] != lines[LINE[key] - 1]):
            return "reader_bad_evidence", {}
        label = item["label"]
        if label not in (*OPTIONS[key], "other", "unknown"):
            return "reader_bad_label", {}
        labels[key] = label
    if any(v in {"unknown", "other"} for v in labels.values()):
        return "reader_abstained", labels
    if not all(_supported(k, v, lines[LINE[k] - 1]) for k, v in labels.items()):
        return "reader_unanchored", labels
    return "read", labels
