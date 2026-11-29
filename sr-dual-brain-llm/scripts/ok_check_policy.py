"""Locally corroborate scalar SQLite drafts after a complete native ok verdict."""

from contextlib import closing
from dataclasses import dataclass
import re
import sqlite3

from coordinated_policy import answer_fields
from critic_claim_gate import _equal, _scalar


_CURRENT_HEADER = (
    "Evaluate exactly this SQLite query on its inline data. It returns one row; map each "
    "named output column to its value. Use JSON null for SQL NULL and use integers or "
    "strings for the other values."
)
_HISTORICAL_HEADER = (
    "Evaluate the following SQLite query on exactly the inline data. Report the values of "
    "all columns in its sole result row."
)
_NAME = r"[a-zA-Z_][a-zA-Z_0-9]*"
_FIELDS = rf"(?P<fields>{_NAME}(?:, {_NAME})*)"
_FOOTERS = {
    _CURRENT_HEADER: re.compile(
        rf"Return only one JSON object\. Use exactly these keys in any order: {_FIELDS}\. "
        r"No explanation or Markdown\."
    ),
    _HISTORICAL_HEADER: re.compile(
        r"Use JSON integers, strings, or null as appropriate\. A SQL NULL is JSON null\.\n"
        rf"Return only one JSON object, without Markdown or explanation\. Include exactly these keys: {_FIELDS}\."
    ),
}
_MAX_SQL_BYTES = 8192
_MAX_FIELDS = 16
_LIMITS = {
    "SQLITE_LIMIT_SQL_LENGTH": _MAX_SQL_BYTES,
    "SQLITE_LIMIT_LENGTH": 32768,
    "SQLITE_LIMIT_COLUMN": 64,
    "SQLITE_LIMIT_VDBE_OP": 10000,
    "SQLITE_LIMIT_EXPR_DEPTH": 60,
    "SQLITE_LIMIT_COMPOUND_SELECT": 8,
    "SQLITE_LIMIT_FUNCTION_ARG": 16,
    "SQLITE_LIMIT_ATTACHED": 0,
    "SQLITE_LIMIT_VARIABLE_NUMBER": 0,
}
_PURE_FUNCTIONS = frozenset({
    "abs", "coalesce", "count", "dense_rank", "first_value", "ifnull", "lag",
    "last_value", "lead", "length", "lower", "max", "min", "nth_value", "nullif",
    "rank", "row_number", "substr", "sum", "upper",
})


@dataclass(frozen=True)
class OkCheck:
    status: str
    mismatched_fields: tuple[str, ...] = ()

    @property
    def retain(self):
        return self.status == "confirmed"


def _native_ok(critic_stage):
    result = critic_stage.get("output")
    if (critic_stage.get("terminal") != "returned" or critic_stage.get("fatal") is not None
            or critic_stage.get("output_status") != "ok" or not isinstance(result, dict)):
        return False
    validation = result.get("critic_validation")
    return (result.get("verdict") == "ok" and result.get("issues") == []
            and result.get("fixes") == [] and result.get("critic_kind") == "external"
            and result.get("critic_status") == "ok" and result.get("critic_review_valid") is True
            and result.get("critic_external_review_valid") is True
            and validation == {"initial": {"status": "ok", "error_type": None}, "repair": None})


def _query(question, names):
    # Admit the entire question framing so trailing prose cannot change the task.
    if len(question) > 2 * _MAX_SQL_BYTES:
        return None
    header, _, remainder = question.partition("\n\n")
    sql, _, footer = remainder.rpartition("\n\n")
    pattern = _FOOTERS.get(header)
    match = pattern.fullmatch(footer) if pattern is not None else None
    if match is None or re.match(r"(?:WITH|SELECT)\b", sql, re.IGNORECASE) is None or not sql.endswith(";"):
        return None
    declared = match["fields"].split(", ")
    if len(declared) != len(names) or set(declared) != set(names):
        return None
    return sql


def _authorize(action, _first, second, _schema, _source):
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and second in _PURE_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _execute_inline(sql, names):
    # SQL comes from the question. Grant SELECT and pure built-ins only, with
    # no schema reads, file access, extension functions, writes, or recursion.
    # The default Python 3.10 runtime lacks per-connection execution limits.
    if not hasattr(sqlite3.Connection, "setlimit"):
        return "local_engine_unavailable", None
    fuel = 250

    def stop_after_budget():
        nonlocal fuel
        fuel -= 1
        return fuel <= 0

    try:
        if len(sql.encode("utf-8")) > _MAX_SQL_BYTES:
            return "unsupported_question", None
        with closing(sqlite3.connect(":memory:")) as connection:
            connection.execute("PRAGMA query_only = ON")
            connection.execute("PRAGMA temp_store = MEMORY")
            for limit, cap in _LIMITS.items():
                connection.setlimit(getattr(sqlite3, limit), cap)
            connection.set_authorizer(_authorize)
            connection.set_progress_handler(stop_after_budget, 100)
            cursor = connection.execute(sql)
            if cursor.description is None:
                return "unsupported_result", None
            columns = tuple(column[0] for column in cursor.description)
            rows = cursor.fetchmany(2)
    except (sqlite3.Error, MemoryError, UnicodeError):
        return "sql_unavailable", None
    if (len(rows) != 1 or len(columns) != len(names) or set(columns) != set(names)
            or not all(_scalar(value) for value in rows[0])):
        return "unsupported_result", None
    return "derived", dict(zip(columns, rows[0], strict=True))


def check_ok_draft(question, fields, draft_stage, critic_stage):
    """Return local corroboration only when an independent result covers the full draft.

    No benchmark truth or critic calculation is used. Every status other than
    confirmed leaves the existing coordinated route responsible for the answer.
    """
    if not _native_ok(critic_stage):
        return OkCheck("critic_not_native_ok")
    names = tuple(fields)
    if not 1 <= len(names) <= _MAX_FIELDS or len(set(names)) != len(names):
        return OkCheck("unsupported_fields")
    raw = draft_stage.get("output")
    if (draft_stage.get("output_status") != "complete" or draft_stage.get("fatal") is not None
            or not isinstance(raw, str) or len(raw) > _MAX_SQL_BYTES):
        return OkCheck("invalid_draft")
    draft = answer_fields(raw, names)
    if draft is None:
        return OkCheck("invalid_draft")
    sql = _query(question, names)
    if sql is None:
        return OkCheck("unsupported_question")
    status, derived = _execute_inline(sql, names)
    if derived is None:
        return OkCheck(status)
    fields = tuple(sorted(name for name in names if not _equal(draft[name], derived[name])))
    return OkCheck("contradicted", fields) if fields else OkCheck("confirmed")
