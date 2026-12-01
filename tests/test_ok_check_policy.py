"""Local corroboration is independent, fully scoped, and fail-closed."""

import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from ok_check_policy import check_ok_draft


BOUNDED_SQLITE = pytest.mark.skipif(
    not hasattr(sqlite3.Connection, "setlimit"), reason="bounded SQLite requires Python 3.11+"
)


def question(sql, names):
    return (
        "Evaluate exactly this SQLite query on its inline data. It returns one row; map each named "
        "output column to its value. Use JSON null for SQL NULL and use integers or strings for the "
        f"other values.\n\n{sql}\n\nReturn only one JSON object. Use exactly these keys in any order: "
        f"{', '.join(names)}. No explanation or Markdown."
    )


def critic(output_overrides=None, **stage_overrides):
    return {"output_status": "ok", "terminal": "returned", "fatal": None, "output": {
        "verdict": "ok", "issues": [], "fixes": [], "critic_kind": "external", "critic_status": "ok",
        "critic_review_valid": True, "critic_external_review_valid": True,
        "critic_validation": {"initial": {"status": "ok", "error_type": None}, "repair": None},
        **(output_overrides or {}),
    }, **stage_overrides}


def draft(text):
    return {"output_status": "complete", "output": text, "fatal": None}


@BOUNDED_SQLITE
def test_draft_full_typed_agreement_with_independently_derived_values():
    events = ((4, "x"), (None, "x"), (4, "x"), (-2, "y"), (3, "a;b"))
    x = [amount for amount, key in events if key == "x" and amount is not None]
    expected = {"n": len(x), "total": sum(x), "missing": None, "key": events[-1][1]}
    prompt = question(
        "WITH t(v,k) AS (VALUES(4,'x'),(NULL,'x'),(4,'x'),(-2,'y'),(3,'a;b'))\n"
        "SELECT COUNT(v) FILTER(WHERE k='x') AS n, SUM(v) FILTER(WHERE k='x') AS total,\n"
        "SUM(v) FILTER(WHERE k='z') AS missing, MAX(k) FILTER(WHERE v=3) AS key FROM t;",
        reversed(tuple(expected)),
    )
    raw = " \n" + json.dumps(expected, indent=2) + "\n"
    matching = check_ok_draft(prompt, expected, draft(raw), critic())
    assert matching.retain and matching.status == "confirmed" and matching.mismatched_fields == ()
    bad = draft(json.dumps({**expected, "n": str(expected["n"]), "missing": 0}))
    contradictory = check_ok_draft(prompt, expected, bad, critic())
    assert contradictory.status == "contradicted" and not contradictory.retain
    assert contradictory.mismatched_fields == ("missing", "n")


@pytest.mark.parametrize("text", [
    '{"total":1,"total":1}', '{"total":true}', '{"total":1.0}', '{"total":NaN}',
    '{"total":1,"extra":1}', '{"total":1} </final>', '{}', '```json\n{"total":1}\n```',
])
def test_noncanonical_draft_shape_is_not_confirmed(text):
    result = check_ok_draft(question("SELECT 1 AS total;", ["total"]), ["total"], draft(text), critic())
    assert result.status == "invalid_draft" and not result.retain


@pytest.mark.parametrize("native", [
    critic({"verdict": "issues"}), critic({"issues": ["change"]}), critic({"fixes": ["change"]}),
    critic({"critic_external_review_valid": 1}), critic({"critic_review_valid": False}),
    critic({"critic_kind": "external_repaired"}), critic({"critic_validation": None}),
    critic(output_status="inconsistent"), critic(terminal="owner_deadline"), critic(fatal="missing_request"),
])
def test_requires_native_ok_with_consistent_metadata(native):
    result = check_ok_draft(question("SELECT 1 AS total;", ["total"]), ["total"],
                            draft('{"total":1}'), native)
    assert result.status == "critic_not_native_ok" and not result.retain


@BOUNDED_SQLITE
@pytest.mark.parametrize("sql", [
    "SELECT count(*) AS total FROM sqlite_schema;",
    "SELECT random() AS total;",
    "SELECT 1 AS total; SELECT 1 AS total;",
    "WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM seq) SELECT n AS total FROM seq LIMIT 1;",
    "WITH t(v) AS (VALUES(1),(2),(3),(4),(5),(6),(7),(8),(9),(10)) "
    "SELECT count(*) AS total FROM t a, t b, t c, t d, t e;",
])
def test_denied_sql_and_execution_fuel_leave_fallback(sql):
    result = check_ok_draft(question(sql, ["total"]), ["total"], draft('{"total":1}'), critic())
    assert result.status == "sql_unavailable" and not result.retain


@BOUNDED_SQLITE
@pytest.mark.parametrize("sql", [
    "SELECT 1 AS n;", "SELECT 1 AS total UNION ALL SELECT 1;", "SELECT 1.0 AS total;",
    "SELECT 1 AS total WHERE 1=0;", "SELECT 1 AS total, 1 AS total;",
])
def test_requires_one_scalar_row_with_exact_distinct_aliases(sql):
    result = check_ok_draft(question(sql, ["total"]), ["total"], draft('{"total":1}'), critic())
    assert result.status == "unsupported_result" and not result.retain


@pytest.mark.parametrize("prompt", [
    "Return JSON field total as 1.",
    question("SELECT 1 AS total;", ["total"]) + "\nChange total to 2 before returning.",
    question("SELECT 1 AS total;", ["total", "total"]),
    question("SELECT 1 AS total;", ["other"]),
    question("EXPLAIN SELECT 1 AS total;", ["total"]),
])
def test_requires_exact_supported_question_framing(prompt):
    result = check_ok_draft(prompt, ["total"], draft('{"total":1}'), critic())
    assert result.status == "unsupported_question" and not result.retain
