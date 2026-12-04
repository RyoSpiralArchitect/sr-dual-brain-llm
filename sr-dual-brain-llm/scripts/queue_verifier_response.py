"""Recover the specific redundant closing tokens seen in queue verifications."""

from critic_claim_gate import VERIFIED_KEYS, _decode


def normalize_verifier_response(text):
    """Remove an extra array/object close after a complete verifier response.

    Preserve field values and evidence bytes for the existing claim gate. It
    still validates the requested fields, evidence, and corroboration.
    """
    if not isinstance(text, str):
        return text
    trimmed = text.rstrip(" \t\r\n")
    if not trimmed.endswith("]}"):
        return text
    prefix = trimmed[:-2]
    report = _decode(prefix)
    if not isinstance(report, dict) or set(report) != {"fields"}:
        return text
    rows = report["fields"]
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and set(row) == VERIFIED_KEYS and isinstance(row["field"], str)
        for row in rows
    ):
        return text
    return prefix
