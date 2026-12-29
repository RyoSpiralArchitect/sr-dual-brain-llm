"""An unavailable final or solo prefix must never become an observed gain."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from replay_queue_rule_grammar import summarize


def test_cost_comparison_excludes_missing_regeneration_but_separates_missing_solo():
    def arm(grade, calls, solo="exact"):
        return {"grade": grade, "solo": solo, "calls": calls,
                "downstream": {"verifier": int(calls > 2), "verified_regenerate": int(calls == 4)}}

    rows = [
        {"id": "a", "key": "a/1", "draft": "semantic_wrong", "reference": arm("semantic_wrong", 4),
         "grammar": arm("exact", 2)},
        {"id": "a", "key": "a/2", "draft": "exact", "reference": arm(None, 4), "grammar": arm("exact", 2)},
        {"id": "b", "key": "b/1", "draft": "exact", "reference": arm("exact", 3, None),
         "grammar": arm("semantic_wrong", 2)},
    ]
    report = summarize(rows)
    assert report["comparable"] == report["comparable_cases"] == 2
    assert report["reference"]["calls"] == 7 and report["grammar"]["calls"] == 4
    assert report["reference"]["solo"]["unobserved"] == 1
    assert report["wins"] == ["a/1"] and report["losses"] == ["b/1"]
    assert report["unobserved"] == {"reference": ["a/2"], "grammar": []}
    assert report["grammar"]["repaired"] == 1 and report["grammar"]["damaged"] == 1
    assert report["including_both_solo_prefixes"]["draws"] == 1
