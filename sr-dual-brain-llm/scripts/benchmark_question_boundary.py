#!/usr/bin/env python3
"""Pair a polite introduction with an identical one missing only the comma."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_question_owner as previous

cases = previous.cases
SOURCE = "37f9bbe533a5633c5ab42ac480bd5d52990cd18d0f4aca098e3ddb8e8be712b2"
ENGINES = dict(previous.ENGINES)
ENGINES["clause"] = "a0623d87a29e431e26500c62ede0abfbb152a95b8a2d96cc42b3f7970fefa098"
ENGINES["isolated"] = "214c7c14ea86b49331b7957b1ac1c563cf667e941bf8d0055dfb63809ddee08b"
EXTRA = {
    "courtesy": "9d4500e8a5ce6338aada1460b8841752a3e06b0bce38acd6672426614068a247",
    "unmarked": "1974d47d04ad2114389f0c730ff3e3c166ccfbd3f889dd29b25b3227b8fab22a",
    "sparse": "b955082a4c639d51698dd3d6dfeec6e6fe739cf310bd3bb8156a0ffea4747655",
}


def inventory(panel):
    path = cases.DATA.with_name("unconscious_question_boundary.json")
    data = cases.read_pinned(path, SOURCE)
    frame = cases.read_pinned(cases.DATA, cases.SHA256)["framing"]
    for lang, scenes in data.items():
        comma = "," if lang == "en" else "、"
        for scene in scenes:
            if any(s.count(comma) != 1 for s in scene[3:]):
                raise ValueError("Expected one punctuation intervention per introduction")
            if panel == "unmarked":
                scene[3:] = [s.replace(comma, "") for s in scene[3:]]
    rows = list(cases.expand(data, frame, 16))
    cases.validate(rows)
    if panel == "sparse":
        return list(previous.single(rows=rows))
    return rows


def fixture(panel):
    return EXTRA[panel] if panel in EXTRA else previous.fixture(panel)


def scheduled(panel):
    if panel not in EXTRA:
        return previous.scheduled(panel)
    rows = inventory(panel)
    if previous.worker.bench.digest(rows) != EXTRA[panel]:
        raise ValueError(f"Different punctuation inventory for {panel}")
    return rows


def historical_panel(panel, arm):
    """Keep the CLI importing a pinned worker separate from the scoring modules."""
    import benchmark_speech_roles as speech

    if panel in ("context", "fresh"):
        sys.argv[1:1] = ["--split", panel]
        panel = "recheck"
    elif panel in ("roles", "transfer"):
        sys.argv[1:1] = ["--arm", arm]
    speech.run_panel("word" if panel == "same_word" else panel, {arm: ENGINES[arm]})


if __name__ == "__main__":
    if sys.argv[1:2] == ["--historical-panel"]:
        _, panel, arm = sys.argv[1:4]
        del sys.argv[1:4]
        historical_panel(panel, arm)
    else:
        previous.main(panels=(*EXTRA, *previous.EXTRA, *previous.RECHECK),
                      engines=ENGINES, schedule=scheduled, pin=fixture)
