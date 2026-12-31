#!/usr/bin/env python3
"""Create a disposable control. Never patch the live checkout."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_dialogue_flow as study


def build(source, destination, *, clause=False):
    if clause:
        from benchmark_question_boundary import ENGINES
        original_pin, reset_pin = ENGINES["clause"], ENGINES["isolated"]
    else:
        original_pin, reset_pin = study.ENGINES["linked"], study.ENGINES["reset"]
    if destination.exists() or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("A separate, new directory is required")
    recorder = study.worker.bench.retention.bench
    digest = study.worker.bench.digest
    original = recorder.runtime(source)
    if digest(original) != original_pin:
        raise ValueError("Unexpected source reader")
    filename = "core/unconscious_field.py"
    old = "return parse_intent(question, previous=self._question_link)"
    text = (source / filename).read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise ValueError("The speaker link is no longer uniquely identifiable")
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__"))
    (destination / filename).write_text(text.replace(old, "return parse_intent(question, previous=None)"),
                                        encoding="utf-8")
    changed = recorder.runtime(destination)
    if [p for p in original if original[p] != changed.get(p)] != [filename]:
        raise ValueError("Unexpected change to the context control")
    if digest(changed) != reset_pin:
        raise ValueError("Different context control")
    print(digest(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--clause", action="store_true", help="Isolate the later boundary reader")
    args = parser.parse_args()
    build(args.source, args.destination, clause=args.clause)
