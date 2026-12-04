"""Compatibility imports for benchmark scripts using the core queue interpreter."""
from pathlib import Path
import sys

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.event_queue import (
    QueueDerivation, QueueRuleProfile, derive_queue, derive_queue_answer, queue_trace_events, queue_trace_size,
)

__all__ = [
    "QueueDerivation", "QueueRuleProfile", "derive_queue", "derive_queue_answer", "queue_trace_events", "queue_trace_size",
]
