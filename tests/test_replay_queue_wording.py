"""Check fallback provenance and pinned input validation for historical replay."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_e2e import unavailable
from replay_queue_wording import replay, replay_row


def test_replay_refuses_an_unobserved_fallback():
    case = {"id": "missing", "question": "Unknown rule"}
    native = {"stages": {name: unavailable() for name in ("draft", "critic", "coordinated")}}
    with pytest.raises(ValueError, match="no fallback"):
        replay_row(case, native, {"candidate_fallback_reason": None})


def test_replay_rejects_unpinned_journal(tmp_path):
    journal = tmp_path / "journal.json"
    journal.write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        replay(journal)
