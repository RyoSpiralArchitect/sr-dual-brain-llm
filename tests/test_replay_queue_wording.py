"""Check fallback provenance and pinned input validation for historical replay."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_e2e import unavailable
from replay_queue_wording import funded_solo_prefix, replay, replay_row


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


def test_solo_prefix_uses_the_funded_answer_even_if_a_later_revision_recovers():
    exact = {"grade": "exact"}
    wrong = {"grade": "semantic_wrong"}
    stages = {name: {"admitted": True, "label": name}
              for name in ("draft", "revision_1", "revision_2", "revision_3")}
    observed = {"draft": exact, "baseline_after_revisions": [wrong, exact, exact], "stages": stages,
                "admissions": {"candidate": 4, "baseline": 4}}
    for count, expected in ((1, exact), (2, wrong), (3, exact), (4, exact)):
        final, used = funded_solo_prefix(observed, count)
        assert final == expected
        assert used == list(stages.values())[:count]
    for count in (0, 5):
        with pytest.raises(ValueError, match="equally funded"):
            funded_solo_prefix(observed, count)
    stages["revision_1"]["admitted"] = False
    with pytest.raises(ValueError, match="unadmitted"):
        funded_solo_prefix(observed, 2)
