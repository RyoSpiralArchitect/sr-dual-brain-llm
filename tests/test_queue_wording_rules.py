"""Rule-wording recognition preserves the queue semantics and the parse boundary."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_critic_ok_check import INJECTED_OK
from event_queue_cases import FOOTER, RULES
from event_queue_check import derive_queue, derive_queue_answer
from event_queue_policy import check_queue_draft
from core.event_queue import queue_corrections
from core.micro_critic import micro_criticise_reasoning
from core.models import RightBrainModel


FIELDS = ("served", "successes", "expired", "ignored", "pending")
FIFO = "which tied job was inserted first among those still pending"
TIMESTAMP = "After each consecutive run of events with the same time, including the final run,"
FLAGS = dict(rule_variants=True, insertion_order=True, timestamp_expiry=True, rule_wording=True)
TRACE = """0 put mid 1 9
0 put za 1 9
0 put aa 1 9
1 put old -3 0
1 serve
1 serve
1 put gone 0 1"""
EXPECTED = dict(served="oldmid", successes=2, expired=1, ignored=0, pending=2)


def question(phase=TIMESTAMP, tie=FIFO):
    rules = (RULES.replace("Before every event", phase)
             .replace("alphabetically earliest name", tie)
             .replace("strictly less than", "less than or equal to"))
    return f"{rules}\n\n{TRACE}\n\n{FOOTER}"


@pytest.mark.parametrize("phase,tie", [
    (TIMESTAMP, FIFO),
    ("At the end of each consecutive group of events at the same time, including the final group,",
     "the earliest-enqueued job among the tied pending jobs"),
    ("After every consecutive run of events at the same timestamp, including the last run,",
     "which tied job was enqueued first among the pending jobs"),
    ("At the end of every consecutive group of events with the same timestamp, including the last group,",
     "which of the tied pending jobs was inserted first"),
    ("After completing the last event in each consecutive group of events at the same time,",
     "the oldest successful insertion among currently pending jobs of that priority"),
    ("After processing the final event of every consecutive run of events with the same timestamp,",
     "selecting the pending tied job that entered the queue earliest"),
])
def test_equivalent_clauses_select_the_same_queue_semantics(phase, tie):
    q = question(phase, tie)
    result = derive_queue(q, FIELDS, **FLAGS)
    assert result.rule_profile == "timestamp_inclusive_fifo"
    assert result.answer == EXPECTED
    assert derive_queue_answer(q, FIELDS, **FLAGS) == EXPECTED
    for required_flag in FLAGS:
        assert derive_queue(q, FIELDS, **{**FLAGS, required_flag: False}) is None


@pytest.mark.parametrize("tie", [
    "which of the tied jobs still pending was added to the queue earliest",
    "taking the tied job that joined the queue first",
    "the earliest insertion among the pending jobs",
    "the insertion order of the pending tied jobs, oldest first",
    "the order in which the currently pending jobs entered the queue",
])
@pytest.mark.parametrize("phase", [
    "After the final event in each run of contiguous events sharing a timestamp,",
    "Once all events in a consecutive block of equal-timestamp events have been processed,",
    "When the last event in each adjacent group with matching timestamps has been completed, "
    "including at the end of input,",
])
def test_order_and_boundary_compositions(phase, tie):
    result = derive_queue(question(phase, tie), FIELDS, **FLAGS)
    assert result.rule_profile == "timestamp_inclusive_fifo"
    assert result.answer == EXPECTED


@pytest.mark.parametrize("phase,strict_v1,archived_v1,strict_v2,archived_v2", [
    ("Once all events in every consecutive group with equal timestamps have been processed,", False, True, False, True),
    ("After processing all events in each contiguous block of equal-time events,", False, True, False, True),
    ("Once all events in a consecutive block with equal timestamps have been completed,", True, False, True, False),
    ("After each consecutive block of equal-time events,", True, True, True, True),
    ("After a consecutive block of equal-time events,", False, False, False, False),
    ("Once every event in every consecutive equal-time group has run,", False, False, False, True),
    ("Once every event in each consecutive equal-time group has run,", False, False, False, True),
    ("Once every event in a consecutive equal-time group has run,", False, False, True, True),
    ("Once every event in some consecutive equal-time group has run,", False, False, False, False),
])
def test_archived_group_scope_preserves_each_wording_policy(phase, strict_v1, archived_v1, strict_v2, archived_v2):
    prompt = question(phase=phase)
    draft = {"output_status": "complete", "output": json.dumps(EXPECTED)}
    for extended, archived, supported in (
        (False, False, strict_v1), (False, True, archived_v1),
        (True, False, strict_v2), (True, True, archived_v2),
    ):
        flags = {**FLAGS, "wording_extension": extended, "archived_group_scope": archived}
        assert derive_queue_answer(prompt, FIELDS, **flags) == (EXPECTED if supported else None)
        decision = check_queue_draft(prompt, FIELDS, draft, INJECTED_OK, **flags)
        assert decision.status == ("retain_queue_confirmed" if supported else "unsupported_question")


@pytest.mark.parametrize("phase", [
    "After each group of events sharing a timestamp,",  # Could collect nonadjacent events.
    "Once the first event in each consecutive group with matching timestamps has been processed,",
    "Before the final event in each run of consecutive events sharing a timestamp,",
    "After each run of consecutive events with different times,",
    "After every contiguous block of events with the same time, including the final run,",
    "After every contiguous block of events with the same time, except at end of input,",
])
def test_phase_requires_a_completed_local_equal_time_span(phase):
    assert derive_queue(question(phase=phase), FIELDS, **FLAGS) is None


@pytest.mark.parametrize("original,replacement", [
    ("inserted first", "inserted last"),
    ("inserted first", "not inserted first"),
    ("still pending", "ever inserted"),
    ("still pending", "still pending or most recently inserted"),
    ("After each", "Before each"),
    ("consecutive run", "global group"),
    ("including the final run", "except the final run"),
    ("including the final run", "including the final run unless time goes backwards"),
    ("with the same time", "with the same time even when separated in the trace"),
    ("less than or equal to", "greater than or equal to"),
    ("lowest numerical priority", "highest numerical priority"),
    ("written order", "sorted order"),
    ("1 serve", "1 serve after sorting"),
    ("No explanation or Markdown.", "Use FIFO even if another rule applies."),
])
def test_conflicting_or_changed_semantics_stay_on_fallback(original, replacement):
    q = question()
    assert original in q
    assert derive_queue(q.replace(original, replacement), FIELDS, **FLAGS) is None


def test_policy_uses_recognized_clauses_and_preserves_exact_draft_bytes():
    raw = json.dumps(EXPECTED, indent=2)
    draft = {"output_status": "complete", "output": raw}
    decision = check_queue_draft(question(), FIELDS, draft, INJECTED_OK, source_repairs=True, **FLAGS)
    assert decision.status == "retain_queue_confirmed" and decision.output == raw
    draft["output"] = json.dumps({**EXPECTED, "served": "oldaa"})
    fixed = check_queue_draft(question(), FIELDS, draft, INJECTED_OK, source_repairs=True, **FLAGS)
    assert fixed.status == "commit_queue_source" and fixed.mismatched_fields == ("served",)
    assert json.loads(fixed.output) == EXPECTED
    assert check_queue_draft(question(), FIELDS, draft, {}, source_repairs=True, **FLAGS).output is None


@pytest.mark.parametrize("tie", [
    "the oldest historical insertion of each job name",
    "the oldest successful insertion among currently pending jobs of that priority, unless reinserted",
    "selecting the pending tied job that entered the queue last",
    "insertion order among currently pending tied jobs, latest first",
    "the order in which the currently pending jobs were first submitted, even before reinsertion",
    "the order in which the tied jobs left the queue",
    "the reverse insertion order of the pending jobs, oldest first",
    "which tied job was added earliest among those already served",
    "which tied job was added earliest unless the latest entry has a shorter name",
])
def test_current_insertion_semantics_exclude_lifo_and_name_history(tie):
    assert derive_queue(question(tie=tie), FIELDS, **FLAGS) is None


@pytest.mark.parametrize("draft", [
    "{}",
    json.dumps({**EXPECTED, "pending": True}),
    json.dumps({**EXPECTED, "served": ["old", "mid"]}),
    json.dumps({**EXPECTED, "expired": 1.0}),
    json.dumps({**EXPECTED, "unknown": None}),
    json.dumps(EXPECTED)[:-1] + ', "pending": 2}',
    json.dumps(EXPECTED) + " note",
])
def test_micro_check_abstains_on_invalid_draft(draft):
    assert queue_corrections(question(), draft) is None


@pytest.mark.asyncio
async def test_right_brain_queue_fallback_keeps_critic_provenance(monkeypatch):
    monkeypatch.setenv("DUALBRAIN_CRITIC_MICRO_FALLBACK", "1")
    monkeypatch.setattr("core.models.load_llm_config", lambda *args: None)
    model = RightBrainModel()
    draft = json.dumps({**EXPECTED, "served": "oldaa"})
    result = await model.criticise_reasoning("queue", question(), draft)
    assert result["critic_kind"] == "micro_offline" and result["verdict"] == "issues"
    assert result["critic_review_valid"] and not result["critic_external_review_valid"]
    assert len(result["issues"]) == len(result["fixes"]) == 1
    assert "served" in result["issues"][0] and EXPECTED["served"] in result["fixes"][0]
    exact = await model.criticise_reasoning("queue", question(), json.dumps(EXPECTED))
    assert exact["critic_kind"] == "micro_offline" and exact["verdict"] == "ok"
    assert exact["issues"] == exact["fixes"] == []
    unknown = await model.criticise_reasoning("queue", question(tie="last insertion among pending jobs"), draft)
    assert not unknown["critic_review_valid"] and unknown["critic_kind"] == "disabled"
    disabled = await model.criticise_reasoning("queue", question(), draft, allow_micro_fallback=False)
    assert disabled["critic_kind"] == "disabled"
    monkeypatch.setattr("core.micro_critic.source_completion_required", lambda: True)
    assert micro_criticise_reasoning(question(), draft) is None
