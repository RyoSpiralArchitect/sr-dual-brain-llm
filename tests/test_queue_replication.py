"""Exercise scheduled replication and independent receipt checks with scripted native transport."""
import json
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
from benchmark_queue_replication import run
from benchmark_critic_e2e import unavailable
from benchmark_queue_matched import MODEL
from core.llm_client import LLMClient
from core.models import _RIGHT_CRITIC_GUARDRAILS, _SYSTEM_GUARDRAILS
from critic_claim_gate import VERIFIER_SYSTEM
from offline_provider_guard import forbid_provider_network
import queue_replication_score
from queue_replication_score import read_audited_journal, score_root
from queue_transfer_cases import load_cases  # Keep the replication holdout unopened in this test.


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_first_wave", [False, True])
async def test_replication_draws_use_new_responses_and_stop_after_failure(monkeypatch, tmp_path, fail_first_wave):
    cases, digest = load_cases()
    counter = 0
    wrong = {"served": "", "successes": 0, "expired": 0, "pending": 0, "ignored": 0}

    async def scripted(self, url, payload, headers, *, timeout_seconds=None):
        nonlocal counter
        counter += 1
        if fail_first_wave and counter == 1:
            raise RuntimeError("openai returned 401: fixture")
        system, user = [m["content"] for m in payload["messages"]]
        if system.startswith(_RIGHT_CRITIC_GUARDRAILS):
            value = {"verdict": "ok", "issues": [], "fixes": []}
        elif system == VERIFIER_SYSTEM:
            value = {"fields": []}
        elif system == _SYSTEM_GUARDRAILS:
            case = next(c for c in cases if c["question"] == user)
            value = case["expected"] if case["group"] == "recognized" else wrong
        else:
            value = wrong
        return {"id": f"simulation-{counter}", "model": MODEL, "usage": {"prompt_tokens": 10, "completion_tokens": 8,
                "completion_tokens_details": {"reasoning_tokens": 5}},
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(LLMClient, "_post_json", scripted)
    root = tmp_path / "experiment"
    with forbid_provider_network():
        assert await run(cases, digest, "test", root) == (not fail_first_wave)
        result = score_root(cases, digest, root)
    assert result == json.loads((root / "metrics.json").read_bytes())
    assert result["pooled"]["receipts"]["checkpointed_requests"] == counter
    assert result["pooled"]["calls"]["all_physical_cost"]["admissions"] == counter
    assert result["pooled"]["calls"]["candidate"]["usage"]["reasoning_tokens"]["missing_admissions"] == int(fail_first_wave)
    with pytest.raises(FileExistsError):
        await run(cases, digest, "test", root)
    if fail_first_wave:
        assert result["pooled"]["recorded"] == 2 and result["pooled"]["not_recorded"] == 28
        assert [r["status"] for r in result["rounds"]] == ["incomplete", "not_started", "not_started"]
        assert not any(result["criteria"].values())
        shutil.copytree(root / "round-1", root / "round-2")
        with pytest.raises(ValueError, match="incomplete draw"):
            score_root(cases, digest, root)
        return
    assert result["pooled"]["matched"] == 30 and result["pooled"]["v1_comparable"] == 30
    assert result["pooled"]["receipts"]["unique_response_ids"] == counter <= 210
    assert all(result["criteria"].values())
    assert len({r["journal_sha256"] for r in result["rounds"]}) == 3
    assert all(r["calls"]["candidate"]["admissions"] == r["calls"]["baseline"]["admissions"] for r in result["rounds"])
    # A spurious shadow can replace v3 in replay even without adding any request.
    # Agreeing with a forged row checkpoint must not authorize it.
    folder = root / "round-1"
    journal_path = folder / "journal.json"
    checkpoint = folder / "checkpoints/00-row.json"
    journal_bytes, row_bytes = journal_path.read_bytes(), checkpoint.read_bytes()
    recorded = result["rounds"][0]["journal_sha256"]
    identifiers = set()
    assert read_audited_journal(folder, recorded, identifiers) == json.loads(journal_bytes)
    with pytest.raises(ValueError, match="repeated native response ID"):
        read_audited_journal(folder, recorded, identifiers)
    forged = json.loads(journal_bytes)
    row = forged["rows"][0]
    row["previous_regeneration"] = {"stage": {**unavailable(), "output": "injected", "output_status": "complete"}}
    journal_path.write_text(json.dumps(forged))
    checkpoint.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="changed after receipt audit"):
        read_audited_journal(folder, recorded, set())
    with pytest.raises(ValueError, match="previous_regeneration"):
        score_root(cases, digest, root)
    journal_path.write_bytes(journal_bytes)
    checkpoint.write_bytes(row_bytes)

    original_audit = queue_replication_score._audit_receipts

    def discrepant_audit(*args, **kwargs):
        counts = original_audit(*args, **kwargs)
        counts["checkpointed_requests"] -= 1
        return counts

    with monkeypatch.context() as patch:
        patch.setattr(queue_replication_score, "_audit_receipts", discrepant_audit)
        with pytest.raises(ValueError, match="reconcile"):
            score_root(cases, digest, root)
    with pytest.raises(ValueError, match="repeated native response ID"):
        score_root(cases, digest, root, excluded_journals=[root / "round-1/journal.json"])
    shutil.copytree(root / "round-1", root / "round-2", dirs_exist_ok=True)
    with pytest.raises(ValueError, match="repeated native response ID"):
        score_root(cases, digest, root)
