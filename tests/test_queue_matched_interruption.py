"""Incomplete matched waves keep their private per-call and per-pair evidence."""
import asyncio
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sr-dual-brain-llm/scripts"))
import benchmark_queue_matched as bench
from core.llm_client import LLMClient
from core.models import _RIGHT_CRITIC_GUARDRAILS
from critic_claim_gate import VERIFIER_SYSTEM
from offline_provider_guard import forbid_provider_network
from queue_matched_cases import load_cases
from queue_run_evidence import QueueRunEvidence


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["cancel", "exception"])
async def test_interrupted_wave_keeps_inflight_call_and_completed_later_sibling(monkeypatch, tmp_path, interruption):
    cases, digest = load_cases()
    first, second = (case for case, _ in bench.schedule(cases, "natural")[:2])
    checkpoints = tmp_path / "checkpoints"
    sibling_saved = asyncio.Event()
    requests = []
    write = QueueRunEvidence.write

    def record(self, filename, data):
        write(self, filename, data)
        if filename == "01-row.json":
            sibling_saved.set()

    async def post(self, url, payload, headers, *, timeout_seconds):
        requests.append(payload)
        number = len(requests)
        system, prompt = (m["content"] for m in payload["messages"])
        if prompt == first["question"] and interruption == "cancel":
            await asyncio.Event().wait()
        if system.startswith(_RIGHT_CRITIC_GUARDRAILS):
            output = {"verdict": "ok", "issues": [], "fixes": []}
        elif system == VERIFIER_SYSTEM:
            output = {"fields": []}
        else:
            output = first["expected"] if prompt == first["question"] else second["expected"]
        return {"id": f"receipt-{number}", "model": bench.MODEL,
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}]}

    stage = bench.QueueWordingTrial.stage

    async def staged(self, name, **kwargs):
        result = await stage(self, name, **kwargs)
        if self.question == first["question"] and name == "draft" and interruption == "exception":
            await sibling_saved.wait()
            raise ValueError("simulated runner failure")
        return result

    monkeypatch.setenv("OPENAI_API_KEY", "unused-interruption-fixture")
    monkeypatch.delenv("DUALBRAIN_CRITIC_JSON_REPAIR_CALL", raising=False)
    monkeypatch.setenv("DUALBRAIN_ANSWER_REASONING_EFFORT", "low")
    monkeypatch.setattr(QueueRunEvidence, "write", record)
    monkeypatch.setattr(LLMClient, "_post_json", post)
    monkeypatch.setattr(bench.QueueWordingTrial, "stage", staged)
    with forbid_provider_network():
        run = asyncio.create_task(bench.live(cases, digest, "scripted", tmp_path))
        await asyncio.wait_for(sibling_saved.wait(), timeout=5)
        if interruption == "cancel":
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        else:
            with pytest.raises(ValueError, match="simulated runner failure"):
                await run
        journal_bytes = (tmp_path / "journal.json").read_bytes()
        assert "DUALBRAIN_CRITIC_JSON_REPAIR_CALL" not in os.environ
        assert os.environ["DUALBRAIN_ANSWER_REASONING_EFFORT"] == "low"
        journal = json.loads(journal_bytes)
        assert journal["rows"] == [] and not journal["complete"]
        assert journal["interrupted"]["wave_offset"] == 0
        count = len(requests)
        with pytest.raises(FileExistsError):
            await bench.live(cases, digest, "scripted", tmp_path)
        assert (tmp_path / "journal.json").read_bytes() == journal_bytes and len(requests) == count

    rows = list(checkpoints.glob("*-row.json"))
    assert len(rows) == 1 and json.loads(rows[0].read_bytes())["case_id"] == second["id"]
    assert len(list(checkpoints.glob("*-before.json"))) == len(list(checkpoints.glob("*-after.json"))) == count
    pending = json.loads((checkpoints / "00-01-before.json").read_bytes())
    assert pending["stage"] == "draft" and pending["case_id"] == first["id"]
    assert pending["receipt"]["request"] == requests[0]
    terminal = json.loads((checkpoints / "00-01-after.json").read_bytes())["receipt"]
    assert terminal["transport"] == ("cancelled" if interruption == "cancel" else "returned")
    if interruption == "exception":
        assert terminal["response"]["id"] == "receipt-1"
    for item in checkpoints.iterdir():
        assert item.stat().st_mode & 0o077 == 0
        assert b"unused-interruption-fixture" not in item.read_bytes()


def test_checkpoint_is_write_once_and_a_storage_fault_blocks_later_admission(tmp_path):
    evidence = QueueRunEvidence(tmp_path)
    evidence.write("00-01-before.json", {"original": True})
    with pytest.raises(FileExistsError):
        evidence.write("00-01-before.json", {"overwritten": True})
    with pytest.raises(OSError, match="failed earlier"):
        evidence.write("00-02-before.json", {})
    assert json.loads((evidence.path / "00-01-before.json").read_bytes()) == {"original": True}
    assert not (evidence.path / "00-02-before.json").exists()
