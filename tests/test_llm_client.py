import asyncio
import json
from types import SimpleNamespace

import pytest

from core.llm_client import LLMConfig, LLMClient, load_llm_config


@pytest.mark.parametrize("stream", [False, True])
def test_http_clients_honor_proxy_environment_without_disabling_tls(monkeypatch, stream):
    async def chunks():
        yield b'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'

    class Response:
        status = 200
        content = SimpleNamespace(iter_any=chunks)

        async def json(self, **kwargs):
            return {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            pass

    class Session:
        def __init__(self, **kwargs):
            assert kwargs["trust_env"] is True
            assert "connector" not in kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            pass

        def post(self, _url, **kwargs):
            assert "ssl" not in kwargs
            return Response()

    monkeypatch.setattr("core.llm_client.aiohttp.ClientSession", Session)
    client = LLMClient(LLMConfig("openai", "fixture", "key", auto_continue=False))
    if stream:
        answer = asyncio.run(client.complete_stream("question"))
    else:
        answer = asyncio.run(client.complete("question"))
    assert answer == "answer"


def test_load_llm_config_prefers_scoped_and_provider_base(monkeypatch):
    monkeypatch.delenv("RIGHT_BRAIN_API_KEY", raising=False)
    monkeypatch.setenv("RIGHT_BRAIN_PROVIDER", "mistral")
    monkeypatch.setenv("RIGHT_BRAIN_MODEL", "mistral-large")
    monkeypatch.setenv("MISTRAL_API_KEY", "abc")
    monkeypatch.setenv("MISTRAL_API_BASE", "https://example.mistral.ai/v1")
    cfg = load_llm_config("RIGHT_BRAIN")
    assert cfg is not None
    assert cfg.provider == "mistral"
    assert cfg.model == "mistral-large"
    key_matches_fixture = cfg.api_key == "abc"
    assert key_matches_fixture, "Expected the fixture provider key"
    assert cfg.api_base == "https://example.mistral.ai/v1"


def test_load_llm_config_supports_shared_env(monkeypatch):
    monkeypatch.delenv("RIGHT_BRAIN_PROVIDER", raising=False)
    monkeypatch.delenv("RIGHT_BRAIN_MODEL", raising=False)
    monkeypatch.delenv("RIGHT_BRAIN_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL_ID", "claude-3-haiku-20240307")
    monkeypatch.setenv("LLM_API_KEY", "shared-key")
    cfg = load_llm_config("RIGHT_BRAIN")
    assert cfg is not None
    assert cfg.provider == "anthropic"
    key_matches_fixture = cfg.api_key == "shared-key"
    assert key_matches_fixture, "Expected the fixture shared key"


def test_default_bases_cover_supported_providers():
    providers = {
        "openai": "https://api.openai.com/v1",
        "mistral": "https://api.mistral.ai/v1",
        "xai": "https://api.x.ai/v1",
        "anthropic": "https://api.anthropic.com",
        "google": "https://generativelanguage.googleapis.com/v1beta",
        "huggingface": "https://api-inference.huggingface.co/models",
    }
    for provider, expected_base in providers.items():
        cfg = LLMConfig(provider=provider, model="dummy", api_key="key")
        client = LLMClient(cfg)
        assert client._default_base() == expected_base


def test_openai_style_auto_continue_on_length(monkeypatch):
    cfg = LLMConfig(
        provider="openai",
        model="dummy",
        api_key="key",
        max_output_tokens=5,
        auto_continue=True,
        max_continuations=2,
    )
    client = LLMClient(cfg)
    calls = []

    async def fake_post_json(url, payload, headers):
        calls.append(payload)
        if len(calls) == 1:
            return {
                "choices": [
                    {
                        "message": {"content": "Hello"},
                        "finish_reason": "length",
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {"content": " world"},
                    "finish_reason": "stop",
                }
            ]
        }

    monkeypatch.setattr(client, "_post_json", fake_post_json)

    out = asyncio.run(client.complete("prompt", system="sys", temperature=0.2))
    assert out == "Hello world"
    assert len(calls) == 2
    assert any(msg.get("role") == "assistant" for msg in calls[1].get("messages", []))


def test_openai_style_auto_continue_can_be_disabled(monkeypatch):
    cfg = LLMConfig(
        provider="openai",
        model="dummy",
        api_key="key",
        max_output_tokens=5,
        auto_continue=False,
        max_continuations=2,
    )
    client = LLMClient(cfg)
    calls = []

    async def fake_post_json(url, payload, headers):
        calls.append(payload)
        return {
            "choices": [
                {
                    "message": {"content": "Hello"},
                    "finish_reason": "length",
                }
            ]
        }

    monkeypatch.setattr(client, "_post_json", fake_post_json)

    out = asyncio.run(client.complete("prompt", system="sys", temperature=0.2))
    assert out == "Hello"
    assert len(calls) == 1


def test_openai_luna_uses_reasoning_compatible_payload_for_complete_and_stream(monkeypatch):
    client = LLMClient(
        LLMConfig(provider="openai", model="gpt-6-luna", api_key="key", max_output_tokens=256)
    )
    calls = []

    async def fake_post_json(url, payload, headers):
        calls.append(payload)
        return {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(client, "_post_json", fake_post_json)
    assert asyncio.run(client.complete("prompt", temperature=0.7)) == "OK"
    assert calls[0]["max_completion_tokens"] == 256
    assert "max_tokens" not in calls[0]
    assert "temperature" not in calls[0]

    stream_payload = client._openai_style_payload(
        [{"role": "user", "content": "prompt"}],
        temperature=0.7,
        max_output_tokens=128,
        stream=True,
    )
    assert stream_payload["stream"] is True
    assert stream_payload["max_completion_tokens"] == 128
    assert "max_tokens" not in stream_payload
    assert "temperature" not in stream_payload


def test_openai_style_legacy_payload_keeps_temperature_and_max_tokens():
    for provider, model in (("openai", "gpt-4o-mini"), ("mistral", "gpt-6-luna")):
        client = LLMClient(LLMConfig(provider=provider, model=model, api_key="key"))
        payload = client._openai_style_payload(
            [{"role": "user", "content": "prompt"}],
            temperature=0.2,
            max_output_tokens=99,
        )
        assert payload["temperature"] == 0.2
        assert payload["max_tokens"] == 99
        assert "max_completion_tokens" not in payload


def test_iter_sse_data_handles_chunk_boundaries():
    async def fake_chunks():
        yield b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n"
        yield b"\n"
        yield b"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n"
        yield b"data: [DONE]\n\n"

    async def collect():
        out = []
        async for item in LLMClient._iter_sse_data(fake_chunks()):
            out.append(item)
        return out

    items = asyncio.run(collect())
    assert items[:2] == [
        "{\"choices\":[{\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}",
        "{\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}",
    ]
    assert items[-1] == "[DONE]"


def test_openai_style_consume_stream_calls_callback():
    cfg = LLMConfig(provider="openai", model="dummy", api_key="key")
    client = LLMClient(cfg)
    deltas = []

    async def fake_data():
        yield "{\"choices\":[{\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}"
        yield "{\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}"
        yield "[DONE]"

    def on_delta(text: str):
        deltas.append(text)

    full, finish = asyncio.run(client._consume_openai_style_stream(fake_data(), on_delta=on_delta))
    assert full == "Hello"
    assert finish == "stop"
    assert deltas == ["Hel", "lo"]


def test_openai_style_complete_stream_auto_continue(monkeypatch):
    cfg = LLMConfig(
        provider="openai",
        model="dummy",
        api_key="key",
        max_output_tokens=5,
        auto_continue=True,
        max_continuations=2,
    )
    client = LLMClient(cfg)
    calls = []
    streamed = []

    async def fake_stream_call(messages, *, temperature, on_delta):
        calls.append(messages)
        if len(calls) == 1:
            if on_delta:
                on_delta("Hello")
            return "Hello", "length"
        if on_delta:
            on_delta(" world")
        return " world", "stop"

    monkeypatch.setattr(client, "_openai_style_stream_call", fake_stream_call)

    out = asyncio.run(client.complete_stream("prompt", system="sys", temperature=0.2, on_delta=streamed.append))
    assert out == "Hello world"
    assert streamed == ["Hello", " world"]
    assert len(calls) == 2
    assert any(msg.get("role") == "assistant" for msg in calls[1])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reason", [None, "length", "max_tokens", "content_filter", "tool_calls", "unknown", "stop"])
@pytest.mark.parametrize("auto_continue,max_continuations", [(False, 2), (True, 0)])
def test_terminal_completion_requirement_is_opt_in(monkeypatch, stream, reason, auto_continue, max_continuations):
    client = LLMClient(LLMConfig("openai", "fake", "NOT_A_KEY",
                               auto_continue=auto_continue, max_continuations=max_continuations))
    calls = []

    async def post_json(*args, **kwargs):
        calls.append("json")
        return {"choices": [{"message": {"content": "partial"}, "finish_reason": reason}]}

    async def stream_call(messages, *, on_delta, **kwargs):
        calls.append("stream")

        async def events():
            yield json.dumps({"choices": [{"delta": {"content": "partial"}, "finish_reason": reason}]})
            # EOF without [DONE] must not imply a successful finish reason.

        return await client._consume_openai_style_stream(events(), on_delta=on_delta)

    monkeypatch.setattr(client, "_post_json", post_json)
    monkeypatch.setattr(client, "_openai_style_stream_call", stream_call)
    complete = client.complete_stream if stream else client.complete
    assert asyncio.run(complete("question")) == "partial"
    if reason == "stop":
        assert asyncio.run(complete("question", require_complete=True)) == "partial"
    else:
        with pytest.raises(RuntimeError, match="terminal completion"):
            asyncio.run(complete("question", require_complete=True))
    assert len(calls) == 2


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("provider,reason,complete", [
    ("mistral", "stop", True), ("mistral", "length", False),
    ("xai", "stop", True), ("xai", None, False),
    ("anthropic", "end_turn", True), ("anthropic", "stop_sequence", True),
    ("anthropic", "max_tokens", False), ("anthropic", "tool_use", False), ("anthropic", None, False),
    ("google", "STOP", True), ("google", "MAX_TOKENS", False), ("google", "SAFETY", False), ("google", None, False),
    ("huggingface", "eos_token", True), ("huggingface", "stop_sequence", True),
    ("huggingface", "length", False), ("huggingface", None, False),
])
def test_provider_terminal_status_is_checked(monkeypatch, stream, provider, reason, complete):
    client = LLMClient(LLMConfig(provider, "fake", "NOT_A_KEY", auto_continue=False))
    requests = []

    async def post_json(url, payload, headers):
        requests.append(payload)
        if provider == "anthropic":
            return {"content": [{"type": "text", "text": "answer"}], "stop_reason": reason}
        if provider == "google":
            return {"candidates": [{"content": {"parts": [{"text": "answer"}]}, "finishReason": reason}]}
        if provider == "huggingface":
            return [{"generated_text": "answer", "details": {"finish_reason": reason}}]
        return {"choices": [{"message": {"content": "answer"}, "finish_reason": reason}]}

    async def stream_call(messages, **kwargs):
        return "answer", reason

    monkeypatch.setattr(client, "_post_json", post_json)
    monkeypatch.setattr(client, "_openai_style_stream_call", stream_call)
    method = client.complete_stream if stream else client.complete
    assert asyncio.run(method("question")) == "answer"
    if complete:
        assert asyncio.run(method("question", require_complete=True)) == "answer"
    else:
        with pytest.raises(RuntimeError, match="terminal completion"):
            asyncio.run(method("question", require_complete=True))
    if provider == "huggingface":
        assert "details" not in requests[0]["parameters"]
        assert requests[1]["parameters"]["details"] is True


@pytest.mark.parametrize("provider,response", [
    ("openai", {"choices": []}),
    ("openai", {"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}),
    ("anthropic", {"content": [], "stop_reason": "end_turn"}),
    ("google", {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]}),
    ("huggingface", {"generated_text": None, "details": {"finish_reason": "eos_token"}}),
    ("huggingface", {"generated_text": "answer"}),
    ("huggingface", {"generated_text": "answer", "details": {"finish_reason": "length"}}),
])
def test_source_completion_rejects_empty_or_unconfirmed_responses(monkeypatch, provider, response):
    client = LLMClient(LLMConfig(provider, "fake", "NOT_A_KEY"))

    async def post_json(*args, **kwargs):
        return response

    monkeypatch.setattr(client, "_post_json", post_json)
    with pytest.raises(RuntimeError, match="terminal completion"):
        asyncio.run(client.complete("question", require_complete=True))
