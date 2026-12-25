"""HTTP provider adapters with mocked upstreams."""

from __future__ import annotations

import json

import httpx
import pytest

from cascade.controlplane.chaos import ChaosController
from cascade.providers.anthropic import AnthropicProvider
from cascade.providers.gemini import GeminiProvider
from cascade.providers.openai_compat import OpenAICompatProvider
from cascade.settings import ProviderConfig


def _openai_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/models"):
        return httpx.Response(200, json={"data": []})
    if request.url.path.endswith("/embeddings"):
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "gpt-4o-mini",
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
        )
    body = json.loads(request.content.decode())
    if body.get("stream"):
        payload = (
            'data: {"id":"x","object":"chat.completion.chunk","choices":[{"index":0,'
            '"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=payload, headers={"content-type": "text/event-stream"})
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello from openai"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        },
    )


@pytest.fixture
def openai_client(monkeypatch: pytest.MonkeyPatch) -> httpx.AsyncClient:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    transport = httpx.MockTransport(_openai_handler)
    return httpx.AsyncClient(transport=transport, base_url="https://api.openai.com/v1")


async def test_openai_chat_stream_embed(openai_client: httpx.AsyncClient) -> None:
    config = ProviderConfig(
        name="openai",
        kind="openai",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
    )
    provider = OpenAICompatProvider(config, ChaosController(), openai_client)
    result = await provider.chat({"messages": [{"role": "user", "content": "hi"}]}, "gpt-4o-mini", "req")
    assert result.payload["choices"][0]["message"]["content"] == "hello from openai"
    chunks = []
    async for event in provider.stream_chat({"messages": []}, "gpt-4o-mini", "req"):
        chunks.append(event)
    assert any(event.done for event in chunks)
    embed = await provider.embed({"input": "hi"}, "text-embedding-3-small", "req")
    assert embed.prompt_tokens == 2
    assert await provider.health() is True
    await openai_client.aclose()


async def test_anthropic_translation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if body.get("stream"):
            events = [
                ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 2}}}),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Yo"}},
                ),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 1},
                    },
                ),
                ("message_stop", {"type": "message_stop"}),
            ]
            text = "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events)
            return httpx.Response(200, text=text)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "anthropic says hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 5, "output_tokens": 3},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider(
        ProviderConfig(
            name="anthropic",
            kind="anthropic",
            base_url="https://api.anthropic.com",
            api_key_env="ANTHROPIC_API_KEY",
        ),
        ChaosController(),
        client,
    )
    result = await provider.chat(
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        "claude-3-5-haiku-latest",
        "req_a",
    )
    assert result.payload["choices"][0]["message"]["content"] == "anthropic says hi"
    texts = []
    async for event in provider.stream_chat(
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        "claude-3-5-haiku-latest",
        "req_a",
    ):
        if event.data:
            texts.append(event.data)
    assert any((chunk.get("choices") or [{}])[0].get("delta", {}).get("content") == "Yo" for chunk in texts)
    await client.aclose()


async def test_gemini_translation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")

    def handler(request: httpx.Request) -> httpx.Response:
        if "streamGenerateContent" in str(request.url):
            text = (
                'data: {"candidates":[{"content":{"parts":[{"text":"G"}]}}]}\n\n'
                'data: {"candidates":[{"content":{"parts":[{"text":"!"}]},"finishReason":"STOP"}]}\n\n'
            )
            return httpx.Response(200, text=text)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "gemini hi"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 2},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = GeminiProvider(
        ProviderConfig(
            name="gemini",
            kind="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            api_key_env="GEMINI_API_KEY",
        ),
        ChaosController(),
        client,
    )
    result = await provider.chat({"messages": [{"role": "user", "content": "hi"}]}, "gemini-2.0-flash", "req_g")
    assert "gemini hi" in result.payload["choices"][0]["message"]["content"]
    pieces = []
    async for event in provider.stream_chat(
        {"messages": [{"role": "user", "content": "hi"}]}, "gemini-2.0-flash", "req_g"
    ):
        pieces.append(event)
    assert pieces
    await client.aclose()


async def test_openai_upstream_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        ProviderConfig(
            name="openai",
            kind="openai",
            base_url="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
        ),
        ChaosController(),
        client,
    )
    with pytest.raises(Exception):
        await provider.chat({"messages": []}, "gpt-4o-mini", "req")
    await client.aclose()
