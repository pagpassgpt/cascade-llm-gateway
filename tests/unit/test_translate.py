"""Provider translation tests."""

from __future__ import annotations

from cascade.providers.translate import (
    AnthropicStreamTranslator,
    anthropic_to_openai,
    gemini_chunk_to_openai,
    gemini_to_openai,
    openai_to_anthropic,
    openai_to_gemini,
)


def test_openai_to_anthropic_system_and_tools() -> None:
    body = {
        "model": "alias",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"q":"sf"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "lookup",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                },
            }
        ],
        "max_tokens": 32,
        "temperature": 0,
    }
    payload = openai_to_anthropic(body, "claude-3-5-haiku-latest")
    assert payload["system"] == "be brief"
    assert payload["model"] == "claude-3-5-haiku-latest"
    assert payload["tools"][0]["name"] == "lookup"
    assert payload["messages"][1]["content"][0]["type"] == "tool_use"
    assert payload["messages"][2]["content"][0]["type"] == "tool_result"


def test_anthropic_to_openai_tool_use() -> None:
    raw = {
        "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "sf"}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }
    out = anthropic_to_openai(raw, model="claude", request_id="req_1")
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    assert out["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup"
    assert out["usage"]["total_tokens"] == 18


def test_anthropic_stream_translator() -> None:
    translator = AnthropicStreamTranslator(model="claude", request_id="req_s")
    chunks = []
    chunks += translator.translate_event(
        "message_start",
        {"type": "message_start", "message": {"usage": {"input_tokens": 4}}},
    )
    chunks += translator.translate_event(
        "content_block_delta",
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}},
    )
    chunks += translator.translate_event(
        "message_delta",
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
    )
    chunks += translator.translate_event("message_stop", {"type": "message_stop"})
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[1]["choices"][0]["delta"]["content"] == "Hi"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_gemini_roundtrip_shapes() -> None:
    body = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
        ],
        "temperature": 0.2,
        "max_tokens": 16,
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
    }
    payload = openai_to_gemini(body)
    assert payload["systemInstruction"]["parts"][0]["text"] == "sys"
    assert payload["contents"][0]["role"] == "user"
    assert payload["tools"][0]["functionDeclarations"][0]["name"] == "lookup"
    raw = {
        "candidates": [
            {
                "content": {"parts": [{"text": "hey"}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1},
    }
    out = gemini_to_openai(raw, model="gemini", request_id="req_g")
    assert out["choices"][0]["message"]["content"] == "hey"
    stream = gemini_chunk_to_openai(raw, model="gemini", request_id="req_g", created=1, first=True)
    assert stream[0]["choices"][0]["delta"]["role"] == "assistant"
    assert any(item["choices"][0]["delta"].get("content") == "hey" for item in stream)
