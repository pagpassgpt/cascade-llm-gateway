"""Translate between OpenAI chat format and Anthropic / Gemini payloads."""

from __future__ import annotations

import json
import time
from typing import Any

from cascade.budget.tokens import message_text
from cascade.ids import new_id


def openai_tools_to_anthropic(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    converted: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function", tool)
        converted.append(
            {
                "name": function.get("name"),
                "description": function.get("description", ""),
                "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return converted


def openai_tools_to_gemini(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function", tool)
        declarations.append(
            {
                "name": function.get("name"),
                "description": function.get("description", ""),
                "parameters": function.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return [{"functionDeclarations": declarations}]


def _assistant_tool_calls_to_anthropic(message: dict[str, Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    text = message_text(message.get("content"))
    if text:
        blocks.append({"type": "text", "text": text})
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        arguments = function.get("arguments", "{}")
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments) if arguments else {}
            except json.JSONDecodeError:
                parsed = {"_raw": arguments}
        else:
            parsed = arguments
        blocks.append(
            {
                "type": "tool_use",
                "id": call.get("id") or new_id("tool"),
                "name": function.get("name"),
                "input": parsed,
            }
        )
    return blocks or [{"type": "text", "text": ""}]


def openai_to_anthropic(body: dict[str, Any], model: str) -> dict[str, Any]:
    system_parts: list[str] = []
    messages: list[dict[str, Any]] = []
    pending_tool_results: list[dict[str, Any]] = []

    def flush_tool_results() -> None:
        nonlocal pending_tool_results
        if pending_tool_results:
            messages.append({"role": "user", "content": pending_tool_results})
            pending_tool_results = []

    for raw in body.get("messages", []):
        message = raw if isinstance(raw, dict) else raw.model_dump()
        role = message.get("role")
        if role == "system":
            system_parts.append(message_text(message.get("content")))
            continue
        if role == "tool":
            pending_tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id"),
                    "content": message_text(message.get("content")),
                }
            )
            continue
        flush_tool_results()
        if role == "assistant" and message.get("tool_calls"):
            messages.append({"role": "assistant", "content": _assistant_tool_calls_to_anthropic(message)})
        elif role == "assistant":
            messages.append({"role": "assistant", "content": message_text(message.get("content"))})
        else:
            messages.append({"role": "user", "content": message_text(message.get("content"))})
    flush_tool_results()

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(body.get("max_tokens") or body.get("max_completion_tokens") or 256),
        "stream": bool(body.get("stream", False)),
    }
    if system_parts:
        payload["system"] = "\n\n".join(part for part in system_parts if part)
    if body.get("temperature") is not None:
        payload["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        payload["top_p"] = body["top_p"]
    if body.get("stop") is not None:
        stop = body["stop"]
        payload["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    tools = openai_tools_to_anthropic(body.get("tools"))
    if tools:
        payload["tools"] = tools
    return payload


def anthropic_to_openai(response: dict[str, Any], *, model: str, request_id: str) -> dict[str, Any]:
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in response.get("content") or []:
        if block.get("type") == "text":
            text_parts.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id"),
                    "type": "function",
                    "function": {
                        "name": block.get("name"),
                        "arguments": json.dumps(block.get("input") or {}),
                    },
                }
            )
    finish = response.get("stop_reason") or "stop"
    finish_map = {
        "end_turn": "stop",
        "max_tokens": "length",
        "stop_sequence": "stop",
        "tool_use": "tool_calls",
    }
    usage = response.get("usage") or {}
    prompt_tokens = int(usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or 0)
    message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
        if not message["content"]:
            message["content"] = None
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_map.get(finish, finish),
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class AnthropicStreamTranslator:
    """Convert Anthropic SSE events into OpenAI chat.completion.chunk objects."""

    def __init__(self, *, model: str, request_id: str) -> None:
        self.model = model
        self.request_id = request_id
        self.created = int(time.time())
        self.sent_role = False
        self.tool_index = -1
        self.current_tool: dict[str, Any] | None = None
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.finish_reason: str | None = None

    def _chunk(self, delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": self.request_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish,
                    "logprobs": None,
                }
            ],
        }

    def translate_event(self, event_name: str | None, data: dict[str, Any]) -> list[dict[str, Any]]:
        kind = data.get("type") or event_name
        out: list[dict[str, Any]] = []
        if kind == "message_start":
            usage = (data.get("message") or {}).get("usage") or {}
            self.prompt_tokens = int(usage.get("input_tokens") or 0)
            if not self.sent_role:
                out.append(self._chunk({"role": "assistant", "content": ""}))
                self.sent_role = True
        elif kind == "content_block_start":
            block = data.get("content_block") or {}
            if block.get("type") == "tool_use":
                self.tool_index += 1
                self.current_tool = {
                    "id": block.get("id"),
                    "name": block.get("name"),
                    "arguments": "",
                }
                out.append(
                    self._chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": self.tool_index,
                                    "id": block.get("id"),
                                    "type": "function",
                                    "function": {"name": block.get("name"), "arguments": ""},
                                }
                            ]
                        }
                    )
                )
        elif kind == "content_block_delta":
            delta = data.get("delta") or {}
            if delta.get("type") == "text_delta":
                text = delta.get("text", "")
                self.completion_tokens += max(1, (len(text) + 3) // 4) if text else 0
                out.append(self._chunk({"content": text}))
            elif delta.get("type") == "input_json_delta":
                partial = delta.get("partial_json", "")
                if self.current_tool is not None:
                    self.current_tool["arguments"] += partial
                out.append(
                    self._chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": max(0, self.tool_index),
                                    "function": {"arguments": partial},
                                }
                            ]
                        }
                    )
                )
        elif kind == "message_delta":
            delta = data.get("delta") or {}
            usage = data.get("usage") or {}
            if usage.get("output_tokens") is not None:
                self.completion_tokens = int(usage["output_tokens"])
            reason = delta.get("stop_reason")
            finish_map = {
                "end_turn": "stop",
                "max_tokens": "length",
                "stop_sequence": "stop",
                "tool_use": "tool_calls",
            }
            if reason:
                self.finish_reason = finish_map.get(reason, reason)
        elif kind == "message_stop":
            out.append(self._chunk({}, self.finish_reason or "stop"))
        return out


def openai_to_gemini(body: dict[str, Any]) -> dict[str, Any]:
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    for raw in body.get("messages", []):
        message = raw if isinstance(raw, dict) else raw.model_dump()
        role = message.get("role")
        if role == "system":
            system_parts.append(message_text(message.get("content")))
            continue
        if role == "tool":
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": message.get("name") or "tool",
                                "response": {"content": message_text(message.get("content"))},
                            }
                        }
                    ],
                }
            )
            continue
        gemini_role = "model" if role == "assistant" else "user"
        parts: list[dict[str, Any]] = []
        text = message_text(message.get("content"))
        if text:
            parts.append({"text": text})
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            arguments = function.get("arguments", "{}")
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments) if arguments else {}
                except json.JSONDecodeError:
                    parsed = {"_raw": arguments}
            else:
                parsed = arguments
            parts.append({"functionCall": {"name": function.get("name"), "args": parsed}})
        if not parts:
            parts.append({"text": ""})
        contents.append({"role": gemini_role, "parts": parts})

    generation: dict[str, Any] = {}
    if body.get("temperature") is not None:
        generation["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        generation["topP"] = body["top_p"]
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
    if max_tokens is not None:
        generation["maxOutputTokens"] = int(max_tokens)
    if body.get("stop") is not None:
        stop = body["stop"]
        generation["stopSequences"] = [stop] if isinstance(stop, str) else list(stop)

    payload: dict[str, Any] = {"contents": contents}
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
    if generation:
        payload["generationConfig"] = generation
    tools = openai_tools_to_gemini(body.get("tools"))
    if tools:
        payload["tools"] = tools
    return payload


def gemini_to_openai(response: dict[str, Any], *, model: str, request_id: str) -> dict[str, Any]:
    candidates = response.get("candidates") or [{}]
    candidate = candidates[0] if candidates else {}
    content = candidate.get("content") or {}
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for part in content.get("parts") or []:
        if "text" in part:
            text_parts.append(part.get("text") or "")
        if "functionCall" in part:
            call = part["functionCall"]
            tool_calls.append(
                {
                    "id": new_id("call"),
                    "type": "function",
                    "function": {
                        "name": call.get("name"),
                        "arguments": json.dumps(call.get("args") or {}),
                    },
                }
            )
    finish = candidate.get("finishReason") or "STOP"
    finish_map = {
        "STOP": "stop",
        "MAX_TOKENS": "length",
        "SAFETY": "content_filter",
        "RECITATION": "content_filter",
    }
    usage_meta = response.get("usageMetadata") or {}
    prompt_tokens = int(usage_meta.get("promptTokenCount") or 0)
    completion_tokens = int(usage_meta.get("candidatesTokenCount") or 0)
    message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else finish_map.get(finish, "stop"),
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def gemini_chunk_to_openai(
    chunk: dict[str, Any], *, model: str, request_id: str, created: int, first: bool
) -> list[dict[str, Any]]:
    candidates = chunk.get("candidates") or []
    out: list[dict[str, Any]] = []
    if first:
        out.append(
            {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            }
        )
    if not candidates:
        return out
    candidate = candidates[0]
    parts = ((candidate.get("content") or {}).get("parts")) or []
    text = "".join(part.get("text", "") for part in parts if "text" in part)
    tool_calls = []
    for index, part in enumerate(parts):
        if "functionCall" in part:
            call = part["functionCall"]
            tool_calls.append(
                {
                    "index": index,
                    "id": new_id("call"),
                    "type": "function",
                    "function": {
                        "name": call.get("name"),
                        "arguments": json.dumps(call.get("args") or {}),
                    },
                }
            )
    delta: dict[str, Any] = {}
    if text:
        delta["content"] = text
    if tool_calls:
        delta["tool_calls"] = tool_calls
    finish = candidate.get("finishReason")
    finish_map = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter"}
    if delta or finish:
        out.append(
            {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": finish_map.get(finish, finish) if finish else None,
                    }
                ],
            }
        )
    return out
