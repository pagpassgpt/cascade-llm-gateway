"""Cheap token estimators used for pre-flight TPM and budget reservation."""

from __future__ import annotations

import json
from typing import Any


def message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(json.dumps(item, separators=(",", ":")))
        return "".join(parts)
    return str(content)


def estimate_tokens_from_text(text: str) -> int:
    if not text:
        return 0
    # GPT-style heuristic: ~4 characters per token, minimum 1 for non-empty text.
    return max(1, (len(text) + 3) // 4)


def estimate_prompt_tokens(messages: list[Any]) -> int:
    total = 2  # reply priming
    for message in messages:
        total += 4  # role / framing overhead
        if isinstance(message, dict):
            total += estimate_tokens_from_text(message_text(message.get("content")))
            if message.get("name"):
                total += 1
            if message.get("tool_calls"):
                total += estimate_tokens_from_text(json.dumps(message["tool_calls"]))
        else:
            content = getattr(message, "content", None)
            total += estimate_tokens_from_text(message_text(content))
            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                total += estimate_tokens_from_text(json.dumps(tool_calls))
    return max(1, total)


def estimate_request_tokens(messages: list[Any], max_tokens: int) -> int:
    return estimate_prompt_tokens(messages) + max(1, max_tokens)


def estimate_embedding_tokens(inputs: list[str]) -> int:
    return max(1, sum(estimate_tokens_from_text(item) for item in inputs))
