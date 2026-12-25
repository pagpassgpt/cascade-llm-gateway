"""Lightweight response-quality heuristics for bandit reward."""

from __future__ import annotations

import json
import re
from typing import Any

REFUSAL_RE = re.compile(
    r"\b(?:i can't|i cannot|i'm unable|as an ai|i am unable|cannot help with|refuse to)\b",
    re.I,
)


def assistant_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    tool_calls = message.get("tool_calls")
    if tool_calls:
        return json.dumps(tool_calls, separators=(",", ":"))
    return ""


def finish_reason(payload: dict[str, Any]) -> str | None:
    choices = payload.get("choices") or []
    if not choices:
        return None
    reason = choices[0].get("finish_reason")
    return str(reason) if reason is not None else None


def score_response(
    body: dict[str, Any],
    payload: dict[str, Any],
    *,
    shadow_similarity: float | None = None,
    enabled: bool = True,
    truncation_penalty: float = 0.35,
    refusal_penalty: float = 0.45,
    shadow_blend: float = 0.4,
) -> float:
    """Return a quality score in [0, 1] from cheap, deterministic checks."""
    if not enabled:
        return 1.0
    text = assistant_text(payload).strip()
    score = 1.0
    if not text:
        return 0.0
    if finish_reason(payload) == "length":
        score -= truncation_penalty
    if REFUSAL_RE.search(text):
        score -= refusal_penalty
    response_format = body.get("response_format") or {}
    wants_json = isinstance(response_format, dict) and response_format.get("type") == "json_object"
    if wants_json:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return 0.0
        if not isinstance(parsed, dict):
            score -= 0.4
    if shadow_similarity is not None:
        blend = min(1.0, max(0.0, shadow_blend))
        score = (1.0 - blend) * score + blend * max(0.0, min(1.0, shadow_similarity))
    return max(0.0, min(1.0, score))
