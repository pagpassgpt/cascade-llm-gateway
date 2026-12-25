"""Shared HTTP helpers for upstream providers."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from cascade.errors import ProviderError
from cascade.resilience.classify import classify_status, is_retryable
from cascade.streaming.sse import SSEDecoder


def resolve_api_key(env_name: str) -> str:
    if not env_name:
        return ""
    return os.environ.get(env_name, "")


def raise_for_upstream(provider: str, response: httpx.Response) -> None:
    if response.is_success:
        return
    kind = classify_status(response.status_code)
    message = response.text[:500] if response.text else f"upstream HTTP {response.status_code}"
    raise ProviderError(
        f"{provider}: {message}",
        provider=provider,
        status_code=502 if response.status_code >= 500 else response.status_code,
        retryable=is_retryable(kind),
        upstream_status=response.status_code,
    )


async def iter_sse_response(response: httpx.Response) -> AsyncIterator[tuple[str | None, str]]:
    decoder = SSEDecoder()
    async for chunk in response.aiter_text():
        for event in decoder.feed(chunk):
            yield event.event, event.data
    for event in decoder.flush():
        yield event.event, event.data


def parse_json_data(data: str) -> dict[str, Any] | None:
    if not data or data.strip() == "[DONE]":
        return None
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict):
        return parsed
    return None
