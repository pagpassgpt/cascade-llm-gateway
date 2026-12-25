"""Provider protocol and shared result types."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class StreamEvent:
    data: dict[str, Any] | None
    done: bool = False
    raw: str | None = None


@dataclass
class ChatResult:
    payload: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    provider: str
    model: str
    latency_ms: float
    ttft_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbedResult:
    payload: dict[str, Any]
    prompt_tokens: int
    provider: str
    model: str
    latency_ms: float


class Provider(Protocol):
    name: str
    kind: str

    async def chat(self, body: dict[str, Any], model: str, request_id: str) -> ChatResult: ...

    def stream_chat(self, body: dict[str, Any], model: str, request_id: str) -> AsyncIterator[StreamEvent]: ...

    async def embed(self, body: dict[str, Any], model: str, request_id: str) -> EmbedResult: ...

    async def health(self) -> bool: ...

    async def aclose(self) -> None: ...
