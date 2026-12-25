"""OpenAI and OpenAI-compatible provider adapter."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from cascade.controlplane.chaos import ChaosController
from cascade.errors import ProviderError
from cascade.providers.base import ChatResult, EmbedResult, StreamEvent
from cascade.providers.http import (
    iter_sse_response,
    parse_json_data,
    raise_for_upstream,
    resolve_api_key,
)
from cascade.providers.mock import MockProvider
from cascade.settings import ProviderConfig


class OpenAICompatProvider:
    kind = "openai_compat"

    def __init__(
        self,
        config: ProviderConfig,
        chaos: ChaosController,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = config.name
        self.kind = config.kind
        self.config = config
        self.chaos = chaos
        self._client = client
        self._owns_client = client is None
        self._fallback = MockProvider(config, chaos)

    def _api_key(self) -> str:
        return resolve_api_key(self.config.api_key_env)

    def _use_mock(self) -> bool:
        return not self._api_key() or not self.config.base_url

    async def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.config.timeout_seconds)
        return self._client

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key()}",
            "Content-Type": "application/json",
        }

    async def health(self) -> bool:
        if self._use_mock():
            return await self._fallback.health()
        try:
            client = await self._http()
            response = await client.get(
                f"{self.config.base_url.rstrip('/')}/models",
                headers=self._headers(),
            )
            return response.status_code < 500
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    def _guard_chaos(self) -> None:
        decision = self.chaos.decide(self.name)
        self._fallback._raise_for_decision(decision)

    async def chat(self, body: dict[str, Any], model: str, request_id: str) -> ChatResult:
        self._guard_chaos()
        if self._use_mock():
            result = await self._fallback.chat(body, model, request_id)
            result.provider = self.name
            return result
        started = time.perf_counter()
        payload = dict(body)
        payload["model"] = model
        payload["stream"] = False
        client = await self._http()
        try:
            response = await client.post(
                f"{self.config.base_url.rstrip('/')}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{self.name} timeout",
                provider=self.name,
                status_code=504,
                retryable=True,
                upstream_status=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"{self.name} network error: {exc}",
                provider=self.name,
                retryable=True,
            ) from exc
        raise_for_upstream(self.name, response)
        data = response.json()
        usage = data.get("usage") or {}
        latency_ms = (time.perf_counter() - started) * 1000
        return ChatResult(
            payload=data,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            provider=self.name,
            model=model,
            latency_ms=latency_ms,
            ttft_ms=latency_ms,
            raw=data,
        )

    async def stream_chat(self, body: dict[str, Any], model: str, request_id: str) -> AsyncIterator[StreamEvent]:
        self._guard_chaos()
        if self._use_mock():
            async for event in self._fallback.stream_chat(body, model, request_id):
                yield event
            return
        payload = dict(body)
        payload["model"] = model
        payload["stream"] = True
        client = await self._http()
        try:
            async with client.stream(
                "POST",
                f"{self.config.base_url.rstrip('/')}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as response:
                if not response.is_success:
                    await response.aread()
                    raise_for_upstream(self.name, response)
                async for _event, data in iter_sse_response(response):
                    if data.strip() == "[DONE]":
                        yield StreamEvent(data=None, done=True)
                        return
                    parsed = parse_json_data(data)
                    if parsed is not None:
                        yield StreamEvent(data=parsed, raw=data)
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{self.name} timeout",
                provider=self.name,
                status_code=504,
                retryable=True,
                upstream_status=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"{self.name} stream error: {exc}",
                provider=self.name,
                retryable=True,
            ) from exc
        yield StreamEvent(data=None, done=True)

    async def embed(self, body: dict[str, Any], model: str, request_id: str) -> EmbedResult:
        self._guard_chaos()
        if self._use_mock():
            result = await self._fallback.embed(body, model, request_id)
            result.provider = self.name
            return result
        started = time.perf_counter()
        payload = dict(body)
        payload["model"] = model
        client = await self._http()
        try:
            response = await client.post(
                f"{self.config.base_url.rstrip('/')}/embeddings",
                headers=self._headers(),
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"{self.name} embeddings error: {exc}",
                provider=self.name,
                retryable=True,
            ) from exc
        raise_for_upstream(self.name, response)
        data = response.json()
        usage = data.get("usage") or {}
        return EmbedResult(
            payload=data,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            provider=self.name,
            model=model,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
