"""Anthropic Messages API adapter with OpenAI translation."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from cascade.controlplane.chaos import ChaosController
from cascade.errors import ProviderError
from cascade.providers.base import ChatResult, EmbedResult, StreamEvent
from cascade.providers.http import iter_sse_response, parse_json_data, raise_for_upstream, resolve_api_key
from cascade.providers.mock import MockProvider
from cascade.providers.translate import AnthropicStreamTranslator, anthropic_to_openai, openai_to_anthropic
from cascade.settings import ProviderConfig


class AnthropicProvider:
    kind = "anthropic"

    def __init__(
        self,
        config: ProviderConfig,
        chaos: ChaosController,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = config.name
        self.config = config
        self.chaos = chaos
        self._client = client
        self._owns_client = client is None
        self._fallback = MockProvider(config, chaos)

    def _api_key(self) -> str:
        return resolve_api_key(self.config.api_key_env)

    def _use_mock(self) -> bool:
        return not self._api_key()

    async def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.config.timeout_seconds)
        return self._client

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key(),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    async def health(self) -> bool:
        if self._use_mock():
            return await self._fallback.health()
        return True

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    def _guard_chaos(self) -> None:
        self._fallback._raise_for_decision(self.chaos.decide(self.name))

    async def chat(self, body: dict[str, Any], model: str, request_id: str) -> ChatResult:
        self._guard_chaos()
        if self._use_mock():
            result = await self._fallback.chat(body, model, request_id)
            result.provider = self.name
            return result
        started = time.perf_counter()
        payload = openai_to_anthropic(body, model)
        payload["stream"] = False
        client = await self._http()
        try:
            response = await client.post(
                f"{self.config.base_url.rstrip('/')}/v1/messages",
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
            raise ProviderError(f"{self.name} network error: {exc}", provider=self.name, retryable=True) from exc
        raise_for_upstream(self.name, response)
        raw = response.json()
        translated = anthropic_to_openai(raw, model=model, request_id=request_id)
        usage = translated["usage"]
        latency_ms = (time.perf_counter() - started) * 1000
        return ChatResult(
            payload=translated,
            prompt_tokens=int(usage["prompt_tokens"]),
            completion_tokens=int(usage["completion_tokens"]),
            provider=self.name,
            model=model,
            latency_ms=latency_ms,
            ttft_ms=latency_ms,
            raw=raw,
        )

    async def stream_chat(self, body: dict[str, Any], model: str, request_id: str) -> AsyncIterator[StreamEvent]:
        self._guard_chaos()
        if self._use_mock():
            async for event in self._fallback.stream_chat(body, model, request_id):
                yield event
            return
        payload = openai_to_anthropic(body, model)
        payload["stream"] = True
        translator = AnthropicStreamTranslator(model=model, request_id=request_id)
        client = await self._http()
        try:
            async with client.stream(
                "POST",
                f"{self.config.base_url.rstrip('/')}/v1/messages",
                headers=self._headers(),
                json=payload,
            ) as response:
                if not response.is_success:
                    await response.aread()
                    raise_for_upstream(self.name, response)
                async for event_name, data in iter_sse_response(response):
                    if data.strip() == "[DONE]":
                        break
                    parsed = parse_json_data(data)
                    if parsed is None:
                        continue
                    for chunk in translator.translate_event(event_name, parsed):
                        yield StreamEvent(data=chunk, raw=json.dumps(chunk))
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.name} stream error: {exc}", provider=self.name, retryable=True) from exc
        yield StreamEvent(data=None, done=True)

    async def embed(self, body: dict[str, Any], model: str, request_id: str) -> EmbedResult:
        # Anthropic has no public embeddings API; serve deterministic mock vectors
        # so the unified /v1/embeddings surface stays available.
        result = await self._fallback.embed(body, model, request_id)
        result.provider = self.name
        return result
