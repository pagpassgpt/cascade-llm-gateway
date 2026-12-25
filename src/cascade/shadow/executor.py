"""Async shadow traffic with bounded concurrency and divergence scoring."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from cascade.cache.semantic import LocalNgramEncoder, cosine_similarity
from cascade.providers.base import ChatResult
from cascade.providers.registry import ProviderRegistry
from cascade.settings import RouteConfig, RouteTarget


def assistant_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


def lexical_similarity(left: str, right: str) -> float:
    if not left and not right:
        return 1.0
    return SequenceMatcher(a=left, b=right).ratio()


@dataclass
class ShadowComparison:
    route: str
    primary_provider: str
    shadow_provider: str
    latency_delta_ms: float
    cost_delta_usd: float
    token_delta: int
    lexical_similarity: float
    semantic_similarity: float
    ok: bool
    error: str | None = None
    request_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "route": self.route,
            "primary_provider": self.primary_provider,
            "shadow_provider": self.shadow_provider,
            "latency_delta_ms": self.latency_delta_ms,
            "cost_delta_usd": self.cost_delta_usd,
            "token_delta": self.token_delta,
            "lexical_similarity": self.lexical_similarity,
            "semantic_similarity": self.semantic_similarity,
            "ok": self.ok,
            "error": self.error,
        }


@dataclass
class ShadowStats:
    launched: int = 0
    completed: int = 0
    dropped: int = 0
    failed: int = 0
    comparisons: list[ShadowComparison] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        recent = [item.to_dict() for item in self.comparisons[-20:]]
        lexical = [item.lexical_similarity for item in self.comparisons if item.ok]
        semantic = [item.semantic_similarity for item in self.comparisons if item.ok]
        latency = [item.latency_delta_ms for item in self.comparisons if item.ok]
        return {
            "launched": self.launched,
            "completed": self.completed,
            "dropped": self.dropped,
            "failed": self.failed,
            "mean_lexical_similarity": (sum(lexical) / len(lexical)) if lexical else 0.0,
            "mean_semantic_similarity": (sum(semantic) / len(semantic)) if semantic else 0.0,
            "mean_latency_delta_ms": (sum(latency) / len(latency)) if latency else 0.0,
            "recent": recent,
        }


class ShadowExecutor:
    def __init__(
        self,
        providers: ProviderRegistry,
        *,
        max_inflight: int = 8,
        history: int = 100,
        rng: random.Random | None = None,
    ) -> None:
        self.providers = providers
        self.max_inflight = max(1, max_inflight)
        self.history = history
        self.rng = rng or random.Random()
        self._inflight = 0
        self._tasks: set[asyncio.Task[None]] = set()
        self.stats = ShadowStats()
        self.encoder = LocalNgramEncoder()
        self.on_compare: Callable[[ShadowComparison], None] | None = None

    def should_sample(self, route: RouteConfig) -> bool:
        if not route.shadow_targets or route.shadow_sample_rate <= 0:
            return False
        return self.rng.random() < min(1.0, route.shadow_sample_rate)

    def launch(
        self,
        route: RouteConfig,
        body: dict[str, Any],
        primary: ChatResult,
        request_id: str,
        cost_fn: Callable[[str, int, int], float],
    ) -> bool:
        if not route.shadow_targets or route.shadow_sample_rate <= 0:
            return False
        if self.rng.random() >= min(1.0, route.shadow_sample_rate):
            return False
        if self._inflight >= self.max_inflight:
            self.stats.dropped += 1
            return False
        self._inflight += 1
        self.stats.launched += 1
        task = asyncio.create_task(self._run(route, body, primary, request_id, cost_fn))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    async def _run(
        self,
        route: RouteConfig,
        body: dict[str, Any],
        primary: ChatResult,
        request_id: str,
        cost_fn: Callable[[str, int, int], float],
    ) -> None:
        try:
            for target in route.shadow_targets:
                await self._compare_one(route, target, body, primary, request_id, cost_fn)
        finally:
            self._inflight = max(0, self._inflight - 1)

    async def _compare_one(
        self,
        route: RouteConfig,
        target: RouteTarget,
        body: dict[str, Any],
        primary: ChatResult,
        request_id: str,
        cost_fn: Callable[[str, int, int], float],
    ) -> None:
        started = time.perf_counter()
        try:
            provider = self.providers.get(target.provider)
            shadow = await provider.chat(body, target.model, f"{request_id}_shadow")
            latency = (time.perf_counter() - started) * 1000
            primary_text = assistant_text(primary.payload)
            shadow_text = assistant_text(shadow.payload)
            primary_cost = cost_fn(route.alias, primary.prompt_tokens, primary.completion_tokens)
            shadow_cost = cost_fn(route.alias, shadow.prompt_tokens, shadow.completion_tokens)
            comparison = ShadowComparison(
                route=route.alias,
                primary_provider=primary.provider,
                shadow_provider=target.provider,
                request_id=request_id,
                latency_delta_ms=latency - primary.latency_ms,
                cost_delta_usd=shadow_cost - primary_cost,
                token_delta=(shadow.prompt_tokens + shadow.completion_tokens)
                - (primary.prompt_tokens + primary.completion_tokens),
                lexical_similarity=lexical_similarity(primary_text, shadow_text),
                semantic_similarity=cosine_similarity(
                    self.encoder.encode(primary_text),
                    self.encoder.encode(shadow_text),
                ),
                ok=True,
            )
            self.stats.completed += 1
        except Exception as exc:
            comparison = ShadowComparison(
                route=route.alias,
                primary_provider=primary.provider,
                shadow_provider=target.provider,
                request_id=request_id,
                latency_delta_ms=0.0,
                cost_delta_usd=0.0,
                token_delta=0,
                lexical_similarity=0.0,
                semantic_similarity=0.0,
                ok=False,
                error=str(exc),
            )
            self.stats.failed += 1
        self.stats.comparisons.append(comparison)
        if len(self.stats.comparisons) > self.history:
            self.stats.comparisons = self.stats.comparisons[-self.history :]
        if self.on_compare is not None:
            self.on_compare(comparison)

    async def drain(self, timeout_seconds: float = 2.0) -> None:
        if not self._tasks:
            return
        await asyncio.wait(set(self._tasks), timeout=timeout_seconds)

    async def aclose(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
