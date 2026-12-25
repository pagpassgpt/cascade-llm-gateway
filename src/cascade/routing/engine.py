"""Failover engine with circuit breaking, bandit ordering, hedging, and mid-stream recovery."""

from __future__ import annotations

import copy
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from cascade.budget.tokens import estimate_prompt_tokens
from cascade.errors import AllProvidersFailedError
from cascade.observability.metrics import Metrics
from cascade.observability.tracing import set_span_attributes, span
from cascade.providers.base import ChatResult, EmbedResult, StreamEvent
from cascade.providers.registry import ProviderRegistry
from cascade.resilience.circuit_breaker import CircuitRegistry
from cascade.resilience.classify import classify_exception, should_failover, trips_circuit
from cascade.routing.bandit import BanditRouter
from cascade.routing.context import compact_messages, context_limit_for, prompt_budget
from cascade.routing.feedback import FeedbackLedger, FeedbackRecord
from cascade.routing.hedging import hedge_await
from cascade.routing.policies import order_targets
from cascade.routing.quality import score_response
from cascade.settings import QualityConfig, RouteConfig, RouteTarget
from cascade.streaming.continuation import PrefixFilter, continuation_messages, extract_delta_text


@dataclass
class Attempt:
    provider: str
    model: str
    ok: bool
    error: str | None = None
    latency_ms: float = 0.0


@dataclass
class RouteOutcome:
    result: ChatResult | EmbedResult
    attempts: list[Attempt] = field(default_factory=list)
    hedged: bool = False
    winner: str | None = None
    compressed: bool = False
    midstream_recoveries: int = 0


class LatencyTracker:
    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self._ewma: dict[str, float] = {}

    def observe(self, key: str, latency_ms: float) -> None:
        previous = self._ewma.get(key)
        if previous is None:
            self._ewma[key] = latency_ms
        else:
            self._ewma[key] = self.alpha * latency_ms + (1 - self.alpha) * previous

    def snapshot(self) -> dict[str, float]:
        return dict(self._ewma)


class RouteEngine:
    def __init__(
        self,
        providers: ProviderRegistry,
        circuits: CircuitRegistry,
        metrics: Metrics,
        bandit: BanditRouter | None = None,
        feedback: FeedbackLedger | None = None,
        quality: QualityConfig | None = None,
    ) -> None:
        self.providers = providers
        self.circuits = circuits
        self.metrics = metrics
        self.latency = LatencyTracker()
        self.bandit = bandit or BanditRouter()
        self.feedback = feedback or FeedbackLedger()
        self.quality = quality or QualityConfig()

    def _score(self, body: dict[str, Any], payload: dict[str, Any], shadow_similarity: float | None = None) -> float:
        return score_response(
            body,
            payload,
            shadow_similarity=shadow_similarity,
            enabled=self.quality.enabled,
            truncation_penalty=self.quality.truncation_penalty,
            refusal_penalty=self.quality.refusal_penalty,
            shadow_blend=self.quality.shadow_blend,
        )

    def ordered(self, route: RouteConfig) -> list[RouteTarget]:
        if route.strategy == "bandit":
            return self.bandit.order(route)
        return order_targets(route, latency_ms=self.latency.snapshot())

    def _window_for(self, target: RouteTarget) -> int | None:
        provider = self.providers.config_for(target.provider)
        provider_window = provider.context_window if provider is not None else None
        return context_limit_for(target.context_window, provider_window)

    def prepare_body(self, target: RouteTarget, body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        window = self._window_for(target)
        if not window:
            return body, False
        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
        budget = prompt_budget(window, max_tokens)
        if estimate_prompt_tokens(messages) <= budget:
            return body, False
        compacted, changed = compact_messages(messages, max_tokens=budget)
        if not changed:
            return body, False
        updated = dict(body)
        updated["messages"] = compacted
        self.metrics.context_compactions.inc()
        return updated, True

    def would_compress(self, route: RouteConfig, body: dict[str, Any]) -> bool:
        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
        for target in route.targets:
            window = self._window_for(target)
            if window and estimate_prompt_tokens(messages) > prompt_budget(window, max_tokens):
                return True
        return False

    def _observe_bandit(
        self,
        route: RouteConfig,
        target: RouteTarget,
        *,
        success: bool,
        latency_ms: float,
        quality: float | None = None,
        request_id: str | None = None,
    ) -> None:
        if route.strategy != "bandit":
            if request_id:
                self.feedback.remember(
                    FeedbackRecord(
                        request_id=request_id,
                        target=target,
                        success=success,
                        latency_ms=latency_ms,
                        cost_weight=target.cost_weight,
                        quality=1.0 if success and quality is None else (quality or 0.0),
                        reward=0.0,
                        created_at=time.time(),
                        observed=False,
                    )
                )
            return
        quality_score = (1.0 if success else 0.0) if quality is None else quality
        reward = self.bandit.observe(target, success=success, latency_ms=latency_ms, quality=quality_score)
        key = self.bandit.arm_key(target)
        mean, pulls = self.bandit.arm_stats(key)
        self.metrics.bandit_arm_mean.labels(key).set(mean)
        self.metrics.bandit_arm_pulls.labels(key).set(pulls)
        self.metrics.bandit_arm_quality.labels(key).set(self.bandit.arm_quality(key))
        self.metrics.bandit_reward.labels(key).observe(reward)
        self.metrics.bandit_regret.set(self.bandit.regret)
        if request_id:
            self.feedback.remember(
                FeedbackRecord(
                    request_id=request_id,
                    target=target,
                    success=success,
                    latency_ms=latency_ms,
                    cost_weight=target.cost_weight,
                    quality=quality_score,
                    reward=reward,
                    created_at=time.time(),
                    observed=True,
                )
            )

    def apply_feedback(self, request_id: str, score: float) -> dict[str, float | str]:
        record = self.feedback.get(request_id)
        if record is None:
            raise KeyError(request_id)
        quality = min(1.0, max(0.0, score))
        if record.observed:
            reward = self.bandit.revise_quality(
                record.target,
                success=record.success,
                latency_ms=record.latency_ms,
                cost_weight=record.cost_weight,
                previous_reward=record.reward,
                quality=quality,
            )
        else:
            reward = self.bandit.observe(
                record.target,
                success=record.success,
                latency_ms=record.latency_ms,
                cost_weight=record.cost_weight,
                quality=quality,
            )
            record.observed = True
        self.feedback.update_quality(request_id, quality, reward)
        key = self.bandit.arm_key(record.target)
        mean, pulls = self.bandit.arm_stats(key)
        self.metrics.bandit_arm_mean.labels(key).set(mean)
        self.metrics.bandit_arm_pulls.labels(key).set(pulls)
        self.metrics.bandit_arm_quality.labels(key).set(self.bandit.arm_quality(key))
        self.metrics.feedback_updates.labels(key).inc()
        return {
            "request_id": request_id,
            "arm": key,
            "score": quality,
            "reward": reward,
            "quality_mean": self.bandit.arm_quality(key),
        }

    async def _available(self, targets: list[RouteTarget]) -> list[RouteTarget]:
        available: list[RouteTarget] = []
        for target in targets:
            key = f"{target.provider}:{target.model}"
            if await self.circuits.allow(key):
                available.append(target)
        return available

    async def chat(
        self,
        route: RouteConfig,
        body: dict[str, Any],
        request_id: str,
    ) -> RouteOutcome:
        targets = await self._available(self.ordered(route))
        if not targets:
            raise AllProvidersFailedError("all provider circuits are open")
        attempts: list[Attempt] = []
        last_error: Exception | None = None
        compressed = False

        if route.hedge_enabled and len(targets) >= 2:
            try:
                outcome = await self._hedged_chat(route, targets[0], targets[1], body, request_id)
                return outcome
            except Exception as exc:
                last_error = exc
                attempts.append(Attempt(targets[0].provider, targets[0].model, False, str(exc)))
                remaining = targets[2:] if len(targets) > 2 else []
                targets = remaining

        for index, target in enumerate(targets):
            try:
                result, did_compress = await self._chat_one(route, target, body, request_id)
                compressed = compressed or did_compress
                attempts.append(Attempt(target.provider, target.model, True, latency_ms=result.latency_ms))
                return RouteOutcome(
                    result=result,
                    attempts=attempts,
                    winner=target.provider,
                    compressed=compressed,
                )
            except Exception as exc:
                last_error = exc
                kind = classify_exception(exc)
                attempts.append(Attempt(target.provider, target.model, False, str(exc)))
                if trips_circuit(kind):
                    await self.circuits.record_failure(f"{target.provider}:{target.model}")
                if not should_failover(kind):
                    raise
                if index + 1 < len(targets):
                    nxt = targets[index + 1]
                    self.metrics.failovers.labels(target.provider, nxt.provider, kind.value).inc()
        raise AllProvidersFailedError(
            f"all providers failed: {last_error}",
            extra={"attempts": [attempt.__dict__ for attempt in attempts]},
        )

    async def _chat_one(
        self,
        route: RouteConfig,
        target: RouteTarget,
        body: dict[str, Any],
        request_id: str,
    ) -> tuple[ChatResult, bool]:
        provider = self.providers.get(target.provider)
        prepared, compressed = self.prepare_body(target, body)
        with span("provider.chat", provider=target.provider, model=target.model):
            started = time.perf_counter()
            try:
                result = await provider.chat(prepared, target.model, request_id)
            except Exception:
                elapsed = (time.perf_counter() - started) * 1000
                self.metrics.provider_requests.labels(target.provider, target.model, "error").inc()
                self._observe_bandit(
                    route, target, success=False, latency_ms=elapsed, quality=0.0, request_id=request_id
                )
                raise
            elapsed = (time.perf_counter() - started) * 1000
            result.latency_ms = elapsed
            self.latency.observe(f"{target.provider}:{target.model}", elapsed)
            self.latency.observe(target.provider, elapsed)
            await self.circuits.record_success(f"{target.provider}:{target.model}")
            self.metrics.provider_requests.labels(target.provider, target.model, "ok").inc()
            if result.ttft_ms is not None:
                self.metrics.ttft.labels(target.provider, target.model).observe(result.ttft_ms / 1000.0)
            observed_latency = result.ttft_ms if result.ttft_ms is not None else elapsed
            quality = self._score(prepared, result.payload)
            self._observe_bandit(
                route,
                target,
                success=True,
                latency_ms=observed_latency,
                quality=quality,
                request_id=request_id,
            )
            return result, compressed

    async def _hedged_chat(
        self,
        route: RouteConfig,
        primary: RouteTarget,
        secondary: RouteTarget,
        body: dict[str, Any],
        request_id: str,
    ) -> RouteOutcome:
        compressed = False

        async def run_primary() -> ChatResult:
            nonlocal compressed
            result, did_compress = await self._chat_one(route, primary, body, request_id)
            compressed = compressed or did_compress
            return result

        async def run_secondary() -> ChatResult:
            nonlocal compressed
            result, did_compress = await self._chat_one(route, secondary, body, request_id)
            compressed = compressed or did_compress
            return result

        result, winner, hedged = await hedge_await(
            run_primary,
            run_secondary,
            hedge_after_s=route.hedge_ttft_ms / 1000.0,
        )
        if hedged:
            self.metrics.hedges.labels(route.alias, winner).inc()
        target = primary if winner == "primary" else secondary
        return RouteOutcome(
            result=result,
            attempts=[Attempt(target.provider, target.model, True, latency_ms=result.latency_ms)],
            hedged=hedged,
            winner=target.provider,
            compressed=compressed,
        )

    def _rewrite_delta(self, event: StreamEvent, text: str) -> StreamEvent:
        if event.data is None:
            return event
        data = copy.deepcopy(event.data)
        choices = data.get("choices") or []
        if choices:
            delta = dict(choices[0].get("delta") or {})
            delta["content"] = text
            choices[0]["delta"] = delta
            data["choices"] = choices
        return StreamEvent(data=data, done=event.done, raw=event.raw)

    async def stream_chat(
        self,
        route: RouteConfig,
        body: dict[str, Any],
        request_id: str,
    ) -> AsyncIterator[tuple[StreamEvent, dict[str, Any]]]:
        targets = await self._available(self.ordered(route))
        if not targets:
            raise AllProvidersFailedError("all provider circuits are open")
        last_error: Exception | None = None
        attempts: list[dict[str, Any]] = []
        partial = ""
        recoveries = 0
        compressed = False
        failover_count = 0

        index = 0
        while index < len(targets):
            target = targets[index]
            provider = self.providers.get(target.provider)
            prepared, did_compress = self.prepare_body(target, body)
            compressed = compressed or did_compress
            recovering = bool(partial) and route.midstream_recovery
            if recovering:
                prepared = dict(prepared)
                prepared["messages"] = continuation_messages(prepared.get("messages") or [], partial)
            prefix_filter = PrefixFilter(partial) if recovering else None
            started = time.perf_counter()
            first = True
            emitted = False
            try:
                with span("provider.stream", provider=target.provider, model=target.model) as current:
                    if recovering:
                        set_span_attributes(current, midstream_recovery=True, partial_chars=len(partial))
                    async for event in provider.stream_chat(prepared, target.model, request_id):
                        if first and not event.done:
                            ttft = time.perf_counter() - started
                            self.metrics.ttft.labels(target.provider, target.model).observe(ttft)
                            first = False
                        text = extract_delta_text(event.data)
                        if prefix_filter is not None and text:
                            filtered = prefix_filter.feed(text)
                            if not filtered:
                                continue
                            if filtered != text:
                                event = self._rewrite_delta(event, filtered)
                            text = filtered
                        # Continuation providers may re-send a role preamble; skip empty role chunks
                        # once the client has already received assistant text.
                        if recovering and event.data is not None and not text and not event.done:
                            choices = event.data.get("choices") or []
                            finish = choices[0].get("finish_reason") if choices else None
                            delta = (choices[0].get("delta") or {}) if choices else {}
                            if not finish and not delta.get("content") and "role" in delta:
                                continue
                        emitted = True
                        if text:
                            partial += text
                        meta = {
                            "provider": target.provider,
                            "model": target.model,
                            "attempts": attempts,
                            "failover_count": failover_count,
                            "compressed": compressed,
                            "midstream_recoveries": recoveries,
                        }
                        yield event, meta
                    if prefix_filter is not None:
                        held = prefix_filter.flush()
                        if held:
                            flush_event = StreamEvent(
                                data={
                                    "id": request_id,
                                    "object": "chat.completion.chunk",
                                    "choices": [{"index": 0, "delta": {"content": held}, "finish_reason": None}],
                                }
                            )
                            partial += held
                            emitted = True
                            yield (
                                flush_event,
                                {
                                    "provider": target.provider,
                                    "model": target.model,
                                    "attempts": attempts,
                                    "failover_count": failover_count,
                                    "compressed": compressed,
                                    "midstream_recoveries": recoveries,
                                },
                            )
                elapsed = (time.perf_counter() - started) * 1000
                self.latency.observe(f"{target.provider}:{target.model}", elapsed)
                await self.circuits.record_success(f"{target.provider}:{target.model}")
                self.metrics.provider_requests.labels(target.provider, target.model, "ok").inc()
                quality = self._score(
                    body,
                    {"choices": [{"message": {"content": partial}, "finish_reason": "stop"}]},
                )
                self._observe_bandit(
                    route,
                    target,
                    success=True,
                    latency_ms=elapsed,
                    quality=quality,
                    request_id=request_id,
                )
                return
            except Exception as exc:
                last_error = exc
                kind = classify_exception(exc)
                attempts.append({"provider": target.provider, "error": str(exc)})
                self.metrics.provider_requests.labels(target.provider, target.model, "error").inc()
                elapsed = (time.perf_counter() - started) * 1000
                self._observe_bandit(
                    route, target, success=False, latency_ms=elapsed, quality=0.0, request_id=request_id
                )
                if trips_circuit(kind):
                    await self.circuits.record_failure(f"{target.provider}:{target.model}")
                can_recover = route.midstream_recovery and bool(partial) and index + 1 < len(targets)
                if emitted and not can_recover:
                    raise
                if not emitted and not should_failover(kind):
                    raise
                if index + 1 < len(targets):
                    nxt = targets[index + 1]
                    self.metrics.failovers.labels(target.provider, nxt.provider, kind.value).inc()
                    failover_count += 1
                    if can_recover:
                        recoveries += 1
                        self.metrics.midstream_recoveries.inc()
                index += 1
                continue
        raise AllProvidersFailedError(
            f"all providers failed: {last_error}",
            extra={"attempts": attempts},
        )

    async def embed(
        self,
        route: RouteConfig,
        body: dict[str, Any],
        request_id: str,
    ) -> RouteOutcome:
        targets = await self._available(self.ordered(route))
        if not targets:
            raise AllProvidersFailedError("all provider circuits are open")
        attempts: list[Attempt] = []
        last_error: Exception | None = None
        for index, target in enumerate(targets):
            provider = self.providers.get(target.provider)
            try:
                result = await provider.embed(body, target.model, request_id)
                await self.circuits.record_success(f"{target.provider}:{target.model}")
                self.metrics.provider_requests.labels(target.provider, target.model, "ok").inc()
                attempts.append(Attempt(target.provider, target.model, True, latency_ms=result.latency_ms))
                return RouteOutcome(result=result, attempts=attempts, winner=target.provider)
            except Exception as exc:
                last_error = exc
                kind = classify_exception(exc)
                attempts.append(Attempt(target.provider, target.model, False, str(exc)))
                self.metrics.provider_requests.labels(target.provider, target.model, "error").inc()
                if trips_circuit(kind):
                    await self.circuits.record_failure(f"{target.provider}:{target.model}")
                if not should_failover(kind):
                    raise
                if index + 1 < len(targets):
                    nxt = targets[index + 1]
                    self.metrics.failovers.labels(target.provider, nxt.provider, kind.value).inc()
        raise AllProvidersFailedError(f"all providers failed: {last_error}")
