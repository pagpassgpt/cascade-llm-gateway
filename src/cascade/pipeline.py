"""End-to-end request pipeline: auth, guardrails, limits, cache, routing, billing."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from cascade.auth.keys import KeyService, Principal
from cascade.budget.accountant import BudgetAccountant, Reservation, micro_to_usd
from cascade.budget.pricing import PricingRegistry
from cascade.budget.tokens import estimate_embedding_tokens, estimate_prompt_tokens, estimate_request_tokens
from cascade.cache.response_cache import ResponseCache
from cascade.cache.semantic import SemanticCache
from cascade.controlplane.registry import ControlPlane, TeamRecord
from cascade.errors import CascadeError, ForbiddenError, NotFoundError, RateLimitError, ValidationError
from cascade.guardrails.limits import apply_guardrails
from cascade.guardrails.vault import PiiVault
from cascade.hashing import cache_digest
from cascade.ids import new_request_id
from cascade.observability.metrics import Metrics
from cascade.observability.tracing import span
from cascade.providers.base import ChatResult
from cascade.ratelimit.limiter import RateLimiter, RateLimitSnapshot
from cascade.routing.engine import Attempt, RouteEngine, RouteOutcome
from cascade.routing.singleflight import DistributedSingleflight
from cascade.schemas import ChatCompletionRequest, EmbeddingRequest
from cascade.settings import GatewayFileConfig, RouteConfig
from cascade.shadow.executor import ShadowExecutor
from cascade.streaming.rehydrate import StreamRehydrator
from cascade.streaming.sse import encode_sse


@dataclass
class GatewayRuntime:
    keys: KeyService
    control: ControlPlane
    limiter: RateLimiter
    budgets: BudgetAccountant
    cache: ResponseCache
    pricing: PricingRegistry
    engine: RouteEngine
    metrics: Metrics
    config: GatewayFileConfig
    semantic: SemanticCache
    singleflight: DistributedSingleflight
    shadow: ShadowExecutor


@dataclass
class PipelineContext:
    request_id: str
    principal: Principal
    team: TeamRecord
    rate: RateLimitSnapshot
    reservation: Reservation | None
    started: float


def _outcome_to_dict(outcome: RouteOutcome) -> dict[str, Any]:
    result = outcome.result
    if not isinstance(result, ChatResult):
        raise RuntimeError("chat route returned a non-chat result")
    return {
        "payload": result.payload,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "provider": result.provider,
        "model": result.model,
        "latency_ms": result.latency_ms,
        "ttft_ms": result.ttft_ms,
        "attempts": [attempt.__dict__ for attempt in outcome.attempts],
        "hedged": outcome.hedged,
        "winner": outcome.winner,
        "compressed": outcome.compressed,
    }


def _outcome_from_dict(data: dict[str, Any]) -> RouteOutcome:
    result = ChatResult(
        payload=dict(data["payload"]),
        prompt_tokens=int(data["prompt_tokens"]),
        completion_tokens=int(data["completion_tokens"]),
        provider=str(data["provider"]),
        model=str(data["model"]),
        latency_ms=float(data["latency_ms"]),
        ttft_ms=data.get("ttft_ms"),
    )
    attempts = [Attempt(**item) for item in data.get("attempts") or []]
    return RouteOutcome(
        result=result,
        attempts=attempts,
        hedged=bool(data.get("hedged")),
        winner=data.get("winner"),
        compressed=bool(data.get("compressed")),
    )


class GatewayPipeline:
    def __init__(self, runtime: GatewayRuntime) -> None:
        self.rt = runtime

    def _headers(
        self,
        ctx: PipelineContext,
        *,
        provider: str | None = None,
        cache: str | None = None,
        failovers: int = 0,
        compressed: bool = False,
        coalesced: bool = False,
        pii: str | None = None,
        injection: str | None = None,
    ) -> dict[str, str]:
        headers = {
            "X-Request-Id": ctx.request_id,
            "X-Cascade-Team": ctx.team.id,
            **ctx.rate.headers(),
        }
        if provider:
            headers["X-Cascade-Provider"] = provider
        if cache:
            headers["X-Cascade-Cache"] = cache
        headers["X-Cascade-Failovers"] = str(failovers)
        if compressed:
            headers["X-Cascade-Compressed"] = "true"
        if coalesced:
            headers["X-Cascade-Coalesced"] = "true"
        if pii:
            headers["X-Cascade-PII"] = pii
        if injection:
            headers["X-Cascade-Injection"] = injection
        return headers

    def _temperature_zero(self, body: dict[str, Any]) -> bool:
        temperature = body.get("temperature", 1.0)
        if temperature is None:
            temperature = 1.0
        return float(temperature) == 0.0

    async def _preflight_chat(
        self, raw_key: str | None, request: ChatCompletionRequest
    ) -> tuple[PipelineContext, ChatCompletionRequest, dict[str, Any]]:
        request_id = new_request_id()
        with span("auth"):
            principal = await self.rt.keys.authenticate(raw_key)
        team = await self.rt.control.get_team(principal.team_id)
        if not team.allows(request.model):
            raise ForbiddenError(f"model {request.model} is not allowed for team {team.id}")
        with span("guardrails"):
            guarded, guard_meta = apply_guardrails(request, self.rt.config.guardrails)
        if guard_meta.get("pii_mode") == "vault" and guard_meta.get("pii_findings"):
            self.rt.metrics.pii_vault_ops.inc()
        if guard_meta.get("injection_findings"):
            action = str(guard_meta.get("injection_action") or "log")
            self.rt.metrics.injection_findings.labels(action).inc()
        prompt_tokens = estimate_prompt_tokens([m.model_dump() for m in guarded.messages])
        max_tokens = guarded.effective_max_tokens(self.rt.config.guardrails.max_tokens_cap)
        estimated = estimate_request_tokens([m.model_dump() for m in guarded.messages], max_tokens)
        rpm = principal.key.rpm or team.rpm
        tpm = principal.key.tpm or team.tpm
        with span("rate_limit", team=team.id):
            try:
                rate = await self.rt.limiter.enforce(
                    subject=f"{team.id}:{principal.key.id}",
                    rpm=rpm,
                    tpm=tpm,
                    burst_rpm=team.burst_rpm,
                    burst_tpm=team.burst_tpm,
                    estimated_tokens=estimated,
                )
            except RateLimitError as exc:
                self.rt.metrics.rate_limited.labels(team.id, str(exc.extra.get("dimension", "rpm"))).inc()
                raise
        reserve_micro = self.rt.pricing.cost_micro(guarded.model, prompt_tokens, max_tokens)
        with span("budget", team=team.id):
            try:
                reservation = await self.rt.budgets.reserve(
                    team_id=team.id,
                    key_id=principal.key.id,
                    amount_micro=reserve_micro,
                    hard_limit_usd=team.hard_budget_usd,
                    soft_limit_usd=team.soft_budget_usd,
                    key_hard_limit_usd=principal.key.hard_budget_usd,
                )
            except CascadeError:
                self.rt.metrics.budget_rejections.labels(team.id).inc()
                raise
        ctx = PipelineContext(
            request_id=request_id,
            principal=principal,
            team=team,
            rate=rate,
            reservation=reservation,
            started=time.perf_counter(),
        )
        meta = {"guard": guard_meta, "prompt_tokens": prompt_tokens, "max_tokens": max_tokens}
        return ctx, guarded, meta

    async def _finish_budget(
        self,
        ctx: PipelineContext,
        *,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        key_budget: bool,
    ) -> float:
        actual = self.rt.pricing.cost_micro(model, prompt_tokens, completion_tokens)
        assert ctx.reservation is not None
        recon = await self.rt.budgets.reconcile(
            ctx.reservation,
            actual,
            key_hard_limit_usd=ctx.principal.key.hard_budget_usd if key_budget else None,
        )
        spend = micro_to_usd(recon.snapshot.spent_micro)
        self.rt.metrics.team_spend.labels(ctx.team.id).set(spend)
        if ctx.team.hard_budget_usd > 0:
            self.rt.metrics.team_budget_utilization.labels(ctx.team.id).set(spend / ctx.team.hard_budget_usd)
        if recon.crossed_soft_budget:
            await self.rt.control.emit_event(
                {
                    "type": "soft_budget",
                    "team_id": ctx.team.id,
                    "spent_usd": spend,
                    "soft_budget_usd": ctx.team.soft_budget_usd,
                }
            )
        return micro_to_usd(actual)

    def _vault_of(self, meta: dict[str, Any]) -> PiiVault | None:
        vault = meta.get("guard", {}).get("vault")
        return vault if isinstance(vault, PiiVault) else None

    def _cache_allowed(self, body: dict[str, Any], route: RouteConfig, vault: PiiVault | None) -> bool:
        if vault is not None and vault.active:
            return False
        return self.rt.cache.eligible(body, stream=False, cache_enabled=route.cache_enabled)

    async def _serve_cached(
        self,
        ctx: PipelineContext,
        guarded: ChatCompletionRequest,
        payload: dict[str, Any],
        *,
        saved_usd: float,
        cache_label: str,
        route_alias: str,
    ) -> tuple[dict[str, Any], dict[str, str], int]:
        usage = payload.get("usage") or {}
        await self._finish_budget(
            ctx,
            model=guarded.model,
            prompt_tokens=0,
            completion_tokens=0,
            key_budget=ctx.principal.key.hard_budget_usd is not None,
        )
        self.rt.metrics.cache_savings.labels(ctx.team.id).inc(saved_usd)
        await self._log(ctx, guarded.model, cache_label, 200, cache=True, usage=usage)
        headers = self._headers(ctx, provider=cache_label, cache="HIT")
        headers["X-Cascade-Cache-Savings-Usd"] = f"{saved_usd:.8f}"
        self._observe_done(ctx, route_alias, "200", stream=False)
        return payload, headers, 200

    async def chat(
        self, raw_key: str | None, request: ChatCompletionRequest
    ) -> tuple[dict[str, Any], dict[str, str], int]:
        self.rt.metrics.inflight.inc()
        ctx: PipelineContext | None = None
        try:
            ctx, guarded, meta = await self._preflight_chat(raw_key, request)
            body = guarded.model_dump(exclude_none=True)
            route = await self.rt.control.resolve_route(guarded.model)
            vault = self._vault_of(meta)
            injection = "tagged" if meta["guard"].get("injection_action") == "tag" else None
            pii_header = "vaulted" if vault is not None and vault.active else None
            cache_hit = False
            if self._cache_allowed(body, route, vault):
                with span("cache.lookup"):
                    lookup = await self.rt.cache.lookup(body, team_id=ctx.team.id)
                if lookup.hit and lookup.payload is not None:
                    cache_hit = True
                    self.rt.metrics.cache_hits.labels(guarded.model).inc()
                    payload = self.rt.cache.strip_internal(lookup.payload)
                    return await self._serve_cached(
                        ctx,
                        guarded,
                        payload,
                        saved_usd=lookup.saved_usd,
                        cache_label="cache",
                        route_alias=route.alias,
                    )
                self.rt.metrics.cache_misses.labels(guarded.model).inc()

            semantic_on = (
                self.rt.config.semantic_cache.enabled
                and route.semantic_cache_enabled
                and self._cache_allowed(body, route, vault)
                and self.rt.semantic.eligible(body, stream=False, enabled=True)
            )
            if semantic_on:
                with span("semantic.lookup"):
                    semantic = await self.rt.semantic.lookup(
                        body,
                        team_id=ctx.team.id,
                        model=guarded.model,
                        threshold=route.semantic_threshold,
                    )
                self.rt.metrics.semantic_cache_similarity.observe(semantic.similarity)
                for reason in semantic.guard_rejections:
                    self.rt.metrics.semantic_cache_guard_rejections.labels(reason).inc()
                if semantic.hit and semantic.payload is not None:
                    self.rt.metrics.semantic_cache_hits.labels(guarded.model).inc()
                    self.rt.metrics.semantic_cache_savings.labels(ctx.team.id).inc(semantic.saved_usd)
                    payload = self.rt.cache.strip_internal(semantic.payload)
                    return await self._serve_cached(
                        ctx,
                        guarded,
                        payload,
                        saved_usd=semantic.saved_usd,
                        cache_label="semantic-cache",
                        route_alias=route.alias,
                    )
                self.rt.metrics.semantic_cache_misses.labels(guarded.model).inc()

            coalesced = False

            async def invoke() -> dict[str, Any]:
                outcome = await self.rt.engine.chat(route, body, ctx.request_id)
                return _outcome_to_dict(outcome)

            flight_key = None
            if route.singleflight_enabled and self._temperature_zero(body) and not body.get("tools"):
                flight_key = cache_digest({"team": ctx.team.id, "model": guarded.model, "body": body})
            with span("route", model=guarded.model):
                if flight_key is None:
                    packed = await invoke()
                else:
                    packed, coalesced = await self.rt.singleflight.do(flight_key, invoke)
                    if coalesced:
                        self.rt.metrics.singleflight_coalesced.labels(guarded.model).inc()
            outcome = _outcome_from_dict(packed)
            result = outcome.result
            if not isinstance(result, ChatResult):
                raise RuntimeError("chat route returned a non-chat result")
            payload = dict(result.payload)
            payload["model"] = guarded.model
            if vault is not None and vault.active:
                payload = vault.rehydrate_payload(payload)
            cost = await self._finish_budget(
                ctx,
                model=guarded.model,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                key_budget=ctx.principal.key.hard_budget_usd is not None,
            )
            self.rt.metrics.tokens.labels(ctx.team.id, guarded.model, "prompt").inc(result.prompt_tokens)
            self.rt.metrics.tokens.labels(ctx.team.id, guarded.model, "completion").inc(result.completion_tokens)
            if self._cache_allowed(body, route, vault):
                key = self.rt.cache.key_for(body, team_id=ctx.team.id)
                await self.rt.cache.store_response(key, payload, ttl_seconds=route.cache_ttl_seconds, cost_usd=cost)
                if semantic_on:
                    await self.rt.semantic.store(
                        body,
                        payload,
                        team_id=ctx.team.id,
                        model=guarded.model,
                        cost_usd=cost,
                        ttl_seconds=route.cache_ttl_seconds,
                    )
            failovers = max(0, len([a for a in outcome.attempts if not a.ok]))
            await self._log(
                ctx,
                guarded.model,
                result.provider,
                200,
                failovers=failovers,
                usage=payload.get("usage") if isinstance(payload.get("usage"), dict) else None,
                hedged=outcome.hedged,
            )
            headers = self._headers(
                ctx,
                provider=result.provider,
                cache="MISS" if not cache_hit else "HIT",
                failovers=failovers,
                compressed=outcome.compressed,
                coalesced=coalesced,
                pii=pii_header,
                injection=injection,
            )
            self._observe_done(ctx, route.alias, "200", stream=False)

            def cost_fn(model: str, prompt_tokens: int, completion_tokens: int) -> float:
                return micro_to_usd(self.rt.pricing.cost_micro(model, prompt_tokens, completion_tokens))

            if self.rt.shadow.launch(route, body, result, ctx.request_id, cost_fn):
                self.rt.metrics.shadow_launched.labels(route.alias).inc()
            return payload, headers, 200
        except CascadeError as exc:
            if ctx is not None and ctx.reservation is not None:
                await self.rt.budgets.release(ctx.reservation, key_budget=ctx.principal.key.hard_budget_usd is not None)
            team = ctx.team.id if ctx else "unknown"
            route_name = request.model
            self.rt.metrics.errors.labels(route_name, exc.code).inc()
            self.rt.metrics.requests.labels(route_name, request.model, team, str(exc.status_code), "false").inc()
            raise
        finally:
            self.rt.metrics.inflight.dec()

    async def stream_chat(
        self, raw_key: str | None, request: ChatCompletionRequest
    ) -> tuple[AsyncIterator[str], dict[str, str]]:
        ctx, guarded, meta = await self._preflight_chat(raw_key, request)
        body = guarded.model_dump(exclude_none=True)
        route = await self.rt.control.resolve_route(guarded.model)
        vault = self._vault_of(meta)
        headers = self._headers(
            ctx,
            cache="BYPASS",
            compressed=self.rt.engine.would_compress(route, body),
            pii="vaulted" if vault is not None and vault.active else None,
            injection="tagged" if meta["guard"].get("injection_action") == "tag" else None,
        )

        async def generate() -> AsyncIterator[str]:
            self.rt.metrics.inflight.inc()
            prompt_tokens = estimate_prompt_tokens([m.model_dump() for m in guarded.messages])
            completion_tokens = 0
            provider_name = "unknown"
            failovers = 0
            first_token_at: float | None = None
            rehydrator = StreamRehydrator(vault)
            tool_rehydrators: dict[int, StreamRehydrator] = {}
            compressed = False
            saw_done = False

            def _flush_stream_tails() -> list[str]:
                frames: list[str] = []
                tail = rehydrator.flush()
                if tail:
                    flush_event = {
                        "id": ctx.request_id,
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
                    }
                    frames.append(encode_sse(json.dumps(flush_event, separators=(",", ":"))))
                for index, tool_rehydrator in sorted(tool_rehydrators.items()):
                    tool_tail = tool_rehydrator.flush()
                    if tool_tail:
                        tool_event = {
                            "id": ctx.request_id,
                            "object": "chat.completion.chunk",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"tool_calls": [{"index": index, "function": {"arguments": tool_tail}}]},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        frames.append(encode_sse(json.dumps(tool_event, separators=(",", ":"))))
                return frames

            try:
                async for event, event_meta in self.rt.engine.stream_chat(route, body, ctx.request_id):
                    provider_name = str(event_meta.get("provider", provider_name))
                    failovers = int(event_meta.get("failover_count", 0))
                    compressed = compressed or bool(event_meta.get("compressed"))
                    if event.done:
                        for frame in _flush_stream_tails():
                            yield frame
                        yield encode_sse("", done=True)
                        saw_done = True
                        break
                    if event.data is None:
                        continue
                    data = dict(event.data)
                    choices = data.get("choices") or []
                    if choices:
                        choice = dict(choices[0])
                        delta = dict(choice.get("delta") or {})
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            delta["content"] = rehydrator.feed(content)
                        tool_calls = delta.get("tool_calls")
                        if isinstance(tool_calls, list):
                            restored_calls = []
                            for call in tool_calls:
                                if not isinstance(call, dict):
                                    restored_calls.append(call)
                                    continue
                                call_copy = dict(call)
                                function = dict(call_copy.get("function") or {})
                                arguments = function.get("arguments")
                                if isinstance(arguments, str):
                                    index = int(call_copy.get("index") or 0)
                                    tool_rehydrator = tool_rehydrators.setdefault(index, StreamRehydrator(vault))
                                    function["arguments"] = tool_rehydrator.feed(arguments)
                                call_copy["function"] = function
                                restored_calls.append(call_copy)
                            delta["tool_calls"] = restored_calls
                        choice["delta"] = delta
                        data["choices"] = [choice, *choices[1:]]
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    usage = data.get("usage") or {}
                    if usage.get("completion_tokens"):
                        completion_tokens = int(usage["completion_tokens"])
                    else:
                        delta = (data.get("choices") or [{}])[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            completion_tokens += max(1, (len(content) + 3) // 4)
                    # Drop chunks whose content or tool arguments were fully held for placeholder assembly.
                    choice0 = (data.get("choices") or [{}])[0]
                    delta = choice0.get("delta") or {}
                    raw_tool_calls = delta.get("tool_calls")
                    tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) else []
                    has_tool_payload = any(
                        isinstance(call, dict)
                        and (
                            call.get("id")
                            or (call.get("function") or {}).get("name")
                            or (call.get("function") or {}).get("arguments")
                        )
                        for call in tool_calls
                    )
                    if (
                        not delta.get("content")
                        and not choice0.get("finish_reason")
                        and "role" not in delta
                        and not has_tool_payload
                        and not data.get("usage")
                    ):
                        continue
                    yield encode_sse(json.dumps(data, separators=(",", ":")))
                if not saw_done:
                    for frame in _flush_stream_tails():
                        yield frame
                    yield encode_sse("", done=True)
                if completion_tokens == 0:
                    completion_tokens = 1
                await self._finish_budget(
                    ctx,
                    model=guarded.model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    key_budget=ctx.principal.key.hard_budget_usd is not None,
                )
                self.rt.metrics.tokens.labels(ctx.team.id, guarded.model, "prompt").inc(prompt_tokens)
                self.rt.metrics.tokens.labels(ctx.team.id, guarded.model, "completion").inc(completion_tokens)
                if first_token_at is not None and completion_tokens > 0:
                    elapsed = max(1e-6, time.perf_counter() - first_token_at)
                    self.rt.metrics.tpot.labels(provider_name, guarded.model).observe(elapsed / completion_tokens)
                await self._log(
                    ctx,
                    guarded.model,
                    provider_name,
                    200,
                    stream=True,
                    failovers=failovers,
                )
                self._observe_done(ctx, route.alias, "200", stream=True)
                del compressed
            except CascadeError as exc:
                if ctx.reservation is not None:
                    actual = self.rt.pricing.cost_micro(guarded.model, prompt_tokens, completion_tokens)
                    await self.rt.budgets.reconcile(
                        ctx.reservation,
                        actual,
                        key_hard_limit_usd=ctx.principal.key.hard_budget_usd,
                    )
                self.rt.metrics.errors.labels(guarded.model, exc.code).inc()
                for frame in _flush_stream_tails():
                    yield frame
                error_payload = json.dumps(exc.to_payload(), separators=(",", ":"))
                yield encode_sse(error_payload)
                yield encode_sse("", done=True)
            finally:
                self.rt.metrics.inflight.dec()

        return generate(), headers

    async def embeddings(
        self, raw_key: str | None, request: EmbeddingRequest
    ) -> tuple[dict[str, Any], dict[str, str], int]:
        self.rt.metrics.inflight.inc()
        request_id = new_request_id()
        reservation: Reservation | None = None
        principal: Principal | None = None
        team: TeamRecord | None = None
        try:
            principal = await self.rt.keys.authenticate(raw_key)
            team = await self.rt.control.get_team(principal.team_id)
            if not team.allows(request.model):
                raise ForbiddenError(f"model {request.model} is not allowed for team {team.id}")
            tokens = estimate_embedding_tokens(request.inputs())
            rate = await self.rt.limiter.enforce(
                subject=f"{team.id}:{principal.key.id}",
                rpm=principal.key.rpm or team.rpm,
                tpm=principal.key.tpm or team.tpm,
                burst_rpm=team.burst_rpm,
                burst_tpm=team.burst_tpm,
                estimated_tokens=tokens,
            )
            reserve_micro = self.rt.pricing.cost_micro(request.model, tokens, 0)
            reservation = await self.rt.budgets.reserve(
                team_id=team.id,
                key_id=principal.key.id,
                amount_micro=reserve_micro,
                hard_limit_usd=team.hard_budget_usd,
                soft_limit_usd=team.soft_budget_usd,
                key_hard_limit_usd=principal.key.hard_budget_usd,
            )
            body = request.model_dump(exclude_none=True)
            route = await self.rt.control.resolve_route(request.model)
            cache_key = None
            if route.cache_enabled:
                lookup = await self.rt.cache.lookup(body, kind="embed", team_id=team.id)
                cache_key = lookup.key
                if lookup.hit and lookup.payload is not None:
                    payload = self.rt.cache.strip_internal(lookup.payload)
                    await self.rt.budgets.reconcile(reservation, 0)
                    self.rt.metrics.cache_hits.labels(request.model).inc()
                    headers = {
                        "X-Request-Id": request_id,
                        "X-Cascade-Cache": "HIT",
                        **rate.headers(),
                    }
                    return payload, headers, 200
                self.rt.metrics.cache_misses.labels(request.model).inc()
            outcome = await self.rt.engine.embed(route, body, request_id)
            result = outcome.result
            actual = self.rt.pricing.cost_micro(request.model, result.prompt_tokens, 0)
            await self.rt.budgets.reconcile(
                reservation,
                actual,
                key_hard_limit_usd=principal.key.hard_budget_usd,
            )
            payload = dict(result.payload)
            if cache_key:
                await self.rt.cache.store_response(
                    cache_key,
                    payload,
                    ttl_seconds=route.cache_ttl_seconds,
                    cost_usd=micro_to_usd(actual),
                )
            headers = {
                "X-Request-Id": request_id,
                "X-Cascade-Provider": result.provider,
                "X-Cascade-Cache": "MISS",
                **rate.headers(),
            }
            self.rt.metrics.requests.labels(route.alias, request.model, team.id, "200", "false").inc()
            return payload, headers, 200
        except CascadeError:
            if reservation is not None and principal is not None:
                await self.rt.budgets.release(reservation, key_budget=principal.key.hard_budget_usd is not None)
            raise
        finally:
            self.rt.metrics.inflight.dec()
            del team

    async def submit_feedback(self, raw_key: str | None, request_id: str, score: float) -> dict[str, Any]:
        await self.rt.keys.authenticate(raw_key)
        if not request_id:
            raise ValidationError("request_id is required")
        if score < 0.0 or score > 1.0:
            raise ValidationError("score must be between 0.0 and 1.0")
        try:
            return self.rt.engine.apply_feedback(request_id, score)
        except KeyError as exc:
            raise NotFoundError(f"unknown request_id {request_id}") from exc

    async def list_models(self, raw_key: str | None) -> dict[str, Any]:
        principal = await self.rt.keys.authenticate(raw_key)
        team = await self.rt.control.get_team(principal.team_id)
        routes = await self.rt.control.list_routes()
        data = []
        seen: set[str] = set()
        for route in routes:
            if team.allows(route.alias) and route.alias not in seen:
                data.append(
                    {
                        "id": route.alias,
                        "object": "model",
                        "created": 1700000000,
                        "owned_by": "cascade",
                    }
                )
                seen.add(route.alias)
        for provider in self.rt.config.providers:
            for model in provider.models:
                if model not in seen and team.allows(model):
                    data.append(
                        {
                            "id": model,
                            "object": "model",
                            "created": 1700000000,
                            "owned_by": provider.name,
                        }
                    )
                    seen.add(model)
        return {"object": "list", "data": data}

    async def _log(
        self,
        ctx: PipelineContext,
        model: str,
        provider: str,
        status: int,
        *,
        stream: bool = False,
        cache: bool = False,
        failovers: int = 0,
        usage: dict[str, Any] | None = None,
        hedged: bool = False,
    ) -> None:
        await self.rt.control.log_request(
            {
                "request_id": ctx.request_id,
                "team_id": ctx.team.id,
                "model": model,
                "provider": provider,
                "status": status,
                "stream": stream,
                "cache": cache,
                "failovers": failovers,
                "hedged": hedged,
                "latency_ms": (time.perf_counter() - ctx.started) * 1000,
                "usage": usage or {},
            }
        )

    def _observe_done(self, ctx: PipelineContext, route: str, status: str, *, stream: bool) -> None:
        elapsed = time.perf_counter() - ctx.started
        self.rt.metrics.latency.labels(route, "true" if stream else "false").observe(elapsed)
        self.rt.metrics.requests.labels(route, route, ctx.team.id, status, "true" if stream else "false").inc()
