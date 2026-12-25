"""FastAPI application factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from cascade.api.admin import router as admin_router
from cascade.api.chat import router as chat_router
from cascade.api.health import router as health_router
from cascade.api.ui import router as ui_router
from cascade.auth.keys import KeyService
from cascade.budget.accountant import BudgetAccountant
from cascade.budget.pricing import PricingRegistry
from cascade.cache.response_cache import ResponseCache
from cascade.cache.semantic import LocalNgramEncoder, ProviderEmbeddingEncoder, SemanticCache
from cascade.clock import Clock, SystemClock
from cascade.controlplane.chaos import ChaosController
from cascade.controlplane.registry import ControlPlane
from cascade.observability.metrics import Metrics
from cascade.observability.tracing import instrument_fastapi, setup_tracing
from cascade.pipeline import GatewayPipeline, GatewayRuntime
from cascade.providers.registry import ProviderRegistry
from cascade.ratelimit.limiter import RateLimiter
from cascade.resilience.circuit_breaker import CircuitRegistry
from cascade.routing.bandit import BanditRouter
from cascade.routing.engine import RouteEngine
from cascade.routing.singleflight import DistributedSingleflight
from cascade.settings import GatewayFileConfig, Settings
from cascade.shadow.executor import ShadowExecutor
from cascade.store.base import Store
from cascade.store.memory import MemoryStore
from cascade.store.redis_store import RedisStore


async def build_store(settings: Settings) -> Store:
    if settings.store == "redis":
        store: Store = RedisStore(settings.redis_url)
        await store.ping()
        return store
    return MemoryStore()


async def seed_demo_keys(
    settings: Settings,
    file_config: GatewayFileConfig,
    keys: KeyService,
    control: ControlPlane,
) -> None:
    if not settings.demo_mode:
        return
    for seed in file_config.teams:
        if not seed.demo_key:
            continue
        existing = await keys.list_for_team(seed.id)
        if existing:
            continue
        await control.get_team(seed.id)
        await keys.create(team_id=seed.id, name="demo", raw_key=seed.demo_key)


def create_app(
    settings: Settings | None = None,
    *,
    store: Store | None = None,
    clock: Clock | None = None,
    file_config: GatewayFileConfig | None = None,
) -> FastAPI:
    settings = settings or Settings()
    clock = clock or SystemClock()
    if settings.admin_token == "cascade-admin-dev-token":
        logging.getLogger("cascade").warning(
            "using the default demo admin token; set CASCADE_ADMIN_TOKEN before exposing the gateway"
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_tracing(settings)
        owned_store = store is None
        active_store = store or await build_store(settings)
        config = file_config or settings.load_file_config()
        chaos = ChaosController()
        providers = ProviderRegistry(config.providers, chaos)
        metrics = Metrics()
        circuits = CircuitRegistry(config.circuit_breaker, clock)
        bandit = BanditRouter(config.bandit)
        engine = RouteEngine(providers, circuits, metrics, bandit=bandit, quality=config.quality)
        encoder: LocalNgramEncoder | ProviderEmbeddingEncoder = LocalNgramEncoder(dim=config.semantic_cache.dim)
        if config.semantic_cache.embedding_provider and config.semantic_cache.embedding_model:
            try:
                encoder = ProviderEmbeddingEncoder(
                    providers.get(config.semantic_cache.embedding_provider),
                    config.semantic_cache.embedding_model,
                )
            except KeyError:
                encoder = LocalNgramEncoder(dim=config.semantic_cache.dim)
        semantic = SemanticCache(
            encoder=encoder,
            threshold=config.semantic_cache.threshold,
            capacity=config.semantic_cache.capacity,
            ttl_seconds=config.semantic_cache.ttl_seconds,
        )
        shadow = ShadowExecutor(
            providers,
            max_inflight=config.shadow.max_inflight,
            history=config.shadow.history,
        )

        def on_shadow(comparison: Any) -> None:
            status = "ok" if comparison.ok else "error"
            metrics.shadow_comparisons.labels(comparison.route, status).inc()
            if comparison.ok:
                metrics.shadow_similarity.labels(comparison.route).observe(comparison.semantic_similarity)
                metrics.shadow_latency_delta.labels(comparison.route).observe(comparison.latency_delta_ms / 1000.0)
                request_id = getattr(comparison, "request_id", "")
                if request_id:
                    record = engine.feedback.get(request_id)
                    if record is not None:
                        blend = config.quality.shadow_blend
                        blended = (1.0 - blend) * record.quality + blend * float(comparison.semantic_similarity)
                        with suppress(KeyError):
                            engine.apply_feedback(request_id, blended)

        shadow.on_compare = on_shadow
        control = ControlPlane(active_store, config)
        await control.bootstrap()
        keys = KeyService(active_store)
        await seed_demo_keys(settings, config, keys, control)
        pricing = PricingRegistry.from_yaml(settings.pricing_path)
        runtime = GatewayRuntime(
            keys=keys,
            control=control,
            limiter=RateLimiter(active_store, clock),
            budgets=BudgetAccountant(active_store),
            cache=ResponseCache(active_store, config.cache_ttl_seconds),
            pricing=pricing,
            engine=engine,
            metrics=metrics,
            config=config,
            semantic=semantic,
            singleflight=DistributedSingleflight(active_store),
            shadow=shadow,
        )
        app.state.settings = settings
        app.state.store = active_store
        app.state.runtime = runtime
        app.state.pipeline = GatewayPipeline(runtime)
        app.state.providers = providers
        app.state.chaos = chaos
        app.state.owned_store = owned_store
        try:
            yield
        finally:
            await shadow.aclose()
            await providers.aclose()
            if owned_store:
                await active_store.close()

    app = FastAPI(
        title="Cascade LLM Gateway",
        version="1.0.0",
        description="OpenAI-compatible LLM gateway with fallback routing, budgets, and rate limits.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(admin_router)
    app.include_router(ui_router)
    instrument_fastapi(app, settings)
    return app
