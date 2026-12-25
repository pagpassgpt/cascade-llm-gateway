"""Runtime settings and YAML configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderConfig(BaseModel):
    name: str
    kind: Literal["openai", "anthropic", "gemini", "openai_compat", "mock"]
    base_url: str = ""
    api_key_env: str = ""
    timeout_seconds: float = 30.0
    enabled: bool = True
    models: list[str] = Field(default_factory=list)
    context_window: int | None = None
    # Mock / chaos defaults
    latency_ms: int = 20
    ttft_ms: int = 15
    tokens_per_second: float = 80.0
    error_rate: float = 0.0
    error_status: int = 500
    timeout_rate: float = 0.0
    midstream_drop_rate: float = 0.0


class RouteTarget(BaseModel):
    provider: str
    model: str
    weight: float = 1.0
    cost_weight: float = 1.0
    context_window: int | None = None


class BanditConfig(BaseModel):
    algorithm: Literal["thompson", "ucb1"] = "thompson"
    decay: float = 0.98
    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    epsilon: float = 0.05
    ucb_c: float = 1.2
    explore_unseen: bool = True
    latency_norm_ms: float = 2000.0
    cost_norm: float = 2.0
    weight_success: float = 0.35
    weight_quality: float = 0.30
    weight_latency: float = 0.20
    weight_cost: float = 0.15


class SemanticCacheConfig(BaseModel):
    enabled: bool = True
    threshold: float = 0.92
    capacity: int = 512
    ttl_seconds: int = 300
    dim: int = 64
    embedding_provider: str | None = None
    embedding_model: str | None = None


class ShadowConfig(BaseModel):
    max_inflight: int = 8
    history: int = 100


class QualityConfig(BaseModel):
    enabled: bool = True
    truncation_penalty: float = 0.35
    refusal_penalty: float = 0.45
    shadow_blend: float = 0.4


class RouteConfig(BaseModel):
    alias: str
    strategy: Literal["priority", "latency", "cost", "bandit"] = "priority"
    targets: list[RouteTarget]
    hedge_enabled: bool = False
    hedge_ttft_ms: int = 400
    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    semantic_cache_enabled: bool = True
    semantic_threshold: float | None = None
    bandit_algorithm: Literal["thompson", "ucb1"] | None = None
    bandit_epsilon: float | None = None
    shadow_targets: list[RouteTarget] = Field(default_factory=list)
    shadow_sample_rate: float = 0.0
    singleflight_enabled: bool = True
    midstream_recovery: bool = True


class TeamSeed(BaseModel):
    id: str
    name: str
    rpm: int = 120
    tpm: int = 200_000
    burst_rpm: int = 40
    burst_tpm: int = 40_000
    soft_budget_usd: float = 50.0
    hard_budget_usd: float = 100.0
    allowed_models: list[str] = Field(default_factory=lambda: ["*"])
    demo_key: str | None = None


class GuardrailConfig(BaseModel):
    pii_redaction: bool = True
    pii_mode: Literal["redact", "vault", "off"] = "redact"
    max_prompt_chars: int = 200_000
    max_tokens_cap: int = 8192
    block_on_pii: bool = False
    injection_detection: bool = True
    injection_action: Literal["log", "block", "tag"] = "log"


class CircuitBreakerConfig(BaseModel):
    failure_threshold: float = 0.5
    min_requests: int = 5
    window_seconds: float = 30.0
    recovery_timeout_seconds: float = 8.0
    half_open_max_probes: int = 2
    half_open_successes: int = 2


class GatewayFileConfig(BaseModel):
    providers: list[ProviderConfig] = Field(default_factory=list)
    routes: list[RouteConfig] = Field(default_factory=list)
    teams: list[TeamSeed] = Field(default_factory=list)
    guardrails: GuardrailConfig = Field(default_factory=GuardrailConfig)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    bandit: BanditConfig = Field(default_factory=BanditConfig)
    semantic_cache: SemanticCacheConfig = Field(default_factory=SemanticCacheConfig)
    shadow: ShadowConfig = Field(default_factory=ShadowConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    cache_ttl_seconds: int = 300
    request_log_size: int = 250


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CASCADE_", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8080
    store: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://localhost:6379/0"
    admin_token: str = "cascade-admin-dev-token"
    config_path: str = "config/cascade.yaml"
    pricing_path: str = "config/pricing.yaml"
    tracing_enabled: bool = False
    otel_endpoint: str = ""
    otel_service_name: str = "cascade-gateway"
    demo_mode: bool = True

    def load_file_config(self) -> GatewayFileConfig:
        path = Path(self.config_path)
        if not path.exists():
            return default_file_config()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return GatewayFileConfig.model_validate(raw)


def default_file_config() -> GatewayFileConfig:
    return GatewayFileConfig(
        providers=[
            ProviderConfig(
                name="mock-primary",
                kind="mock",
                latency_ms=25,
                ttft_ms=12,
                models=["cascade-mock", "gpt-4o-mini", "smart-default"],
            ),
            ProviderConfig(
                name="mock-secondary",
                kind="mock",
                latency_ms=35,
                ttft_ms=18,
                models=["cascade-mock", "claude-haiku", "smart-default"],
            ),
            ProviderConfig(
                name="mock-tertiary",
                kind="mock",
                latency_ms=45,
                ttft_ms=22,
                models=["cascade-mock", "gemini-flash", "smart-default"],
            ),
            ProviderConfig(
                name="openai",
                kind="openai",
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
                models=["gpt-4o-mini", "gpt-4o", "text-embedding-3-small"],
            ),
            ProviderConfig(
                name="anthropic",
                kind="anthropic",
                base_url="https://api.anthropic.com",
                api_key_env="ANTHROPIC_API_KEY",
                models=["claude-3-5-haiku-latest", "claude-3-5-sonnet-latest"],
            ),
            ProviderConfig(
                name="gemini",
                kind="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta",
                api_key_env="GEMINI_API_KEY",
                models=["gemini-2.0-flash", "gemini-1.5-flash"],
            ),
            ProviderConfig(
                name="groq",
                kind="openai_compat",
                base_url="https://api.groq.com/openai/v1",
                api_key_env="GROQ_API_KEY",
                models=["llama-3.1-8b-instant"],
            ),
        ],
        routes=[
            RouteConfig(
                alias="smart-default",
                strategy="priority",
                hedge_enabled=True,
                hedge_ttft_ms=350,
                targets=[
                    RouteTarget(provider="mock-primary", model="cascade-mock"),
                    RouteTarget(provider="mock-secondary", model="cascade-mock"),
                    RouteTarget(provider="mock-tertiary", model="cascade-mock"),
                ],
            ),
            RouteConfig(
                alias="cascade-mock",
                strategy="priority",
                targets=[
                    RouteTarget(provider="mock-primary", model="cascade-mock"),
                    RouteTarget(provider="mock-secondary", model="cascade-mock"),
                ],
            ),
            RouteConfig(
                alias="gpt-4o-mini",
                strategy="priority",
                targets=[
                    RouteTarget(provider="openai", model="gpt-4o-mini"),
                    RouteTarget(provider="mock-primary", model="cascade-mock"),
                ],
            ),
            RouteConfig(
                alias="fast-cheap",
                strategy="cost",
                targets=[
                    RouteTarget(provider="mock-tertiary", model="cascade-mock", cost_weight=0.2),
                    RouteTarget(provider="mock-secondary", model="cascade-mock", cost_weight=0.5),
                    RouteTarget(provider="mock-primary", model="cascade-mock", cost_weight=1.0),
                ],
            ),
            RouteConfig(
                alias="latency-optimized",
                strategy="latency",
                hedge_enabled=True,
                hedge_ttft_ms=250,
                targets=[
                    RouteTarget(provider="mock-primary", model="cascade-mock"),
                    RouteTarget(provider="mock-secondary", model="cascade-mock"),
                    RouteTarget(provider="mock-tertiary", model="cascade-mock"),
                ],
            ),
            RouteConfig(
                alias="bandit-adaptive",
                strategy="bandit",
                bandit_algorithm="thompson",
                targets=[
                    RouteTarget(provider="mock-primary", model="cascade-mock", cost_weight=1.0),
                    RouteTarget(provider="mock-secondary", model="cascade-mock", cost_weight=0.6),
                    RouteTarget(provider="mock-tertiary", model="cascade-mock", cost_weight=0.3),
                ],
            ),
        ],
        teams=[
            TeamSeed(
                id="team_demo",
                name="Demo Team",
                rpm=600,
                tpm=500_000,
                burst_rpm=120,
                burst_tpm=80_000,
                soft_budget_usd=25.0,
                hard_budget_usd=50.0,
                allowed_models=["*"],
                demo_key="ck_demo_7f3a9c2e1b8d4f6a",
            )
        ],
    )


def load_yaml(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return {}
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {target}")
    return data
