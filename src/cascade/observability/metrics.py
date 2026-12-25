"""Prometheus metrics for the gateway."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.requests = Counter(
            "cascade_requests_total",
            "Gateway requests",
            ["route", "model", "team", "status", "stream"],
            registry=self.registry,
        )
        self.provider_requests = Counter(
            "cascade_provider_requests_total",
            "Upstream provider attempts",
            ["provider", "model", "status"],
            registry=self.registry,
        )
        self.errors = Counter(
            "cascade_errors_total",
            "Gateway errors",
            ["route", "code"],
            registry=self.registry,
        )
        self.failovers = Counter(
            "cascade_failovers_total",
            "Provider failovers",
            ["from_provider", "to_provider", "reason"],
            registry=self.registry,
        )
        self.hedges = Counter(
            "cascade_hedged_requests_total",
            "Hedged requests",
            ["route", "winner"],
            registry=self.registry,
        )
        self.rate_limited = Counter(
            "cascade_rate_limit_rejections_total",
            "Rate limit rejections",
            ["team", "dimension"],
            registry=self.registry,
        )
        self.budget_rejections = Counter(
            "cascade_budget_rejections_total",
            "Hard budget rejections",
            ["team"],
            registry=self.registry,
        )
        self.cache_hits = Counter(
            "cascade_cache_hits_total",
            "Cache hits",
            ["model"],
            registry=self.registry,
        )
        self.cache_misses = Counter(
            "cascade_cache_misses_total",
            "Cache misses",
            ["model"],
            registry=self.registry,
        )
        self.cache_savings = Counter(
            "cascade_cache_savings_usd_total",
            "USD saved by cache hits",
            ["team"],
            registry=self.registry,
        )
        self.tokens = Counter(
            "cascade_tokens_total",
            "Tokens processed",
            ["team", "model", "direction"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "cascade_request_duration_seconds",
            "End-to-end request latency",
            ["route", "stream"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.ttft = Histogram(
            "cascade_ttft_seconds",
            "Time to first token",
            ["provider", "model"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.tpot = Histogram(
            "cascade_tpot_seconds",
            "Time per output token",
            ["provider", "model"],
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
            registry=self.registry,
        )
        self.circuit_state = Gauge(
            "cascade_circuit_state",
            "Circuit breaker state (0 closed, 1 half-open, 2 open)",
            ["provider"],
            registry=self.registry,
        )
        self.team_spend = Gauge(
            "cascade_team_spend_usd",
            "Cumulative team spend in USD",
            ["team"],
            registry=self.registry,
        )
        self.team_budget_utilization = Gauge(
            "cascade_team_budget_utilization",
            "Team spend divided by hard budget",
            ["team"],
            registry=self.registry,
        )
        self.inflight = Gauge(
            "cascade_inflight_requests",
            "In-flight requests",
            registry=self.registry,
        )
        self.bandit_arm_mean = Gauge(
            "cascade_bandit_arm_mean",
            "Bandit arm posterior mean reward",
            ["arm"],
            registry=self.registry,
        )
        self.bandit_arm_pulls = Gauge(
            "cascade_bandit_arm_pulls",
            "Bandit arm selection count",
            ["arm"],
            registry=self.registry,
        )
        self.bandit_reward = Histogram(
            "cascade_bandit_reward",
            "Observed bandit reward",
            ["arm"],
            buckets=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
            registry=self.registry,
        )
        self.bandit_regret = Gauge(
            "cascade_bandit_regret",
            "Cumulative bandit regret versus the best posterior mean",
            registry=self.registry,
        )
        self.bandit_arm_quality = Gauge(
            "cascade_bandit_arm_quality",
            "Bandit arm quality posterior mean",
            ["arm"],
            registry=self.registry,
        )
        self.feedback_updates = Counter(
            "cascade_feedback_updates_total",
            "Explicit quality feedback updates applied to a bandit arm",
            ["arm"],
            registry=self.registry,
        )
        self.semantic_cache_hits = Counter(
            "cascade_semantic_cache_hits_total",
            "Semantic cache hits",
            ["model"],
            registry=self.registry,
        )
        self.semantic_cache_misses = Counter(
            "cascade_semantic_cache_misses_total",
            "Semantic cache misses",
            ["model"],
            registry=self.registry,
        )
        self.semantic_cache_similarity = Histogram(
            "cascade_semantic_cache_similarity",
            "Best cosine similarity observed on semantic cache lookup",
            buckets=(0.5, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95, 0.98, 1.0),
            registry=self.registry,
        )
        self.semantic_cache_savings = Counter(
            "cascade_semantic_cache_savings_usd_total",
            "USD saved by semantic cache hits",
            ["team"],
            registry=self.registry,
        )
        self.semantic_cache_guard_rejections = Counter(
            "cascade_semantic_cache_guard_rejections_total",
            "Semantic cache candidates rejected by the slot-invariance guard",
            ["reason"],
            registry=self.registry,
        )
        self.midstream_recoveries = Counter(
            "cascade_midstream_recoveries_total",
            "SSE streams recovered after a mid-stream provider drop",
            registry=self.registry,
        )
        self.shadow_launched = Counter(
            "cascade_shadow_launched_total",
            "Shadow requests launched",
            ["route"],
            registry=self.registry,
        )
        self.shadow_comparisons = Counter(
            "cascade_shadow_comparisons_total",
            "Completed shadow comparisons",
            ["route", "status"],
            registry=self.registry,
        )
        self.shadow_similarity = Histogram(
            "cascade_shadow_similarity",
            "Shadow versus primary semantic similarity",
            ["route"],
            buckets=(0.0, 0.25, 0.5, 0.7, 0.85, 0.92, 0.98, 1.0),
            registry=self.registry,
        )
        self.shadow_latency_delta = Histogram(
            "cascade_shadow_latency_delta_seconds",
            "Shadow latency minus primary latency",
            ["route"],
            buckets=(-1.0, -0.25, -0.05, 0.0, 0.05, 0.25, 1.0, 2.5),
            registry=self.registry,
        )
        self.singleflight_coalesced = Counter(
            "cascade_singleflight_coalesced_total",
            "Requests served from an in-flight coalesced leader",
            ["model"],
            registry=self.registry,
        )
        self.context_compactions = Counter(
            "cascade_context_compactions_total",
            "Prompts compacted to fit a smaller context window",
            registry=self.registry,
        )
        self.pii_vault_ops = Counter(
            "cascade_pii_vault_total",
            "Requests that tokenized PII into a reversible vault",
            registry=self.registry,
        )
        self.injection_findings = Counter(
            "cascade_injection_findings_total",
            "Prompt injection heuristic matches",
            ["action"],
            registry=self.registry,
        )

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
