"""Parametrized matrices for bandit rewards, semantic thresholds, and vault modes."""

from __future__ import annotations

import pytest

from cascade.cache.semantic import SemanticCache
from cascade.guardrails.limits import apply_guardrails
from cascade.routing.bandit import BanditRouter
from cascade.schemas import ChatCompletionRequest, ChatMessage
from cascade.settings import BanditConfig, GuardrailConfig


@pytest.mark.parametrize(
    ("success", "latency_ms", "cost_weight"),
    [
        (True, 5.0, 0.1),
        (True, 500.0, 1.0),
        (False, 5.0, 0.1),
        (False, 2500.0, 3.0),
    ],
)
def test_reward_matrix(success: bool, latency_ms: float, cost_weight: float) -> None:
    reward = BanditRouter(BanditConfig()).reward(success=success, latency_ms=latency_ms, cost_weight=cost_weight)
    assert 0.0 <= reward <= 1.0
    if not success:
        assert reward < 0.7


@pytest.mark.parametrize("threshold", [0.8, 0.92, 0.99])
@pytest.mark.asyncio
async def test_semantic_threshold_matrix(threshold: float) -> None:
    cache = SemanticCache(threshold=threshold, capacity=8, ttl_seconds=30)
    body = {"messages": [{"role": "user", "content": "matrix semantic prompt"}]}
    await cache.store(body, {"ok": True}, team_id="t", model="m", cost_usd=0.01)
    hit = await cache.lookup(body, team_id="t", model="m")
    assert hit.hit
    assert hit.similarity >= threshold


@pytest.mark.parametrize("mode", ["redact", "vault", "off"])
def test_pii_mode_matrix(mode: str) -> None:
    request = ChatCompletionRequest(
        model="cascade-mock",
        messages=[ChatMessage(role="user", content="mail matrix@example.com")],
    )
    updated, meta = apply_guardrails(
        request,
        GuardrailConfig(pii_redaction=mode != "off", pii_mode=mode),  # type: ignore[arg-type]
    )
    content = str(updated.messages[0].content)
    if mode == "redact":
        assert "REDACTED_EMAIL" in content
    elif mode == "vault":
        assert "<EMAIL_1>" in content
        assert meta["vault"].rehydrate_text(content) == "mail matrix@example.com"
    else:
        assert "matrix@example.com" in content
