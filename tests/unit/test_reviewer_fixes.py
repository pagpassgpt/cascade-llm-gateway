"""Reviewer-driven correctness tests for cache guards, quality, and feedback."""

from __future__ import annotations

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cascade.cache.invariants import compare_slots, extract_slots
from cascade.cache.semantic import LocalNgramEncoder, SemanticCache, cosine_similarity, prompt_document
from cascade.routing.bandit import BanditRouter
from cascade.routing.feedback import FeedbackLedger, FeedbackRecord
from cascade.routing.quality import score_response
from cascade.settings import BanditConfig, RouteTarget

COST_10 = "What is the total cost of 100 items at 10 dollars each?"
COST_20 = "What is the total cost of 100 items at 20 dollars each?"
PARAPHRASE_A = "Describe how the Cascade gateway handles retries, budgets, and streaming for production traffic"
PARAPHRASE_B = "Please describe how the Cascade gateway handles retries, budgets, and streaming for production traffic"
PYTHON_LIST = (
    "Please write a short function that reverses a list in Python and explain each step carefully for a junior engineer"
)
GO_LIST = (
    "Please write a short function that reverses a list in Go and explain each step carefully for a junior engineer"
)
REDIS_OK = "Is Redis required for Cascade?"
REDIS_NOT = "Is Redis not required for Cascade?"


def _body(text: str) -> dict[str, object]:
    return {"messages": [{"role": "user", "content": text}]}


def test_dollar_cost_prompts_are_near_duplicates_but_guard_rejects() -> None:
    encoder = LocalNgramEncoder()
    left = prompt_document(_body(COST_10))
    right = prompt_document(_body(COST_20))
    similarity = cosine_similarity(encoder.encode(left), encoder.encode(right))
    assert similarity >= 0.92
    guard = compare_slots(left, right)
    assert not guard.ok
    assert guard.reason == "numeric_mismatch"


@pytest.mark.asyncio
async def test_semantic_cache_rejects_numeric_negation_and_entity_mismatches() -> None:
    cache = SemanticCache(threshold=0.92, capacity=16, ttl_seconds=30)
    await cache.store(_body(COST_10), {"id": "cost-10", "answer": "1000"}, team_id="t", model="m", cost_usd=0.02)
    numeric = await cache.lookup(_body(COST_20), team_id="t", model="m")
    assert not numeric.hit
    assert "numeric_mismatch" in numeric.guard_rejections
    assert cache.stats()["guard_rejections"] >= 1

    await cache.store(_body(REDIS_OK), {"id": "redis-ok"}, team_id="t", model="m", cost_usd=0.01)
    negation = await cache.lookup(_body(REDIS_NOT), team_id="t", model="m")
    assert not negation.hit
    assert "negation_mismatch" in negation.guard_rejections

    await cache.store(_body(PYTHON_LIST), {"id": "python"}, team_id="t", model="m", cost_usd=0.01)
    entity = await cache.lookup(_body(GO_LIST), team_id="t", model="m")
    assert not entity.hit
    assert "entity_mismatch" in entity.guard_rejections


@pytest.mark.asyncio
async def test_semantic_cache_still_hits_genuine_paraphrases() -> None:
    cache = SemanticCache(threshold=0.92, capacity=8, ttl_seconds=30)
    await cache.store(_body(PARAPHRASE_A), {"id": "para", "ok": True}, team_id="t", model="m", cost_usd=0.03)
    hit = await cache.lookup(_body(PARAPHRASE_B), team_id="t", model="m")
    assert hit.hit
    assert hit.similarity >= 0.92
    assert hit.payload == {"id": "para", "ok": True}
    exact = await cache.lookup(_body(COST_10), team_id="t", model="m")
    assert not exact.hit


def test_quality_heuristics_penalize_empty_refusal_truncation_and_invalid_json() -> None:
    body = {"messages": [{"role": "user", "content": "hello"}]}
    good = {"choices": [{"message": {"content": "hello from cascade"}, "finish_reason": "stop"}]}
    empty = {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}
    truncated = {"choices": [{"message": {"content": "partial answer"}, "finish_reason": "length"}]}
    refusal = {"choices": [{"message": {"content": "I cannot help with that request."}, "finish_reason": "stop"}]}
    json_body = {**body, "response_format": {"type": "json_object"}}
    bad_json = {"choices": [{"message": {"content": "not-json"}, "finish_reason": "stop"}]}
    good_json = {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]}
    assert score_response(body, good) == pytest.approx(1.0)
    assert score_response(body, empty) == 0.0
    assert score_response(body, truncated) < 0.8
    assert score_response(body, refusal) < 0.7
    assert score_response(json_body, bad_json) == 0.0
    assert score_response(json_body, good_json) == pytest.approx(1.0)
    blended = score_response(body, good, shadow_similarity=0.5)
    assert 0.5 < blended < 1.0
    assert score_response(body, empty, enabled=False) == 1.0


def test_quality_aware_reward_prefers_accurate_arms_over_cheap_wrong_ones() -> None:
    router = BanditRouter(
        BanditConfig(epsilon=0.0, explore_unseen=False, algorithm="ucb1", decay=1.0),
        rng=random.Random(3),
    )
    cheap = RouteTarget(provider="cheap", model="m", cost_weight=0.1)
    careful = RouteTarget(provider="careful", model="m", cost_weight=1.0)
    cheap_reward = router.reward(success=True, latency_ms=20, cost_weight=0.1, quality=0.1)
    careful_reward = router.reward(success=True, latency_ms=40, cost_weight=1.0, quality=0.95)
    assert careful_reward > cheap_reward
    for _ in range(20):
        router.observe(cheap, success=True, latency_ms=20, quality=0.1)
        router.observe(careful, success=True, latency_ms=40, quality=0.95)
    snapshot = {arm["key"]: arm for arm in router.snapshot().arms}
    assert snapshot["careful:m"]["quality_mean"] > snapshot["cheap:m"]["quality_mean"]
    from cascade.settings import RouteConfig

    route = RouteConfig(alias="bandit-adaptive", strategy="bandit", bandit_epsilon=0.0, targets=[cheap, careful])
    wins = sum(1 for _ in range(20) if router.order(route)[0].provider == "careful")
    assert wins >= 16


def test_feedback_revises_quality_without_extra_pulls() -> None:
    router = BanditRouter(BanditConfig(decay=1.0, epsilon=0.0))
    target = RouteTarget(provider="mock-primary", model="cascade-mock", cost_weight=1.0)
    reward = router.observe(target, success=True, latency_ms=20, quality=0.9)
    pulls_before = router.snapshot().pulls
    revised = router.revise_quality(
        target,
        success=True,
        latency_ms=20,
        cost_weight=1.0,
        previous_reward=reward,
        quality=0.2,
    )
    snapshot = router.snapshot()
    assert snapshot.pulls == pulls_before
    assert revised < reward
    assert snapshot.arms[0]["quality_samples"] == 2


def test_feedback_ledger_expires_and_updates() -> None:
    ledger = FeedbackLedger(capacity=2, ttl_seconds=60)
    target = RouteTarget(provider="p", model="m")
    ledger.remember(
        FeedbackRecord(
            request_id="req_1",
            target=target,
            success=True,
            latency_ms=10,
            cost_weight=1.0,
            quality=0.8,
            reward=0.7,
            created_at=0.0,
        )
    )
    # created_at=0 is older than ttl, so the record is purged on read.
    assert ledger.get("req_1") is None


@given(
    left_amount=st.integers(min_value=1, max_value=80),
    right_amount=st.integers(min_value=1, max_value=80),
)
@settings(max_examples=40, deadline=None)
def test_numeric_slot_guard_property(left_amount: int, right_amount: int) -> None:
    left = f"What is the total cost of 100 items at {left_amount} dollars each?"
    right = f"What is the total cost of 100 items at {right_amount} dollars each?"
    result = compare_slots(left, right)
    if left_amount == right_amount:
        assert result.ok
    else:
        assert not result.ok
        assert result.reason == "numeric_mismatch"


@given(flag=st.booleans())
@settings(max_examples=20, deadline=None)
def test_negation_polarity_property(flag: bool) -> None:
    positive = "Is Redis required for Cascade?"
    negative = "Is Redis not required for Cascade?"
    left = negative if flag else positive
    right = positive if flag else negative
    result = compare_slots(left, right)
    assert not result.ok
    assert result.reason == "negation_mismatch"
    assert extract_slots(positive).negation is False
    assert extract_slots(negative).negation is True


@given(language=st.sampled_from(["Python", "Go", "Rust", "Java"]))
@settings(max_examples=20, deadline=None)
def test_entity_swap_property(language: str) -> None:
    left = "Please write a short function that reverses a list in Python and explain each step carefully"
    right = f"Please write a short function that reverses a list in {language} and explain each step carefully"
    result = compare_slots(left, right)
    if language == "Python":
        assert result.ok
    else:
        assert not result.ok
        assert result.reason == "entity_mismatch"
