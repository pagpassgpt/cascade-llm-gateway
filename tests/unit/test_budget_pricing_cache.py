"""Budget, pricing, cache, keys, and routing policy tests."""

from __future__ import annotations

import pytest

from cascade.auth.keys import KeyService
from cascade.budget.accountant import BudgetAccountant, usd_to_micro
from cascade.budget.pricing import PricingRegistry
from cascade.budget.tokens import estimate_prompt_tokens, estimate_tokens_from_text
from cascade.cache.response_cache import ResponseCache
from cascade.errors import AuthError, BudgetExceededError
from cascade.hashing import cache_digest
from cascade.routing.policies import order_targets
from cascade.settings import RouteConfig, RouteTarget
from cascade.store.memory import MemoryStore


async def test_budget_reserve_and_reconcile() -> None:
    store = MemoryStore()
    accountant = BudgetAccountant(store)
    reservation = await accountant.reserve(
        team_id="t1",
        key_id="k1",
        amount_micro=usd_to_micro(1.0),
        hard_limit_usd=2.0,
        soft_limit_usd=1.0,
    )
    snap = await accountant.snapshot("t1", 2.0)
    assert snap.reserved_micro == usd_to_micro(1.0)
    recon = await accountant.reconcile(reservation, usd_to_micro(0.25))
    assert recon.snapshot.spent_micro == usd_to_micro(0.25)
    assert recon.snapshot.reserved_micro == 0
    assert recon.crossed_soft_budget is False


async def test_hard_budget_rejects() -> None:
    store = MemoryStore()
    accountant = BudgetAccountant(store)
    await accountant.reserve(
        team_id="t1",
        key_id="k1",
        amount_micro=usd_to_micro(1.5),
        hard_limit_usd=2.0,
        soft_limit_usd=1.0,
    )
    with pytest.raises(BudgetExceededError):
        await accountant.reserve(
            team_id="t1",
            key_id="k1",
            amount_micro=usd_to_micro(1.0),
            hard_limit_usd=2.0,
            soft_limit_usd=1.0,
        )


def test_pricing_registry() -> None:
    registry = PricingRegistry.from_yaml("config/pricing.yaml")
    cost = registry.cost_usd("gpt-4o-mini", 1_000_000, 1_000_000)
    assert cost == pytest.approx(0.75)
    assert registry.get("missing-model").model == "*"


def test_token_estimates() -> None:
    assert estimate_tokens_from_text("") == 0
    assert estimate_tokens_from_text("abcd") == 1
    messages = [{"role": "user", "content": "hello world"}]
    assert estimate_prompt_tokens(messages) > 1


async def test_cache_roundtrip() -> None:
    store = MemoryStore()
    cache = ResponseCache(store, default_ttl=30)
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
    assert cache.eligible(body, stream=False, cache_enabled=True)
    assert not cache.eligible(body, stream=True, cache_enabled=True)
    lookup = await cache.lookup(body, team_id="team_a")
    assert lookup.hit is False
    await cache.store_response(lookup.key, {"id": "1", "ok": True}, cost_usd=0.01)
    hit = await cache.lookup(body, team_id="team_a")
    assert hit.hit is True
    assert hit.saved_usd == pytest.approx(0.01)
    other = await cache.lookup(body, team_id="team_b")
    assert other.hit is False
    assert cache.key_for(body, team_id="team_a") == cache.key_for(dict(body), team_id="team_a")
    assert cache.key_for(body, team_id="team_a") != cache.key_for(body, team_id="team_b")
    assert cache_digest({"a": 1, "b": 2}) == cache_digest({"b": 2, "a": 1})


async def test_virtual_keys_hashed() -> None:
    store = MemoryStore()
    keys = KeyService(store)
    record, secret = await keys.create(team_id="team_demo", name="demo", raw_key="ck_test_secret_value")
    assert record.key_hash != secret
    principal = await keys.authenticate(secret)
    assert principal.team_id == "team_demo"
    with pytest.raises(AuthError):
        await keys.authenticate("wrong")
    stored = await store.hash_get(keys.HASH_INDEX, record.key_hash)
    assert stored is not None
    assert secret not in stored


def test_route_ordering() -> None:
    route = RouteConfig(
        alias="x",
        strategy="cost",
        targets=[
            RouteTarget(provider="b", model="m", cost_weight=2),
            RouteTarget(provider="a", model="m", cost_weight=0.5),
        ],
    )
    ordered = order_targets(route)
    assert ordered[0].provider == "a"
    latency_route = route.model_copy(update={"strategy": "latency"})
    ordered_lat = order_targets(latency_route, latency_ms={"b": 10, "a": 40})
    assert ordered_lat[0].provider == "b"
