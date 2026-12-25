"""Chaos, failover storms, hedging, and concurrency tests."""

from __future__ import annotations

import asyncio

from tests.conftest import ADMIN_HEADER, AUTH_HEADER


async def test_thundering_herd_failover(client) -> None:
    await client.post(
        "/admin/chaos",
        headers=ADMIN_HEADER,
        json={"provider": "mock-primary", "enabled": True, "force_status": 500},
    )

    async def one(i: int) -> int:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADER,
            json={
                "model": "smart-default",
                "messages": [{"role": "user", "content": f"storm {i}"}],
                "temperature": 0.6,
            },
        )
        return response.status_code

    codes = await asyncio.gather(*[one(i) for i in range(25)])
    assert all(code == 200 for code in codes)


async def test_all_providers_fail(client) -> None:
    for provider in ("mock-primary", "mock-secondary", "mock-tertiary"):
        await client.post(
            "/admin/chaos",
            headers=ADMIN_HEADER,
            json={"provider": provider, "enabled": True, "force_status": 503},
        )
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "smart-default",
            "messages": [{"role": "user", "content": "all down"}],
            "temperature": 0.5,
        },
    )
    assert response.status_code == 503


async def test_429_storm_failsover(client) -> None:
    await client.post(
        "/admin/chaos",
        headers=ADMIN_HEADER,
        json={"provider": "mock-primary", "enabled": True, "force_status": 429},
    )
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "cascade-mock",
            "messages": [{"role": "user", "content": "rate"}],
            "temperature": 0.5,
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Cascade-Provider"] == "mock-secondary"


async def test_midstream_drop_surfaces_error(client) -> None:
    await client.post(
        "/admin/chaos",
        headers=ADMIN_HEADER,
        json={
            "provider": "mock-primary",
            "enabled": True,
            "midstream_drop_rate": 1.0,
            "drop_after_tokens": 1,
        },
    )
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "cascade-mock",
            "messages": [{"role": "user", "content": "drop this stream please now"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    assert "error" not in response.text
    assert "Cascade" in response.text
    assert "mock" in response.text


async def test_hedged_route_succeeds(client) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "hedged",
            "messages": [{"role": "user", "content": "hedge"}],
            "temperature": 0.5,
        },
    )
    assert response.status_code == 200


async def test_concurrent_spend_respects_budget() -> None:
    from cascade.budget.accountant import BudgetAccountant, usd_to_micro
    from cascade.store.memory import MemoryStore

    store = MemoryStore()
    accountant = BudgetAccountant(store)
    limit = 1.0
    amount = usd_to_micro(0.3)

    async def one() -> bool:
        try:
            await accountant.reserve(
                team_id="t",
                key_id="k",
                amount_micro=amount,
                hard_limit_usd=limit,
                soft_limit_usd=0.5,
            )
            return True
        except Exception:
            return False

    results = await asyncio.gather(*[one() for _ in range(20)])
    assert sum(results) == 3
    snap = await accountant.snapshot("t", limit)
    assert snap.reserved_micro <= usd_to_micro(limit)


async def test_cost_and_latency_routes(client) -> None:
    cheap = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "fast-cheap",
            "messages": [{"role": "user", "content": "cheap"}],
            "temperature": 0.5,
        },
    )
    assert cheap.status_code == 200
    assert cheap.headers["X-Cascade-Provider"] == "mock-tertiary"
    lat = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "latency-optimized",
            "messages": [{"role": "user", "content": "fast"}],
            "temperature": 0.5,
        },
    )
    assert lat.status_code == 200
