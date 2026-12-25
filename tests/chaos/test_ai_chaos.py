"""Chaos and concurrency drills for mid-stream recovery, bandits, and coalescing."""

from __future__ import annotations

import asyncio

from tests.conftest import ADMIN_HEADER, AUTH_HEADER


async def test_midstream_drop_recovers_under_concurrency(client) -> None:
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

    async def one(index: int) -> str:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADER,
            json={
                "model": "cascade-mock",
                "messages": [{"role": "user", "content": f"recover stream {index} please"}],
                "stream": True,
            },
        )
        assert response.status_code == 200
        return response.text

    bodies = await asyncio.gather(*[one(i) for i in range(6)])
    assert all("data: [DONE]" in body for body in bodies)
    assert all("error" not in body for body in bodies)


async def test_bandit_survives_primary_outage(client) -> None:
    await client.put(
        "/admin/routes",
        headers=ADMIN_HEADER,
        json={
            "alias": "bandit-chaos",
            "strategy": "bandit",
            "bandit_epsilon": 0.0,
            "targets": [
                {"provider": "mock-primary", "model": "cascade-mock"},
                {"provider": "mock-secondary", "model": "cascade-mock"},
            ],
        },
    )
    await client.post(
        "/admin/chaos",
        headers=ADMIN_HEADER,
        json={"provider": "mock-primary", "enabled": True, "force_status": 503},
    )
    codes = []
    for index in range(6):
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADER,
            json={
                "model": "bandit-chaos",
                "messages": [{"role": "user", "content": f"bandit chaos {index}"}],
                "temperature": 0.5,
            },
        )
        codes.append(response.status_code)
    assert codes.count(200) == 6
