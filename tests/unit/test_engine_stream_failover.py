"""Stream failover and circuit-open paths."""

from __future__ import annotations

from tests.conftest import ADMIN_HEADER, AUTH_HEADER


async def test_stream_failover_before_first_token(client) -> None:
    await client.post(
        "/admin/chaos",
        headers=ADMIN_HEADER,
        json={"provider": "mock-primary", "enabled": True, "force_status": 503},
    )
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "cascade-mock",
            "messages": [{"role": "user", "content": "stream failover"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    assert "Cascade" in response.text
    assert "error" not in response.text


async def test_circuits_open_after_repeated_failures(client, app) -> None:
    circuits = app.state.runtime.engine.circuits
    for _ in range(6):
        await circuits.record_failure("mock-primary:cascade-mock")
        await circuits.record_failure("mock-secondary:cascade-mock")
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "cascade-mock",
            "messages": [{"role": "user", "content": "open"}],
            "temperature": 0.4,
        },
    )
    assert response.status_code == 503
    await client.post("/admin/circuits/reset", headers=ADMIN_HEADER, json={})
    recovered = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "cascade-mock",
            "messages": [{"role": "user", "content": "recovered"}],
            "temperature": 0.4,
        },
    )
    assert recovered.status_code == 200
