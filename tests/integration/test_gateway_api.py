"""End-to-end gateway API tests."""

from __future__ import annotations

from tests.conftest import ADMIN_HEADER, AUTH_HEADER


async def test_health_ready_metrics_ui(client) -> None:
    health = await client.get("/health")
    assert health.status_code == 200
    ready = await client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["store"] is True
    metrics = await client.get("/metrics")
    assert metrics.status_code == 200
    assert "cascade_requests_total" in metrics.text or "cascade_inflight" in metrics.text
    ui = await client.get("/ui")
    assert ui.status_code == 200
    assert "Control Plane" in ui.text


async def test_chat_completion_and_headers(client) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "smart-default",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"]
    assert response.headers["X-Cascade-Provider"] == "mock-primary"
    assert "X-RateLimit-Limit-Requests" in response.headers
    assert "X-Request-Id" in response.headers


async def test_cache_hit_on_repeat(client) -> None:
    payload = {
        "model": "cascade-mock",
        "messages": [{"role": "user", "content": "cache me"}],
        "temperature": 0,
    }
    first = await client.post("/v1/chat/completions", headers=AUTH_HEADER, json=payload)
    second = await client.post("/v1/chat/completions", headers=AUTH_HEADER, json=payload)
    assert first.status_code == 200
    assert second.status_code == 200
    assert second.headers["X-Cascade-Cache"] == "HIT"
    assert first.json()["choices"][0]["message"]["content"] == second.json()["choices"][0]["message"]["content"]


async def test_streaming_sse(client) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "cascade-mock",
            "messages": [{"role": "user", "content": "stream please"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "data: " in response.text
    assert "data: [DONE]" in response.text


async def test_embeddings_and_models(client) -> None:
    models = await client.get("/v1/models", headers=AUTH_HEADER)
    assert models.status_code == 200
    ids = {item["id"] for item in models.json()["data"]}
    assert "smart-default" in ids
    embed = await client.post(
        "/v1/embeddings",
        headers=AUTH_HEADER,
        json={"model": "cascade-mock", "input": ["alpha", "beta"]},
    )
    assert embed.status_code == 200
    assert len(embed.json()["data"]) == 2
    assert len(embed.json()["data"][0]["embedding"]) == 8


async def test_auth_required(client) -> None:
    response = await client.post(
        "/v1/chat/completions",
        json={"model": "cascade-mock", "messages": [{"role": "user", "content": "x"}]},
    )
    assert response.status_code == 401


async def test_failover_when_primary_fails(client, app) -> None:
    chaos = await client.post(
        "/admin/chaos",
        headers=ADMIN_HEADER,
        json={"provider": "mock-primary", "enabled": True, "force_status": 503},
    )
    assert chaos.status_code == 200
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "smart-default",
            "messages": [{"role": "user", "content": "failover"}],
            "temperature": 0.7,
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Cascade-Provider"] == "mock-secondary"
    assert int(response.headers["X-Cascade-Failovers"]) >= 1


async def test_client_error_does_not_failover(client) -> None:
    await client.post(
        "/admin/chaos",
        headers=ADMIN_HEADER,
        json={"provider": "mock-primary", "enabled": True, "force_status": 400},
    )
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "smart-default",
            "messages": [{"role": "user", "content": "bad"}],
            "temperature": 0.4,
        },
    )
    assert response.status_code == 400


async def test_pii_redacted_before_upstream(client) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "cascade-mock",
            "messages": [{"role": "user", "content": "email me at hidden@example.com"}],
            "temperature": 0.3,
        },
    )
    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert "hidden@example.com" not in content
    assert "REDACTED_EMAIL" in content


async def test_tool_calling_passthrough(client) -> None:
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "cascade-mock",
            "messages": [{"role": "user", "content": "please use the tool"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }
            ],
            "tool_choice": "auto",
            "temperature": 0.2,
        },
    )
    assert response.status_code == 200
    message = response.json()["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == "lookup"
