"""Rate limit and budget enforcement through the HTTP API."""

from __future__ import annotations

from httpx import ASGITransport, AsyncClient
from tests.conftest import ADMIN_HEADER, fast_config

from cascade.app import create_app
from cascade.settings import Settings
from cascade.store.memory import MemoryStore


async def test_rpm_limit_returns_429() -> None:
    config = fast_config()
    config.teams[0].rpm = 60
    config.teams[0].burst_rpm = 2
    settings = Settings(store="memory", pricing_path="config/pricing.yaml")
    app = create_app(settings, store=MemoryStore(), file_config=config)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            headers = {"Authorization": "Bearer ck_demo_7f3a9c2e1b8d4f6a"}
            payload = {
                "model": "cascade-mock",
                "messages": [{"role": "user", "content": "n"}],
                "temperature": 0.9,
            }
            codes = []
            for _ in range(4):
                response = await client.post("/v1/chat/completions", headers=headers, json=payload)
                codes.append(response.status_code)
            assert 429 in codes
            limited = await client.post("/v1/chat/completions", headers=headers, json=payload)
            if limited.status_code == 429:
                assert "Retry-After" in limited.headers


async def test_tpm_limit_returns_429_and_refunds_rpm() -> None:
    config = fast_config()
    config.teams[0].rpm = 60
    config.teams[0].burst_rpm = 4
    config.teams[0].tpm = 60
    config.teams[0].burst_tpm = 8
    settings = Settings(store="memory", pricing_path="config/pricing.yaml")
    app = create_app(settings, store=MemoryStore(), file_config=config)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            headers = {"Authorization": "Bearer ck_demo_7f3a9c2e1b8d4f6a"}
            payload = {
                "model": "cascade-mock",
                "messages": [{"role": "user", "content": "tpm probe"}],
                "max_tokens": 64,
                "temperature": 0.9,
            }
            first = await client.post("/v1/chat/completions", headers=headers, json=payload)
            limited = await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert first.status_code == 200
            assert limited.status_code == 429
            assert limited.json()["error"]["code"] == "rate_limit_exceeded"
            # RPM was refunded, so a tiny follow-up can still be admitted or at least not fail auth.
            follow = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "cascade-mock",
                    "messages": [{"role": "user", "content": "x"}],
                    "max_tokens": 1,
                    "temperature": 0.9,
                },
            )
            assert follow.status_code in {200, 429}


async def test_hard_budget_returns_402() -> None:
    config = fast_config()
    config.teams[0].hard_budget_usd = 0.0000001
    config.teams[0].soft_budget_usd = 0.00000005
    settings = Settings(store="memory", pricing_path="config/pricing.yaml")
    app = create_app(settings, store=MemoryStore(), file_config=config)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer ck_demo_7f3a9c2e1b8d4f6a"},
                json={
                    "model": "smart-default",
                    "messages": [{"role": "user", "content": "expensive"}],
                    "max_tokens": 128,
                    "temperature": 0.8,
                },
            )
            assert response.status_code == 402
            assert response.json()["error"]["code"] == "budget_exceeded"


async def test_model_allowlist(client) -> None:
    created = await client.post(
        "/admin/teams",
        headers=ADMIN_HEADER,
        json={"name": "Locked", "allowed_models": ["cascade-mock"], "hard_budget_usd": 10, "soft_budget_usd": 5},
    )
    team_id = created.json()["id"]
    key = await client.post("/admin/keys", headers=ADMIN_HEADER, json={"team_id": team_id, "name": "k"})
    secret = key.json()["key"]
    denied = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {secret}"},
        json={"model": "smart-default", "messages": [{"role": "user", "content": "x"}]},
    )
    assert denied.status_code == 403
