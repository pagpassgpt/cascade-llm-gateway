"""Admin API tests."""

from __future__ import annotations

from tests.conftest import ADMIN_HEADER, AUTH_HEADER


async def test_admin_requires_token(client) -> None:
    response = await client.get("/admin/status")
    assert response.status_code == 401
    bad = await client.get("/admin/status", headers={"Authorization": "Bearer nope"})
    assert bad.status_code == 403


async def test_admin_status_and_team_crud(client) -> None:
    status = await client.get("/admin/status", headers=ADMIN_HEADER)
    assert status.status_code == 200
    assert status.json()["teams"]
    created = await client.post(
        "/admin/teams",
        headers=ADMIN_HEADER,
        json={"name": "Research", "rpm": 30, "hard_budget_usd": 5, "soft_budget_usd": 2},
    )
    assert created.status_code == 201
    team_id = created.json()["id"]
    patched = await client.patch(
        f"/admin/teams/{team_id}",
        headers=ADMIN_HEADER,
        json={"rpm": 45},
    )
    assert patched.status_code == 200
    assert patched.json()["rpm"] == 45
    key = await client.post(
        "/admin/keys",
        headers=ADMIN_HEADER,
        json={"team_id": team_id, "name": "svc"},
    )
    assert key.status_code == 201
    secret = key.json()["key"]
    listed = await client.get("/admin/keys", headers=ADMIN_HEADER)
    assert listed.status_code == 200
    assert all("key" not in item for item in listed.json()["data"])
    models = await client.get("/v1/models", headers={"Authorization": f"Bearer {secret}"})
    assert models.status_code == 200
    disabled = await client.post(f"/admin/keys/{key.json()['id']}/disable", headers=ADMIN_HEADER)
    assert disabled.json()["disabled"] is True
    denied = await client.get("/v1/models", headers={"Authorization": f"Bearer {secret}"})
    assert denied.status_code == 403


async def test_routes_circuits_chaos_pricing(client) -> None:
    routes = await client.get("/admin/routes", headers=ADMIN_HEADER)
    assert routes.status_code == 200
    updated = await client.put(
        "/admin/routes",
        headers=ADMIN_HEADER,
        json={
            "alias": "custom",
            "strategy": "priority",
            "targets": [{"provider": "mock-secondary", "model": "cascade-mock"}],
        },
    )
    assert updated.status_code == 200
    chat = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={"model": "custom", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.5},
    )
    assert chat.status_code == 200
    assert chat.headers["X-Cascade-Provider"] == "mock-secondary"
    circuits = await client.get("/admin/circuits", headers=ADMIN_HEADER)
    assert circuits.status_code == 200
    reset = await client.post("/admin/circuits/reset", headers=ADMIN_HEADER, json={})
    assert reset.status_code == 200
    pricing = await client.get("/admin/pricing", headers=ADMIN_HEADER)
    assert pricing.json()["version"]
    requests = await client.get("/admin/requests", headers=ADMIN_HEADER)
    assert requests.status_code == 200
