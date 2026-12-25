"""End-to-end coverage for semantic guards and quality feedback."""

from __future__ import annotations

from tests.conftest import ADMIN_HEADER, AUTH_HEADER

COST_10 = "What is the total cost of 100 items at 10 dollars each?"
COST_20 = "What is the total cost of 100 items at 20 dollars each?"
PARAPHRASE_A = "Describe how the Cascade gateway handles retries, budgets, and streaming for production traffic"
PARAPHRASE_B = "Please describe how the Cascade gateway handles retries, budgets, and streaming for production traffic"


async def test_semantic_guard_blocks_false_positive_cost_prompts(client) -> None:
    first = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={"model": "cascade-mock", "messages": [{"role": "user", "content": COST_10}], "temperature": 0},
    )
    assert first.status_code == 200
    second = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={"model": "cascade-mock", "messages": [{"role": "user", "content": COST_20}], "temperature": 0},
    )
    assert second.status_code == 200
    assert second.headers["X-Cascade-Cache"] == "MISS"
    assert second.headers["X-Cascade-Provider"] != "semantic-cache"
    metrics = await client.get("/metrics")
    assert "cascade_semantic_cache_guard_rejections_total" in metrics.text
    assert 'reason="numeric_mismatch"' in metrics.text


async def test_semantic_paraphrase_still_hits(client) -> None:
    first = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={"model": "cascade-mock", "messages": [{"role": "user", "content": PARAPHRASE_A}], "temperature": 0},
    )
    assert first.status_code == 200
    second = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={"model": "cascade-mock", "messages": [{"role": "user", "content": PARAPHRASE_B}], "temperature": 0},
    )
    assert second.status_code == 200
    assert second.headers["X-Cascade-Provider"] == "semantic-cache"


async def test_feedback_updates_bandit_quality(client) -> None:
    upsert = await client.put(
        "/admin/routes",
        headers=ADMIN_HEADER,
        json={
            "alias": "bandit-adaptive",
            "strategy": "bandit",
            "bandit_algorithm": "ucb1",
            "bandit_epsilon": 0.0,
            "targets": [
                {"provider": "mock-primary", "model": "cascade-mock", "cost_weight": 1.0},
                {"provider": "mock-secondary", "model": "cascade-mock", "cost_weight": 0.4},
            ],
        },
    )
    assert upsert.status_code == 200
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "bandit-adaptive",
            "messages": [{"role": "user", "content": "quality feedback probe"}],
            "temperature": 0.3,
        },
    )
    assert response.status_code == 200
    request_id = response.headers["X-Request-Id"]
    before = await client.get("/admin/bandit", headers=ADMIN_HEADER)
    assert before.status_code == 200
    assert any("quality_mean" in arm for arm in before.json()["arms"])
    feedback = await client.post(
        "/v1/feedback",
        headers=AUTH_HEADER,
        json={"request_id": request_id, "score": 0.15},
    )
    assert feedback.status_code == 200
    payload = feedback.json()
    assert payload["request_id"] == request_id
    assert payload["score"] == 0.15
    after = await client.get("/admin/bandit", headers=ADMIN_HEADER)
    qualities = [arm["quality_mean"] for arm in after.json()["arms"]]
    assert qualities
    metrics = await client.get("/metrics")
    assert "cascade_bandit_arm_quality" in metrics.text
    missing = await client.post("/v1/feedback", headers=AUTH_HEADER, json={"request_id": "missing", "score": 0.5})
    assert missing.status_code == 404
    bad = await client.post("/v1/feedback", headers=AUTH_HEADER, json={"request_id": request_id, "score": 1.5})
    assert bad.status_code == 422
