"""Parametrized matrices for pricing, classification, cache keys, and PII."""

from __future__ import annotations

import pytest

from cascade.budget.pricing import DEFAULT_PRICES, PricingRegistry
from cascade.cache.response_cache import ResponseCache
from cascade.guardrails.pii import redact_text
from cascade.resilience.classify import classify_status
from cascade.store.memory import MemoryStore

MODELS = list(DEFAULT_PRICES)
TOKEN_PAIRS = [(p, c) for p in (0, 1, 8, 32, 128, 512, 2048, 8192) for c in (0, 1, 4, 16, 64, 256)]
STATUSES = list(range(200, 210)) + list(range(400, 430)) + list(range(500, 512))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(("prompt", "completion"), TOKEN_PAIRS)
def test_pricing_non_negative_and_monotonic(model: str, prompt: int, completion: int) -> None:
    registry = PricingRegistry()
    cost = registry.cost_usd(model, prompt, completion)
    assert cost >= 0
    more = registry.cost_usd(model, prompt + 10, completion + 10)
    assert more >= cost
    micro = registry.cost_micro(model, prompt, completion)
    assert micro >= 0


@pytest.mark.parametrize("status", STATUSES)
def test_status_classification_is_total(status: int) -> None:
    kind = classify_status(status)
    assert kind.value in {"success", "client", "auth", "retryable", "timeout", "cancelled"}
    if 200 <= status < 300:
        assert kind.value == "success"
    if status in {401, 403}:
        assert kind.value == "auth"
    if status in {429, 500, 502, 503, 504}:
        assert kind.value == "retryable"


EMAILS = [f"user{i}@example{i % 7}.com" for i in range(40)]
PHONES = [f"415-555-{i:04d}" for i in range(40)]
SSNS = [f"{100 + i:03d}-{(i % 90) + 10:02d}-{(i % 9000) + 1000:04d}" for i in range(40)]


@pytest.mark.parametrize("email", EMAILS)
@pytest.mark.parametrize("phone", PHONES[:10])
def test_pii_email_phone_matrix(email: str, phone: str) -> None:
    text = f"contact {email} or {phone} please"
    redacted, findings = redact_text(text)
    assert email not in redacted
    assert phone not in redacted
    assert findings


@pytest.mark.parametrize("ssn", SSNS)
def test_pii_ssn_matrix(ssn: str) -> None:
    redacted, findings = redact_text(f"ssn {ssn}")
    assert ssn not in redacted
    assert any(item.kind == "ssn" for item in findings)


@pytest.mark.parametrize("temp", [0, 0.0, 0.1, 0.7, 1.0, 1.5])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("n", list(range(20)))
def test_cache_eligibility_and_key_stability(temp: float, stream: bool, enabled: bool, n: int) -> None:
    cache = ResponseCache(MemoryStore())
    body = {
        "model": f"m{n}",
        "messages": [{"role": "user", "content": f"hello {n}"}],
        "temperature": temp,
    }
    eligible = cache.eligible(body, stream=stream, cache_enabled=enabled)
    if stream or not enabled or float(temp) != 0.0:
        assert eligible is False
    else:
        assert eligible is True
    assert cache.key_for(body, team_id="team_demo") == cache.key_for(
        {
            "temperature": temp,
            "messages": [{"role": "user", "content": f"hello {n}"}],
            "model": f"m{n}",
        },
        team_id="team_demo",
    )
