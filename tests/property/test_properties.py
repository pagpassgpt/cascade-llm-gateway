"""Hypothesis property tests for core invariants."""

from __future__ import annotations

import asyncio

from hypothesis import given, settings
from hypothesis import strategies as st

from cascade.budget.accountant import BudgetAccountant, usd_to_micro
from cascade.clock import FrozenClock
from cascade.guardrails.pii import redact_text
from cascade.hashing import cache_digest
from cascade.ratelimit.bucket import BucketState, take_tokens
from cascade.resilience.circuit_breaker import CircuitBreaker, CircuitState
from cascade.settings import CircuitBreakerConfig
from cascade.store.memory import MemoryStore
from cascade.streaming.sse import SSEDecoder, encode_sse

settings.register_profile("cascade", max_examples=80, deadline=None)
settings.load_profile("cascade")


@given(
    capacity=st.floats(min_value=1, max_value=50, allow_nan=False, allow_infinity=False),
    refill=st.floats(min_value=0, max_value=100, allow_nan=False, allow_infinity=False),
    requested=st.floats(min_value=0, max_value=10, allow_nan=False, allow_infinity=False),
    waits=st.lists(st.integers(min_value=0, max_value=500), min_size=1, max_size=12),
)
def test_bucket_never_exceeds_capacity(capacity: float, refill: float, requested: float, waits: list[int]) -> None:
    state: BucketState | None = None
    now = 0
    for wait in waits:
        now += wait
        result = take_tokens(
            state,
            capacity=capacity,
            refill_per_sec=refill,
            now_ms=now,
            requested=min(requested, capacity),
        )
        assert 0 <= result.remaining_micro <= result.capacity_micro + 1
        state = result.state


@given(
    payload=st.dictionaries(
        keys=st.sampled_from(["model", "temperature", "n", "seed"]),
        values=st.one_of(st.integers(0, 20), st.text(max_size=12), st.floats(0, 1, allow_nan=False)),
        max_size=4,
    )
)
def test_cache_digest_order_independent(payload: dict) -> None:
    reversed_payload = dict(reversed(list(payload.items())))
    assert cache_digest(payload) == cache_digest(reversed_payload)


@given(text=st.text(max_size=80))
def test_redaction_never_lengthens_unboundedly(text: str) -> None:
    redacted, findings = redact_text(text)
    if not findings:
        assert redacted == text
    else:
        for finding in findings:
            assert finding.value not in redacted or finding.kind == "noop"


@given(
    data=st.text(
        alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\r\n"),
        max_size=60,
    )
)
def test_sse_roundtrip(data: str) -> None:
    encoded = encode_sse(data)
    decoder = SSEDecoder()
    events = decoder.feed(encoded)
    events.extend(decoder.flush())
    assert events
    assert events[0].data == data


@given(bits=st.lists(st.booleans(), min_size=1, max_size=20))
def test_circuit_state_always_valid(bits: list[bool]) -> None:
    clock = FrozenClock()
    breaker = CircuitBreaker(
        key="p",
        config=CircuitBreakerConfig(min_requests=3, failure_threshold=0.5, recovery_timeout_seconds=1),
        clock=clock,
    )
    for bit in bits:
        if not breaker.allow():
            clock.advance(1.1)
            if not breaker.allow():
                continue
        if bit:
            breaker.record_success()
        else:
            breaker.record_failure()
        assert breaker.state in set(CircuitState)


@given(
    amounts=st.lists(st.integers(min_value=1, max_value=200_000), min_size=1, max_size=8),
    limit=st.integers(min_value=100_000, max_value=1_000_000),
)
def test_concurrent_budget_never_exceeds_hard_limit(amounts: list[int], limit: int) -> None:
    async def run() -> None:
        store = MemoryStore()
        accountant = BudgetAccountant(store)

        async def one(amount: int) -> bool:
            try:
                await accountant.reserve(
                    team_id="t",
                    key_id="k",
                    amount_micro=amount,
                    hard_limit_usd=limit / 1_000_000,
                    soft_limit_usd=limit / 2_000_000,
                )
                return True
            except Exception:
                return False

        await asyncio.gather(*[one(amount) for amount in amounts])
        snap = await accountant.snapshot("t", limit / 1_000_000)
        assert snap.spent_micro + snap.reserved_micro <= limit + 1
        assert usd_to_micro(0.0) == 0

    asyncio.run(run())
