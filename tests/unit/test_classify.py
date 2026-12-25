"""Error classification tests."""

from __future__ import annotations

import httpx
import pytest

from cascade.errors import ProviderError
from cascade.resilience.classify import (
    ErrorClass,
    classify_exception,
    classify_status,
    should_failover,
    trips_circuit,
)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (200, ErrorClass.SUCCESS),
        (201, ErrorClass.SUCCESS),
        (400, ErrorClass.CLIENT),
        (401, ErrorClass.AUTH),
        (403, ErrorClass.AUTH),
        (404, ErrorClass.CLIENT),
        (422, ErrorClass.CLIENT),
        (429, ErrorClass.RETRYABLE),
        (500, ErrorClass.RETRYABLE),
        (502, ErrorClass.RETRYABLE),
        (503, ErrorClass.RETRYABLE),
        (504, ErrorClass.RETRYABLE),
        (418, ErrorClass.CLIENT),
    ],
)
def test_classify_status(status: int, expected: ErrorClass) -> None:
    assert classify_status(status) == expected


def test_timeout_and_network() -> None:
    assert classify_exception(TimeoutError()) == ErrorClass.TIMEOUT
    assert classify_exception(httpx.ConnectError("boom")) == ErrorClass.RETRYABLE
    err = ProviderError("x", provider="p", retryable=False, upstream_status=400)
    assert classify_exception(err) == ErrorClass.CLIENT


def test_failover_policy() -> None:
    assert should_failover(ErrorClass.RETRYABLE)
    assert should_failover(ErrorClass.AUTH)
    assert not should_failover(ErrorClass.CLIENT)
    assert trips_circuit(ErrorClass.TIMEOUT)
    assert not trips_circuit(ErrorClass.CLIENT)
