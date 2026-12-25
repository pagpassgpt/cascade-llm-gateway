"""Classify upstream failures as retryable, client, or auth errors."""

from __future__ import annotations

from enum import StrEnum

import httpx

from cascade.errors import ProviderError


class ErrorClass(StrEnum):
    SUCCESS = "success"
    CLIENT = "client"
    AUTH = "auth"
    RETRYABLE = "retryable"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


RETRYABLE_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}
CLIENT_STATUSES = {400, 404, 405, 413, 415, 422}
AUTH_STATUSES = {401, 403}


def classify_status(status: int) -> ErrorClass:
    if 200 <= status < 300:
        return ErrorClass.SUCCESS
    if status in AUTH_STATUSES:
        return ErrorClass.AUTH
    if status in CLIENT_STATUSES:
        return ErrorClass.CLIENT
    if status in RETRYABLE_STATUSES or status >= 500:
        return ErrorClass.RETRYABLE
    if 400 <= status < 500:
        return ErrorClass.CLIENT
    return ErrorClass.RETRYABLE


def classify_exception(exc: BaseException) -> ErrorClass:
    if isinstance(exc, ProviderError):
        if exc.upstream_status is not None:
            return classify_status(exc.upstream_status)
        return ErrorClass.RETRYABLE if exc.retryable else ErrorClass.CLIENT
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return ErrorClass.TIMEOUT
    if isinstance(exc, (httpx.ConnectError, httpx.NetworkError, httpx.RemoteProtocolError)):
        return ErrorClass.RETRYABLE
    if isinstance(exc, httpx.HTTPStatusError):
        return classify_status(exc.response.status_code)
    name = type(exc).__name__
    if name in {"CancelledError"}:
        return ErrorClass.CANCELLED
    return ErrorClass.RETRYABLE


def is_retryable(kind: ErrorClass) -> bool:
    return kind in {ErrorClass.RETRYABLE, ErrorClass.TIMEOUT, ErrorClass.AUTH}


def trips_circuit(kind: ErrorClass) -> bool:
    return kind in {ErrorClass.RETRYABLE, ErrorClass.TIMEOUT, ErrorClass.AUTH}


def should_failover(kind: ErrorClass) -> bool:
    return kind in {ErrorClass.RETRYABLE, ErrorClass.TIMEOUT, ErrorClass.AUTH}
