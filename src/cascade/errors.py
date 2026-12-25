"""Gateway error types and OpenAI-compatible error payloads."""

from __future__ import annotations

from typing import Any


class CascadeError(Exception):
    """Base error with an HTTP status and OpenAI-style payload."""

    status_code: int = 500
    error_type: str = "server_error"
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        code: str | None = None,
        headers: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_type is not None:
            self.error_type = error_type
        if code is not None:
            self.code = code
        self.headers = headers or {}
        self.extra = extra or {}

    def to_payload(self) -> dict[str, Any]:
        error: dict[str, Any] = {
            "message": self.message,
            "type": self.error_type,
            "code": self.code,
        }
        error.update(self.extra)
        return {"error": error}


class AuthError(CascadeError):
    status_code = 401
    error_type = "invalid_request_error"
    code = "invalid_api_key"


class ForbiddenError(CascadeError):
    status_code = 403
    error_type = "invalid_request_error"
    code = "forbidden"


class NotFoundError(CascadeError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "not_found"


class ValidationError(CascadeError):
    status_code = 400
    error_type = "invalid_request_error"
    code = "invalid_request"


class RateLimitError(CascadeError):
    status_code = 429
    error_type = "rate_limit_error"
    code = "rate_limit_exceeded"


class BudgetExceededError(CascadeError):
    status_code = 402
    error_type = "insufficient_quota"
    code = "budget_exceeded"


class GuardrailError(CascadeError):
    status_code = 400
    error_type = "invalid_request_error"
    code = "guardrail_violation"


class ProviderError(CascadeError):
    status_code = 502
    error_type = "upstream_error"
    code = "provider_error"

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int = 502,
        retryable: bool = True,
        upstream_status: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            extra={"provider": provider, "retryable": retryable},
        )
        self.provider = provider
        self.retryable = retryable
        self.upstream_status = upstream_status
        if headers:
            self.headers = headers


class AllProvidersFailedError(CascadeError):
    status_code = 503
    error_type = "upstream_error"
    code = "all_providers_failed"


class CircuitOpenError(CascadeError):
    status_code = 503
    error_type = "upstream_error"
    code = "circuit_open"
