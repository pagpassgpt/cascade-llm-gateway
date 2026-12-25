"""Admin token checks."""

from __future__ import annotations

from cascade.errors import AuthError, ForbiddenError
from cascade.hashing import constant_time_equals


def extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    return token.strip()


def require_admin(authorization: str | None, admin_token: str) -> None:
    token = extract_bearer(authorization)
    if token is None:
        raise AuthError("missing admin token")
    if not constant_time_equals(token, admin_token):
        raise ForbiddenError("invalid admin token")
