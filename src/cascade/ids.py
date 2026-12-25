"""Identifier helpers."""

from __future__ import annotations

import secrets
import uuid


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex}"


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def new_virtual_key() -> str:
    return f"ck_live_{secrets.token_urlsafe(24)}"


def key_prefix(raw: str) -> str:
    if len(raw) <= 12:
        return raw
    return raw[:12]
