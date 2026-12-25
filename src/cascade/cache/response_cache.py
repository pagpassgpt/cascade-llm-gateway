"""Exact-match response cache with deterministic request hashing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from cascade.hashing import cache_digest
from cascade.store.base import Store

CACHEABLE_FIELDS = (
    "model",
    "messages",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "tools",
    "tool_choice",
    "seed",
    "response_format",
    "n",
)


@dataclass(frozen=True)
class CacheLookup:
    hit: bool
    key: str
    payload: dict[str, Any] | None = None
    saved_usd: float = 0.0


class ResponseCache:
    def __init__(self, store: Store, default_ttl: int = 300) -> None:
        self.store = store
        self.default_ttl = default_ttl

    def normalize(self, body: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = {}
        for field in CACHEABLE_FIELDS:
            if field in body and body[field] is not None:
                normalized[field] = body[field]
        if "temperature" not in normalized:
            normalized["temperature"] = 1.0
        return normalized

    def key_for(self, body: dict[str, Any], *, kind: str = "chat", team_id: str) -> str:
        return cache_digest({"kind": kind, "team": team_id, "body": self.normalize(body)})

    def eligible(self, body: dict[str, Any], *, stream: bool, cache_enabled: bool) -> bool:
        if stream or not cache_enabled:
            return False
        temperature = body.get("temperature", 1.0)
        if temperature is None:
            temperature = 1.0
        # Exact-match cache is only safe for deterministic generations.
        return float(temperature) == 0.0

    async def lookup(self, body: dict[str, Any], *, kind: str = "chat", team_id: str) -> CacheLookup:
        key = self.key_for(body, kind=kind, team_id=team_id)
        raw = await self.store.cache_get(key)
        if raw is None:
            return CacheLookup(hit=False, key=key)
        payload = json.loads(raw.decode("utf-8"))
        saved = float(payload.get("_cascade_cost_usd", 0.0))
        return CacheLookup(hit=True, key=key, payload=payload, saved_usd=saved)

    async def store_response(
        self,
        key: str,
        payload: dict[str, Any],
        *,
        ttl_seconds: int | None = None,
        cost_usd: float = 0.0,
    ) -> None:
        to_store = dict(payload)
        to_store["_cascade_cost_usd"] = cost_usd
        encoded = json.dumps(to_store, separators=(",", ":")).encode("utf-8")
        await self.store.cache_set(key, encoded, ttl_seconds or self.default_ttl)

    def strip_internal(self, payload: dict[str, Any]) -> dict[str, Any]:
        cleaned = dict(payload)
        cleaned.pop("_cascade_cost_usd", None)
        return cleaned
