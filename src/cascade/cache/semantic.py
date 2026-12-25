"""Semantic response cache with a deterministic local embedding encoder."""

from __future__ import annotations

import asyncio
import hashlib
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Protocol

from cascade.budget.tokens import message_text
from cascade.cache.invariants import compare_slots


class EmbeddingEncoder(Protocol):
    def encode(self, text: str) -> list[float]: ...


class AsyncEmbeddingEncoder(Protocol):
    async def encode_async(self, text: str) -> list[float]: ...


class LocalNgramEncoder:
    """Hashed character n-gram projection. Deterministic and dependency-free."""

    def __init__(self, dim: int = 64, ngram: int = 3) -> None:
        self.dim = max(8, dim)
        self.ngram = max(2, ngram)

    def encode(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        normalized = text.lower().strip()
        if not normalized:
            vector[0] = 1.0
            return vector
        padded = f"{' ' * (self.ngram - 1)}{normalized}{' ' * (self.ngram - 1)}"
        for index in range(len(padded) - self.ngram + 1):
            gram = padded[index : index + self.ngram]
            digest = hashlib.blake2s(gram.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class ProviderEmbeddingEncoder:
    """Optional encoder that calls a Cascade provider embeddings endpoint."""

    def __init__(self, provider: Any, model: str) -> None:
        self.provider = provider
        self.model = model

    def encode(self, text: str) -> list[float]:
        raise RuntimeError("provider embeddings are async; use encode_async")

    async def encode_async(self, text: str) -> list[float]:
        result = await self.provider.embed({"input": text, "model": self.model}, self.model, "semantic-embed")
        data = result.payload.get("data") or []
        if not data:
            return LocalNgramEncoder().encode(text)
        vector = data[0].get("embedding") or []
        values = [float(item) for item in vector]
        norm = math.sqrt(sum(item * item for item in values)) or 1.0
        return [item / norm for item in values]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return max(-1.0, min(1.0, dot))


def prompt_document(body: dict[str, Any]) -> str:
    messages = body.get("messages") or []
    parts: list[str] = []
    for message in messages:
        raw = message if isinstance(message, dict) else getattr(message, "model_dump", lambda: {})()
        role = str(raw.get("role", ""))
        parts.append(f"{role}:{message_text(raw.get('content'))}")
    return "\n".join(parts)


@dataclass
class SemanticEntry:
    key: str
    namespace: str
    vector: list[float]
    payload: dict[str, Any]
    cost_usd: float
    expires_at: float
    document: str = ""
    created_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class SemanticLookup:
    hit: bool
    similarity: float = 0.0
    payload: dict[str, Any] | None = None
    saved_usd: float = 0.0
    key: str | None = None
    guard_rejections: tuple[str, ...] = ()


class SemanticCache:
    def __init__(
        self,
        *,
        encoder: EmbeddingEncoder | None = None,
        threshold: float = 0.92,
        capacity: int = 512,
        ttl_seconds: int = 300,
    ) -> None:
        self.encoder: EmbeddingEncoder | AsyncEmbeddingEncoder = encoder or LocalNgramEncoder()
        self.threshold = threshold
        self.capacity = max(1, capacity)
        self.ttl_seconds = max(1, ttl_seconds)
        self._entries: OrderedDict[str, SemanticEntry] = OrderedDict()
        self._lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0
        self.guard_rejections = 0
        self.saved_usd = 0.0

    def namespace(self, team_id: str, model: str) -> str:
        return f"{team_id}:{model}"

    def eligible(self, body: dict[str, Any], *, stream: bool, enabled: bool) -> bool:
        if stream or not enabled:
            return False
        if body.get("tools"):
            return False
        return bool(prompt_document(body).strip())

    def _purge(self, now: float) -> None:
        expired = [key for key, entry in self._entries.items() if entry.expires_at <= now]
        for key in expired:
            self._entries.pop(key, None)

    async def embed(self, text: str) -> list[float]:
        encode_async = getattr(self.encoder, "encode_async", None)
        if callable(encode_async):
            vector = await encode_async(text)
            return list(vector)
        encode = getattr(self.encoder, "encode", None)
        if not callable(encode):
            raise TypeError("embedding encoder must implement encode or encode_async")
        return list(encode(text))

    async def lookup(
        self, body: dict[str, Any], *, team_id: str, model: str, threshold: float | None = None
    ) -> SemanticLookup:
        document = prompt_document(body)
        vector = await self.embed(document)
        namespace = self.namespace(team_id, model)
        limit = self.threshold if threshold is None else threshold
        async with self._lock:
            now = time.time()
            self._purge(now)
            best: SemanticEntry | None = None
            best_score = -1.0
            observed_best = -1.0
            rejections: list[str] = []
            for entry in self._entries.values():
                if entry.namespace != namespace:
                    continue
                score = cosine_similarity(vector, entry.vector)
                if score > observed_best:
                    observed_best = score
                if score < limit:
                    continue
                guard = compare_slots(document, entry.document)
                if not guard.ok:
                    if guard.reason:
                        rejections.append(guard.reason)
                    self.guard_rejections += 1
                    continue
                if score > best_score:
                    best_score = score
                    best = entry
            if best is None:
                self.misses += 1
                return SemanticLookup(
                    hit=False,
                    similarity=max(0.0, observed_best),
                    guard_rejections=tuple(rejections),
                )
            self._entries.move_to_end(best.key)
            self.hits += 1
            self.saved_usd += best.cost_usd
            return SemanticLookup(
                hit=True,
                similarity=best_score,
                payload=dict(best.payload),
                saved_usd=best.cost_usd,
                key=best.key,
                guard_rejections=tuple(rejections),
            )

    async def store(
        self,
        body: dict[str, Any],
        payload: dict[str, Any],
        *,
        team_id: str,
        model: str,
        cost_usd: float,
        ttl_seconds: int | None = None,
    ) -> str:
        document = prompt_document(body)
        vector = await self.embed(document)
        namespace = self.namespace(team_id, model)
        key = hashlib.sha256(f"{namespace}:{document}".encode()).hexdigest()
        async with self._lock:
            now = time.time()
            self._purge(now)
            self._entries[key] = SemanticEntry(
                key=key,
                namespace=namespace,
                vector=vector,
                payload=dict(payload),
                cost_usd=cost_usd,
                expires_at=now + (ttl_seconds or self.ttl_seconds),
                document=document,
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)
        return key

    def stats(self) -> dict[str, float | int]:
        self._purge(time.time())
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "guard_rejections": self.guard_rejections,
            "saved_usd": self.saved_usd,
            "threshold": self.threshold,
            "capacity": self.capacity,
        }

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0
        self.guard_rejections = 0
        self.saved_usd = 0.0
