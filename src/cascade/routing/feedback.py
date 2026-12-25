"""In-memory request-to-arm ledger for delayed quality feedback."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from cascade.settings import RouteTarget


@dataclass
class FeedbackRecord:
    request_id: str
    target: RouteTarget
    success: bool
    latency_ms: float
    cost_weight: float
    quality: float
    reward: float
    created_at: float
    observed: bool = True


class FeedbackLedger:
    def __init__(self, *, capacity: int = 4096, ttl_seconds: float = 3600.0) -> None:
        self.capacity = max(1, capacity)
        self.ttl_seconds = max(1.0, ttl_seconds)
        self._records: OrderedDict[str, FeedbackRecord] = OrderedDict()
        self._lock = threading.Lock()

    def remember(self, record: FeedbackRecord) -> None:
        with self._lock:
            self._purge(time.time())
            self._records[record.request_id] = record
            self._records.move_to_end(record.request_id)
            while len(self._records) > self.capacity:
                self._records.popitem(last=False)

    def get(self, request_id: str) -> FeedbackRecord | None:
        with self._lock:
            self._purge(time.time())
            record = self._records.get(request_id)
            if record is None:
                return None
            self._records.move_to_end(request_id)
            return record

    def update_quality(self, request_id: str, quality: float, reward: float) -> FeedbackRecord | None:
        with self._lock:
            self._purge(time.time())
            record = self._records.get(request_id)
            if record is None:
                return None
            record.quality = quality
            record.reward = reward
            self._records.move_to_end(request_id)
            return record

    def _purge(self, now: float) -> None:
        expired = [key for key, record in self._records.items() if now - record.created_at > self.ttl_seconds]
        for key in expired:
            self._records.pop(key, None)
