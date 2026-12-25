"""Injectable clock so rate limits, breakers, and caches are deterministic in tests."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    def time(self) -> float:
        """Unix timestamp in seconds."""

    def monotonic(self) -> float:
        """Monotonic seconds."""

    def time_ms(self) -> int:
        """Unix timestamp in milliseconds."""


class SystemClock:
    def time(self) -> float:
        return time.time()

    def monotonic(self) -> float:
        return time.monotonic()

    def time_ms(self) -> int:
        return int(time.time() * 1000)


class FrozenClock:
    """Controllable clock for tests."""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self._now = start
        self._mono = 0.0

    def time(self) -> float:
        return self._now

    def monotonic(self) -> float:
        return self._mono

    def time_ms(self) -> int:
        return int(self._now * 1000)

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("cannot rewind clock")
        self._now += seconds
        self._mono += seconds

    def set(self, timestamp: float) -> None:
        delta = timestamp - self._now
        self._now = timestamp
        self._mono += delta
