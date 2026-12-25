"""RPM + TPM rate limiter built on the store token buckets."""

from __future__ import annotations

from dataclasses import dataclass

from cascade.clock import Clock, SystemClock
from cascade.errors import RateLimitError
from cascade.store.base import Store


@dataclass(frozen=True)
class RateLimitSnapshot:
    rpm_limit: int
    rpm_remaining: float
    tpm_limit: int
    tpm_remaining: float
    retry_after_ms: int
    allowed: bool
    rejected_dimension: str | None = None

    def headers(self) -> dict[str, str]:
        headers = {
            "X-RateLimit-Limit-Requests": str(self.rpm_limit),
            "X-RateLimit-Remaining-Requests": str(max(0, int(self.rpm_remaining))),
            "X-RateLimit-Limit-Tokens": str(self.tpm_limit),
            "X-RateLimit-Remaining-Tokens": str(max(0, int(self.tpm_remaining))),
        }
        if not self.allowed:
            retry_s = max(1, (self.retry_after_ms + 999) // 1000)
            headers["Retry-After"] = str(retry_s)
        return headers


class RateLimiter:
    def __init__(self, store: Store, clock: Clock | None = None) -> None:
        self.store = store
        self.clock = clock or SystemClock()

    async def check(
        self,
        *,
        subject: str,
        rpm: int,
        tpm: int,
        burst_rpm: int,
        burst_tpm: int,
        estimated_tokens: int,
    ) -> RateLimitSnapshot:
        now_ms = self.clock.time_ms()
        rpm_capacity = float(max(1, burst_rpm))
        tpm_capacity = float(max(1, burst_tpm))
        rpm_refill = max(rpm, 1) / 60.0
        tpm_refill = max(tpm, 1) / 60.0

        rpm_result = await self.store.token_bucket_take(
            f"rpm:{subject}",
            capacity=rpm_capacity,
            refill_per_sec=rpm_refill,
            now_ms=now_ms,
            requested=1.0,
        )
        if not rpm_result.allowed:
            tpm_peek = await self.store.token_bucket_take(
                f"tpm:{subject}",
                capacity=tpm_capacity,
                refill_per_sec=tpm_refill,
                now_ms=now_ms,
                requested=0.0,
            )
            return RateLimitSnapshot(
                rpm_limit=rpm,
                rpm_remaining=rpm_result.remaining,
                tpm_limit=tpm,
                tpm_remaining=tpm_peek.remaining,
                retry_after_ms=rpm_result.retry_after_ms,
                allowed=False,
                rejected_dimension="rpm",
            )

        token_cost = float(max(1, estimated_tokens))
        # If the estimate exceeds burst, clamp the charge to burst so a single
        # large request can still proceed when the bucket is full, then the
        # bucket sits empty until refill. Requests larger than burst would
        # otherwise be permanently rejected.
        charged = min(token_cost, tpm_capacity)
        tpm_result = await self.store.token_bucket_take(
            f"tpm:{subject}",
            capacity=tpm_capacity,
            refill_per_sec=tpm_refill,
            now_ms=now_ms,
            requested=charged,
        )
        if not tpm_result.allowed:
            remaining = await self.store.token_bucket_refund(
                f"rpm:{subject}",
                capacity=rpm_capacity,
                amount=1.0,
                now_ms=now_ms,
                refill_per_sec=rpm_refill,
            )
            return RateLimitSnapshot(
                rpm_limit=rpm,
                rpm_remaining=remaining,
                tpm_limit=tpm,
                tpm_remaining=tpm_result.remaining,
                retry_after_ms=tpm_result.retry_after_ms,
                allowed=False,
                rejected_dimension="tpm",
            )

        return RateLimitSnapshot(
            rpm_limit=rpm,
            rpm_remaining=rpm_result.remaining,
            tpm_limit=tpm,
            tpm_remaining=tpm_result.remaining,
            retry_after_ms=0,
            allowed=True,
        )

    async def enforce(
        self,
        *,
        subject: str,
        rpm: int,
        tpm: int,
        burst_rpm: int,
        burst_tpm: int,
        estimated_tokens: int,
    ) -> RateLimitSnapshot:
        snapshot = await self.check(
            subject=subject,
            rpm=rpm,
            tpm=tpm,
            burst_rpm=burst_rpm,
            burst_tpm=burst_tpm,
            estimated_tokens=estimated_tokens,
        )
        if not snapshot.allowed:
            raise RateLimitError(
                f"{snapshot.rejected_dimension} rate limit exceeded",
                headers=snapshot.headers(),
                extra={"dimension": snapshot.rejected_dimension},
            )
        return snapshot
