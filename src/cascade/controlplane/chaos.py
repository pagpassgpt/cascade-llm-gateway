"""Live chaos injection applied to providers."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass


@dataclass
class ChaosConfig:
    provider: str
    enabled: bool = False
    force_status: int | None = None
    latency_ms: int | None = None
    ttft_ms: int | None = None
    error_rate: float | None = None
    timeout_rate: float | None = None
    midstream_drop_rate: float | None = None
    drop_after_tokens: int | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class ChaosController:
    def __init__(self, rng: random.Random | None = None) -> None:
        self._configs: dict[str, ChaosConfig] = {}
        self.rng = rng or random.Random()

    def get(self, provider: str) -> ChaosConfig:
        return self._configs.get(provider, ChaosConfig(provider=provider, enabled=False))

    def set(self, config: ChaosConfig) -> ChaosConfig:
        self._configs[config.provider] = config
        return config

    def clear(self, provider: str | None = None) -> None:
        if provider is None:
            self._configs.clear()
        else:
            self._configs.pop(provider, None)

    def all(self) -> list[ChaosConfig]:
        return list(self._configs.values())

    def decide(self, provider: str) -> dict[str, object]:
        config = self.get(provider)
        if not config.enabled:
            return {"action": "pass"}
        if config.force_status:
            return {"action": "status", "status": config.force_status}
        if config.timeout_rate and self.rng.random() < config.timeout_rate:
            return {"action": "timeout"}
        if config.error_rate and self.rng.random() < config.error_rate:
            return {"action": "status", "status": 500}
        drop = False
        if config.midstream_drop_rate and self.rng.random() < config.midstream_drop_rate:
            drop = True
        return {
            "action": "pass",
            "latency_ms": config.latency_ms,
            "ttft_ms": config.ttft_ms,
            "drop": drop,
            "drop_after_tokens": config.drop_after_tokens or 2,
        }
