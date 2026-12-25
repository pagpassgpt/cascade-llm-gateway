"""Versioned model pricing registry. Prices are USD per 1 million tokens."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from cascade.budget.accountant import usd_to_micro


@dataclass(frozen=True)
class ModelPrice:
    model: str
    input_per_million: float
    output_per_million: float
    provider: str = "*"

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input_per_million + completion_tokens * self.output_per_million) / 1_000_000.0

    def cost_micro(self, prompt_tokens: int, completion_tokens: int) -> int:
        return usd_to_micro(self.cost_usd(prompt_tokens, completion_tokens))


DEFAULT_PRICES: dict[str, ModelPrice] = {
    "cascade-mock": ModelPrice("cascade-mock", 0.05, 0.15, "mock"),
    "smart-default": ModelPrice("smart-default", 0.15, 0.60, "*"),
    "fast-cheap": ModelPrice("fast-cheap", 0.05, 0.15, "*"),
    "latency-optimized": ModelPrice("latency-optimized", 0.15, 0.60, "*"),
    "gpt-4o-mini": ModelPrice("gpt-4o-mini", 0.15, 0.60, "openai"),
    "gpt-4o": ModelPrice("gpt-4o", 2.50, 10.00, "openai"),
    "text-embedding-3-small": ModelPrice("text-embedding-3-small", 0.02, 0.0, "openai"),
    "claude-3-5-haiku-latest": ModelPrice("claude-3-5-haiku-latest", 0.80, 4.00, "anthropic"),
    "claude-3-5-sonnet-latest": ModelPrice("claude-3-5-sonnet-latest", 3.00, 15.00, "anthropic"),
    "claude-haiku": ModelPrice("claude-haiku", 0.80, 4.00, "anthropic"),
    "gemini-2.0-flash": ModelPrice("gemini-2.0-flash", 0.10, 0.40, "gemini"),
    "gemini-1.5-flash": ModelPrice("gemini-1.5-flash", 0.075, 0.30, "gemini"),
    "gemini-flash": ModelPrice("gemini-flash", 0.10, 0.40, "gemini"),
    "llama-3.1-8b-instant": ModelPrice("llama-3.1-8b-instant", 0.05, 0.08, "groq"),
}


class PricingRegistry:
    def __init__(self, version: str = "2026-12-01", prices: dict[str, ModelPrice] | None = None) -> None:
        self.version = version
        self._prices = dict(prices or DEFAULT_PRICES)
        self._fallback = ModelPrice("*", 0.50, 1.50, "*")

    @classmethod
    def from_yaml(cls, path: str | Path) -> PricingRegistry:
        target = Path(path)
        if not target.exists():
            return cls()
        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        version = str(raw.get("version", "2026-12-01"))
        prices: dict[str, ModelPrice] = dict(DEFAULT_PRICES)
        for item in raw.get("models", []):
            price = ModelPrice(
                model=str(item["model"]),
                input_per_million=float(item["input_per_million"]),
                output_per_million=float(item.get("output_per_million", 0.0)),
                provider=str(item.get("provider", "*")),
            )
            prices[price.model] = price
        registry = cls(version=version, prices=prices)
        fallback = raw.get("fallback")
        if isinstance(fallback, dict):
            registry._fallback = ModelPrice(
                model="*",
                input_per_million=float(fallback.get("input_per_million", 0.50)),
                output_per_million=float(fallback.get("output_per_million", 1.50)),
            )
        return registry

    def get(self, model: str) -> ModelPrice:
        return self._prices.get(model, self._fallback)

    def cost_usd(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        return self.get(model).cost_usd(prompt_tokens, completion_tokens)

    def cost_micro(self, model: str, prompt_tokens: int, completion_tokens: int) -> int:
        return self.get(model).cost_micro(prompt_tokens, completion_tokens)

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "models": [
                {
                    "model": price.model,
                    "provider": price.provider,
                    "input_per_million": price.input_per_million,
                    "output_per_million": price.output_per_million,
                }
                for price in self._prices.values()
            ],
        }
