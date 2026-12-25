"""Build and look up provider adapters."""

from __future__ import annotations

import httpx

from cascade.controlplane.chaos import ChaosController
from cascade.providers.anthropic import AnthropicProvider
from cascade.providers.base import Provider
from cascade.providers.gemini import GeminiProvider
from cascade.providers.mock import MockProvider
from cascade.providers.openai_compat import OpenAICompatProvider
from cascade.settings import ProviderConfig


class ProviderRegistry:
    def __init__(
        self,
        configs: list[ProviderConfig],
        chaos: ChaosController,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.chaos = chaos
        self._providers: dict[str, Provider] = {}
        self._configs: dict[str, ProviderConfig] = {}
        for config in configs:
            if not config.enabled:
                continue
            self._providers[config.name] = self._build(config, client)
            self._configs[config.name] = config

    def config_for(self, name: str) -> ProviderConfig | None:
        return self._configs.get(name)

    def _build(self, config: ProviderConfig, client: httpx.AsyncClient | None) -> Provider:
        if config.kind == "mock":
            return MockProvider(config, self.chaos)
        if config.kind == "anthropic":
            return AnthropicProvider(config, self.chaos, client)
        if config.kind == "gemini":
            return GeminiProvider(config, self.chaos, client)
        return OpenAICompatProvider(config, self.chaos, client)

    def get(self, name: str) -> Provider:
        if name not in self._providers:
            raise KeyError(f"unknown provider: {name}")
        return self._providers[name]

    def names(self) -> list[str]:
        return list(self._providers)

    def all(self) -> list[Provider]:
        return list(self._providers.values())

    async def health(self) -> dict[str, bool]:
        result: dict[str, bool] = {}
        for name, provider in self._providers.items():
            result[name] = await provider.health()
        return result

    async def aclose(self) -> None:
        for provider in self._providers.values():
            await provider.aclose()
