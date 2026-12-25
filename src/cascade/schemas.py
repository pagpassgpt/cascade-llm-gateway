"""OpenAI-compatible request and response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: Any = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    user: str | None = None
    n: int | None = 1
    seed: int | None = None
    response_format: dict[str, Any] | None = None

    def effective_max_tokens(self, cap: int) -> int:
        value = self.max_completion_tokens or self.max_tokens or 256
        return max(1, min(value, cap))


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    input: str | list[str]
    encoding_format: str | None = None
    user: str | None = None
    dimensions: int | None = None

    def inputs(self) -> list[str]:
        if isinstance(self.input, str):
            return [self.input]
        return list(self.input)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: dict[str, Any]
    finish_reason: str | None = "stop"
    logprobs: Any = None


class ChatCompletionResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage
    system_fingerprint: str | None = None


class TeamCreate(BaseModel):
    id: str | None = None
    name: str
    rpm: int = 120
    tpm: int = 200_000
    burst_rpm: int | None = None
    burst_tpm: int | None = None
    soft_budget_usd: float = 50.0
    hard_budget_usd: float = 100.0
    allowed_models: list[str] = Field(default_factory=lambda: ["*"])


class TeamUpdate(BaseModel):
    name: str | None = None
    rpm: int | None = None
    tpm: int | None = None
    burst_rpm: int | None = None
    burst_tpm: int | None = None
    soft_budget_usd: float | None = None
    hard_budget_usd: float | None = None
    allowed_models: list[str] | None = None


class KeyCreate(BaseModel):
    team_id: str
    name: str = "default"
    rpm: int | None = None
    tpm: int | None = None


class ChaosUpdate(BaseModel):
    provider: str
    enabled: bool = True
    force_status: int | None = None
    latency_ms: int | None = None
    ttft_ms: int | None = None
    error_rate: float | None = None
    timeout_rate: float | None = None
    midstream_drop_rate: float | None = None
    drop_after_tokens: int | None = None


class FeedbackRequest(BaseModel):
    request_id: str
    score: float = Field(ge=0.0, le=1.0)
    comment: str | None = None


class RouteUpdate(BaseModel):
    alias: str
    strategy: Literal["priority", "latency", "cost", "bandit"] = "priority"
    targets: list[dict[str, Any]]
    hedge_enabled: bool = False
    hedge_ttft_ms: int = 400
    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    semantic_cache_enabled: bool = True
    semantic_threshold: float | None = None
    bandit_algorithm: Literal["thompson", "ucb1"] | None = None
    bandit_epsilon: float | None = None
    shadow_targets: list[dict[str, Any]] = Field(default_factory=list)
    shadow_sample_rate: float = 0.0
    singleflight_enabled: bool = True
    midstream_recovery: bool = True
