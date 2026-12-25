"""Deterministic mock provider with latency, streaming, and chaos injection."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from cascade.budget.tokens import estimate_prompt_tokens, estimate_tokens_from_text, message_text
from cascade.controlplane.chaos import ChaosController
from cascade.errors import ProviderError
from cascade.providers.base import ChatResult, EmbedResult, StreamEvent
from cascade.settings import ProviderConfig


def _stable_reply(prompt: str, model: str) -> str:
    digest = hashlib.sha256(f"{model}:{prompt}".encode()).hexdigest()[:8]
    snippet = prompt.strip().replace("\n", " ")
    if len(snippet) > 80:
        snippet = snippet[:77] + "..."
    if not snippet:
        snippet = "empty prompt"
    return f"Cascade mock [{model} #{digest}] echo: {snippet}"


CONTINUE_MARK = "Continue the previous assistant reply from the exact cutoff."


def _message_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return message
    dump = getattr(message, "model_dump", None)
    if callable(dump):
        return dict(dump())
    return {"role": "user", "content": str(message)}


def _last_user_text(body: dict[str, Any]) -> str:
    messages = body.get("messages") or []
    for message in reversed(messages):
        raw = _message_dict(message)
        if raw.get("role") == "user":
            return message_text(raw.get("content"))
    return ""


def _completion_for(body: dict[str, Any], model: str) -> str:
    messages = [_message_dict(message) for message in (body.get("messages") or [])]
    last_user = _last_user_text(body)
    if last_user.startswith(CONTINUE_MARK):
        original = ""
        prefix = ""
        for raw in messages:
            text = message_text(raw.get("content"))
            if raw.get("role") == "user" and not text.startswith(CONTINUE_MARK) and not original:
                original = text
            if raw.get("role") == "assistant":
                prefix = text
        full = _stable_reply(original, model)
        if prefix and full.startswith(prefix):
            remainder = full[len(prefix) :]
            return remainder if remainder else ""
        return full
    return _stable_reply(last_user, model)


class MockProvider:
    kind = "mock"

    def __init__(self, config: ProviderConfig, chaos: ChaosController) -> None:
        self.name = config.name
        self.config = config
        self.chaos = chaos

    async def health(self) -> bool:
        decision = self.chaos.decide(self.name)
        return decision.get("action") == "pass"

    async def aclose(self) -> None:
        return None

    def _raise_for_decision(self, decision: dict[str, object]) -> None:
        action = decision.get("action")
        if action == "timeout":
            raise ProviderError(
                f"{self.name} timed out",
                provider=self.name,
                status_code=504,
                retryable=True,
                upstream_status=504,
            )
        if action == "status":
            status = int(str(decision.get("status") or 500))
            raise ProviderError(
                f"{self.name} injected HTTP {status}",
                provider=self.name,
                status_code=502 if status >= 500 else status,
                retryable=status in {408, 429, 500, 502, 503, 504} or status >= 500,
                upstream_status=status,
            )

    async def _maybe_sleep(self, decision: dict[str, object], *, ttft: bool) -> None:
        base = self.config.ttft_ms if ttft else self.config.latency_ms
        override = decision.get("ttft_ms") if ttft else decision.get("latency_ms")
        delay_ms = int(str(override)) if override is not None else int(base)
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)

    def _usage(self, body: dict[str, Any], completion: str) -> tuple[int, int]:
        prompt_tokens = estimate_prompt_tokens(body.get("messages") or [])
        completion_tokens = max(1, estimate_tokens_from_text(completion))
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
        if max_tokens:
            completion_tokens = min(completion_tokens, int(max_tokens))
        return prompt_tokens, completion_tokens

    def _wants_tool(self, body: dict[str, Any]) -> dict[str, Any] | None:
        tools = body.get("tools") or []
        if not tools:
            return None
        choice = body.get("tool_choice")
        if choice == "none":
            return None
        tool = tools[0]
        function = tool.get("function", tool)
        if isinstance(function, dict):
            return function
        return None

    async def chat(self, body: dict[str, Any], model: str, request_id: str) -> ChatResult:
        started = time.perf_counter()
        decision = self.chaos.decide(self.name)
        self._raise_for_decision(decision)
        await self._maybe_sleep(decision, ttft=True)
        await self._maybe_sleep(decision, ttft=False)
        prompt = _last_user_text(body)
        function = self._wants_tool(body)
        if function and body.get("tool_choice") in ("required", "auto", None) and "tool" in prompt.lower():
            arguments = json.dumps({"query": prompt[:40]})
            payload = {
                "id": request_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_{request_id[-8:]}",
                                    "type": "function",
                                    "function": {
                                        "name": function.get("name", "lookup"),
                                        "arguments": arguments,
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
            completion = arguments
        else:
            completion = _completion_for(body, model)
            payload = {
                "id": request_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": completion},
                        "finish_reason": "stop",
                    }
                ],
            }
        prompt_tokens, completion_tokens = self._usage(body, completion)
        payload["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        latency_ms = (time.perf_counter() - started) * 1000
        return ChatResult(
            payload=payload,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider=self.name,
            model=model,
            latency_ms=latency_ms,
            ttft_ms=latency_ms,
        )

    async def stream_chat(self, body: dict[str, Any], model: str, request_id: str) -> AsyncIterator[StreamEvent]:
        decision = self.chaos.decide(self.name)
        self._raise_for_decision(decision)
        await self._maybe_sleep(decision, ttft=True)
        prompt = _last_user_text(body)
        function = self._wants_tool(body)
        wants_tool = bool(
            function and body.get("tool_choice") in ("required", "auto", None) and "tool" in prompt.lower()
        )
        completion = json.dumps({"query": prompt[:40]}) if wants_tool else _completion_for(body, model)
        tokens = completion.split(" ") if completion else []
        created = int(time.time())
        yield StreamEvent(
            data={
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": None,
                    }
                ],
            }
        )
        if wants_tool and function is not None:
            call_id = f"call_{request_id[-8:]}"
            yield StreamEvent(
                data={
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": call_id,
                                        "type": "function",
                                        "function": {"name": function.get("name", "lookup"), "arguments": ""},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            )
            midpoint = max(1, len(completion) // 2)
            for piece in (completion[:midpoint], completion[midpoint:]):
                if not piece:
                    continue
                yield StreamEvent(
                    data={
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"tool_calls": [{"index": 0, "function": {"arguments": piece}}]},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            prompt_tokens, completion_tokens = self._usage(body, completion)
            yield StreamEvent(
                data={
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
            )
            yield StreamEvent(data=None, done=True)
            return
        drop = bool(decision.get("drop"))
        drop_after = int(str(decision.get("drop_after_tokens") or 2))
        tps = max(1.0, float(self.config.tokens_per_second))
        delay = 1.0 / tps
        for index, token in enumerate(tokens):
            if drop and index >= drop_after:
                raise ProviderError(
                    f"{self.name} dropped mid-stream",
                    provider=self.name,
                    status_code=502,
                    retryable=True,
                    upstream_status=502,
                )
            piece = token if index == 0 else f" {token}"
            yield StreamEvent(
                data={
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
            )
            if delay > 0:
                await asyncio.sleep(delay)
        prompt_tokens, completion_tokens = self._usage(body, completion)
        yield StreamEvent(
            data={
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )
        yield StreamEvent(data=None, done=True)

    async def embed(self, body: dict[str, Any], model: str, request_id: str) -> EmbedResult:
        started = time.perf_counter()
        decision = self.chaos.decide(self.name)
        self._raise_for_decision(decision)
        await self._maybe_sleep(decision, ttft=False)
        raw_input = body.get("input", "")
        inputs = [raw_input] if isinstance(raw_input, str) else list(raw_input)
        data = []
        total_tokens = 0
        for index, text in enumerate(inputs):
            digest = hashlib.sha256(text.encode()).digest()
            vector = [((digest[i % len(digest)] / 255.0) * 2) - 1 for i in range(8)]
            tokens = max(1, estimate_tokens_from_text(text))
            total_tokens += tokens
            data.append({"object": "embedding", "index": index, "embedding": vector})
        payload = {
            "object": "list",
            "data": data,
            "model": model,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
            "id": request_id,
        }
        return EmbedResult(
            payload=payload,
            prompt_tokens=total_tokens,
            provider=self.name,
            model=model,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
