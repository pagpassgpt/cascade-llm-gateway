"""Prompt size, PII, and injection guardrails."""

from __future__ import annotations

from typing import Any

from cascade.budget.tokens import message_text
from cascade.errors import GuardrailError
from cascade.guardrails.injection import detect_injection
from cascade.guardrails.pii import redact_content, scan_text
from cascade.guardrails.vault import PiiVault
from cascade.schemas import ChatCompletionRequest
from cascade.settings import GuardrailConfig


def prompt_char_count(request: ChatCompletionRequest) -> int:
    total = 0
    for message in request.messages:
        total += len(message_text(message.content))
    return total


def _prompt_text(request: ChatCompletionRequest) -> str:
    parts: list[str] = []
    for message in request.messages:
        parts.append(message_text(message.content))
        for call in message.tool_calls or []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and isinstance(function.get("arguments"), str):
                parts.append(function["arguments"])
    return "\n".join(parts)


def _tokenize_tool_calls(vault: PiiVault, tool_calls: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tool_calls:
        return tool_calls
    rewritten: list[dict[str, Any]] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            rewritten.append(call)
            continue
        item = dict(call)
        function = dict(item.get("function") or {})
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            tokenized, _findings = vault.tokenize_text(arguments)
            function["arguments"] = tokenized
        item["function"] = function
        rewritten.append(item)
    return rewritten


def apply_guardrails(
    request: ChatCompletionRequest, config: GuardrailConfig
) -> tuple[ChatCompletionRequest, dict[str, Any]]:
    chars = prompt_char_count(request)
    if chars > config.max_prompt_chars:
        raise GuardrailError(
            f"prompt exceeds max size of {config.max_prompt_chars} characters",
            extra={"prompt_chars": chars},
        )
    max_tokens = request.effective_max_tokens(config.max_tokens_cap)
    findings_count = 0
    vault: PiiVault | None = None
    mode = config.pii_mode if config.pii_redaction else "off"
    if mode == "vault":
        vault = PiiVault()
    rewritten = []
    for message in request.messages:
        content = message.content
        if mode != "off":
            if config.block_on_pii and isinstance(content, str) and scan_text(content):
                raise GuardrailError("prompt contains blocked PII")
            if mode == "vault" and vault is not None:
                content, findings = vault.tokenize_content(content)
            else:
                content, findings = redact_content(content)
            findings_count += len(findings)
        update: dict[str, Any] = {"content": content}
        if mode == "vault" and vault is not None:
            update["tool_calls"] = _tokenize_tool_calls(vault, message.tool_calls)
        rewritten.append(message.model_copy(update=update))

    injection_findings = detect_injection(_prompt_text(request)) if config.injection_detection else []
    if injection_findings and config.injection_action == "block":
        raise GuardrailError(
            "prompt matched an injection heuristic",
            extra={"injection": [item.excerpt for item in injection_findings]},
        )

    updated = request.model_copy(
        update={
            "messages": rewritten,
            "max_tokens": max_tokens,
        }
    )
    meta = {
        "prompt_chars": chars,
        "pii_findings": findings_count,
        "pii_mode": mode,
        "max_tokens": max_tokens,
        "vault": vault,
        "injection_findings": [item.excerpt for item in injection_findings],
        "injection_action": config.injection_action if injection_findings else None,
    }
    return updated, meta


def enforce_limits(request: ChatCompletionRequest, config: GuardrailConfig) -> ChatCompletionRequest:
    updated, _ = apply_guardrails(request, config)
    return updated
