"""PII redaction and guardrail tests."""

from __future__ import annotations

import pytest

from cascade.errors import GuardrailError
from cascade.guardrails.limits import apply_guardrails
from cascade.guardrails.pii import redact_text, scan_text
from cascade.schemas import ChatCompletionRequest, ChatMessage
from cascade.settings import GuardrailConfig


def test_redacts_email_phone_ssn_and_key() -> None:
    text = "mail me at jane.doe@example.com or 415-555-0134 ssn 123-45-6789 key sk-abcdefghijklmnopqrstuvwxyz"
    redacted, findings = redact_text(text)
    kinds = {item.kind for item in findings}
    assert "email" in kinds
    assert "phone" in kinds
    assert "ssn" in kinds
    assert "api_key" in kinds
    assert "jane.doe@example.com" not in redacted
    assert "123-45-6789" not in redacted
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in redacted


def test_clean_text_unchanged() -> None:
    text = "hello world, no secrets here"
    redacted, findings = redact_text(text)
    assert redacted == text
    assert findings == []
    assert scan_text(text) == []


def test_guardrail_caps_tokens_and_redacts() -> None:
    request = ChatCompletionRequest(
        model="cascade-mock",
        messages=[ChatMessage(role="user", content="write to ceo@company.com")],
        max_tokens=99999,
    )
    updated, meta = apply_guardrails(request, GuardrailConfig(max_tokens_cap=128))
    assert updated.max_tokens == 128
    assert meta["pii_findings"] == 1
    assert "ceo@company.com" not in str(updated.messages[0].content)


def test_prompt_size_limit() -> None:
    request = ChatCompletionRequest(
        model="cascade-mock",
        messages=[ChatMessage(role="user", content="x" * 50)],
    )
    with pytest.raises(GuardrailError):
        apply_guardrails(request, GuardrailConfig(max_prompt_chars=10))
