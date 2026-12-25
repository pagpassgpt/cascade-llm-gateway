"""Reversible per-request PII vaulting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cascade.guardrails.pii import PiiFinding, scan_text

PLACEHOLDER_KIND = {
    "email": "EMAIL",
    "phone": "PHONE",
    "ssn": "SSN",
    "api_key": "API_KEY",
    "card": "CARD",
}


@dataclass
class PiiVault:
    """Maps original PII values to deterministic typed placeholders for one request."""

    forward: dict[str, str] = field(default_factory=dict)
    reverse: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return bool(self.reverse)

    def placeholder_for(self, finding: PiiFinding) -> str:
        existing = self.forward.get(finding.value)
        if existing:
            return existing
        label = PLACEHOLDER_KIND.get(finding.kind, finding.kind.upper())
        self.counts[label] = self.counts.get(label, 0) + 1
        placeholder = f"<{label}_{self.counts[label]}>"
        self.forward[finding.value] = placeholder
        self.reverse[placeholder] = finding.value
        return placeholder

    def tokenize_text(self, text: str) -> tuple[str, list[PiiFinding]]:
        findings = scan_text(text)
        if not findings:
            return text, []
        pieces: list[str] = []
        cursor = 0
        for finding in findings:
            pieces.append(text[cursor : finding.start])
            pieces.append(self.placeholder_for(finding))
            cursor = finding.end
        pieces.append(text[cursor:])
        return "".join(pieces), findings

    def tokenize_content(self, content: object) -> tuple[object, list[PiiFinding]]:
        if isinstance(content, str):
            return self.tokenize_text(content)
        if isinstance(content, list):
            findings: list[PiiFinding] = []
            new_parts: list[object] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    tokenized, found = self.tokenize_text(str(part.get("text", "")))
                    updated = dict(part)
                    updated["text"] = tokenized
                    new_parts.append(updated)
                    findings.extend(found)
                elif isinstance(part, str):
                    tokenized, found = self.tokenize_text(part)
                    new_parts.append(tokenized)
                    findings.extend(found)
                else:
                    new_parts.append(part)
            return new_parts, findings
        return content, []

    def rehydrate_text(self, text: str) -> str:
        if not text or not self.reverse:
            return text
        # Longer placeholders first so <EMAIL_10> is restored before <EMAIL_1>.
        for placeholder in sorted(self.reverse, key=len, reverse=True):
            text = text.replace(placeholder, self.reverse[placeholder])
        return text

    def rehydrate_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.reverse:
            return payload
        updated = dict(payload)
        choices = []
        raw_choices = payload.get("choices") or []
        if not isinstance(raw_choices, list):
            raw_choices = []
        for choice in raw_choices:
            if not isinstance(choice, dict):
                choices.append(choice)
                continue
            item = dict(choice)
            message = dict(item.get("message") or {})
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = self.rehydrate_text(content)
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                restored_calls = []
                for call in tool_calls:
                    if not isinstance(call, dict):
                        restored_calls.append(call)
                        continue
                    call_copy = dict(call)
                    function = dict(call_copy.get("function") or {})
                    arguments = function.get("arguments")
                    if isinstance(arguments, str):
                        function["arguments"] = self.rehydrate_text(arguments)
                    call_copy["function"] = function
                    restored_calls.append(call_copy)
                message["tool_calls"] = restored_calls
            item["message"] = message
            choices.append(item)
        updated["choices"] = choices
        return updated

    def max_placeholder_len(self) -> int:
        if not self.reverse:
            return 0
        return max(len(item) for item in self.reverse)
