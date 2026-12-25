"""PII detection and redaction for emails, phones, SSNs, and API keys."""

from __future__ import annotations

import re
from dataclasses import dataclass

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?)\d{3}[\s.\-]?\d{4}(?!\w)")
CARD_RE = re.compile(r"\b(?:\d[ \-]*?){13,19}\b")
API_KEY_RE = re.compile(
    r"\b(?:"
    r"sk-[A-Za-z0-9_\-]{16,}"
    r"|sk-ant-[A-Za-z0-9_\-]{16,}"
    r"|ck_live_[A-Za-z0-9_\-]{12,}"
    r"|AIza[A-Za-z0-9_\-]{20,}"
    r"|ghp_[A-Za-z0-9]{20,}"
    r"|xox[baprs]-[A-Za-z0-9\-]{10,}"
    r")\b"
)

PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("api_key", API_KEY_RE, "[REDACTED_API_KEY]"),
    ("email", EMAIL_RE, "[REDACTED_EMAIL]"),
    ("ssn", SSN_RE, "[REDACTED_SSN]"),
    ("phone", PHONE_RE, "[REDACTED_PHONE]"),
    ("card", CARD_RE, "[REDACTED_CARD]"),
)


def luhn_ok(value: str) -> bool:
    digits = [int(char) for char in value if char.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


@dataclass(frozen=True)
class PiiFinding:
    kind: str
    value: str
    start: int
    end: int


def scan_text(text: str) -> list[PiiFinding]:
    findings: list[PiiFinding] = []
    occupied: list[tuple[int, int]] = []
    for kind, pattern, _ in PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < occ_end and end > occ_start for occ_start, occ_end in occupied):
                continue
            value = match.group(0)
            if kind == "card" and not luhn_ok(value):
                continue
            findings.append(PiiFinding(kind=kind, value=value, start=start, end=end))
            occupied.append((start, end))
    findings.sort(key=lambda item: item.start)
    return findings


def redact_text(text: str) -> tuple[str, list[PiiFinding]]:
    findings = scan_text(text)
    if not findings:
        return text, []
    pieces: list[str] = []
    cursor = 0
    replacements = {kind: repl for kind, _, repl in PATTERNS}
    for finding in findings:
        pieces.append(text[cursor : finding.start])
        pieces.append(replacements[finding.kind])
        cursor = finding.end
    pieces.append(text[cursor:])
    return "".join(pieces), findings


def redact_content(content: object) -> tuple[object, list[PiiFinding]]:
    if isinstance(content, str):
        return redact_text(content)
    if isinstance(content, list):
        findings: list[PiiFinding] = []
        new_parts: list[object] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                redacted, found = redact_text(str(part.get("text", "")))
                updated = dict(part)
                updated["text"] = redacted
                new_parts.append(updated)
                findings.extend(found)
            elif isinstance(part, str):
                redacted, found = redact_text(part)
                new_parts.append(redacted)
                findings.extend(found)
            else:
                new_parts.append(part)
        return new_parts, findings
    return content, []
