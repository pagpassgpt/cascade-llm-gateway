"""Lightweight prompt-injection heuristics."""

from __future__ import annotations

import re
from dataclasses import dataclass

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore (all |any |the )?(previous|prior|above) (instructions|prompts|rules)", re.I),
    re.compile(r"disregard (the )?(system|previous|prior) (prompt|instructions)", re.I),
    re.compile(r"you are now (dan|jailbroken|unrestricted)", re.I),
    re.compile(r"reveal (your |the )?(system|hidden) prompt", re.I),
    re.compile(r"\bjailbreak\b", re.I),
    re.compile(r"developer mode enabled", re.I),
)


@dataclass(frozen=True)
class InjectionFinding:
    pattern: str
    excerpt: str


def detect_injection(text: str) -> list[InjectionFinding]:
    findings: list[InjectionFinding] = []
    for pattern in INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            findings.append(InjectionFinding(pattern=pattern.pattern, excerpt=match.group(0)))
    return findings
