"""Slot-invariance checks that reject unsafe semantic-cache hits."""

from __future__ import annotations

import re
from dataclasses import dataclass

NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<currency>[$€£¥])?"
    r"(?P<number>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<percent>%)?"
    r"(?![A-Za-z0-9_])"
)
DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?)\b",
    re.I,
)
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm)?\b", re.I)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NEGATION_RE = re.compile(
    r"\b(?:not|never|no|without|except|don't|doesn't|cannot|can't|shouldn't|"
    r"won't|isn't|aren't|wasn't|weren't|neither|nor|nobody|nothing|nowhere|"
    r"don\u2019t|doesn\u2019t|can\u2019t|shouldn\u2019t|won\u2019t|isn\u2019t|aren\u2019t)\b",
    re.I,
)
QUOTED_RE = re.compile(r"\"([^\"]+)\"|'([^']+)'|`([^`]+)`")
URL_RE = re.compile(r"https?://[^\s]+", re.I)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
IDENTIFIER_RE = re.compile(r"\b(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[a-z]+_[a-z0-9_]+|[A-Z]{2,}[A-Z0-9_]*)\b")
CAPITALIZED_RE = re.compile(r"\b[A-Z][a-zA-Z0-9+\-]{1,}\b")

TECH_LEXICON = {
    "python",
    "go",
    "golang",
    "rust",
    "java",
    "javascript",
    "typescript",
    "redis",
    "postgres",
    "postgresql",
    "mysql",
    "sqlite",
    "mongodb",
    "kafka",
    "openai",
    "anthropic",
    "gemini",
    "claude",
    "gpt",
    "linux",
    "windows",
    "docker",
    "kubernetes",
}

STOP_CAPITALIZED = {
    "What",
    "When",
    "Where",
    "Which",
    "Who",
    "Why",
    "How",
    "The",
    "This",
    "That",
    "These",
    "Those",
    "Please",
    "Explain",
    "Describe",
    "Compare",
    "Write",
    "Give",
    "Tell",
    "Can",
    "Could",
    "Should",
    "Would",
    "Is",
    "Are",
    "Do",
    "Does",
    "Did",
}


@dataclass(frozen=True)
class InvariantSlots:
    numbers: tuple[str, ...]
    negation: bool
    entities: tuple[str, ...]


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    reason: str | None = None


def _canonical_number(currency: str | None, number: str, percent: str | None) -> str:
    cleaned = number.replace(",", "")
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    prefix = currency or ""
    suffix = "%" if percent else ""
    return f"{prefix}{cleaned}{suffix}"


def extract_slots(text: str) -> InvariantSlots:
    numbers: list[str] = []
    for match in NUMBER_RE.finditer(text):
        numbers.append(_canonical_number(match.group("currency"), match.group("number"), match.group("percent")))
    for match in DATE_RE.finditer(text):
        numbers.append(match.group(0).lower())
    for match in TIME_RE.finditer(text):
        numbers.append(match.group(0).lower().replace(" ", ""))
    for match in YEAR_RE.finditer(text):
        token = match.group(0)
        if token not in numbers:
            numbers.append(token)

    entities: set[str] = set()
    for match in QUOTED_RE.finditer(text):
        value = next(group for group in match.groups() if group)
        entities.add(value.strip().lower())
    for match in URL_RE.finditer(text):
        entities.add(match.group(0).rstrip(".,);").lower())
    for match in EMAIL_RE.finditer(text):
        entities.add(match.group(0).lower())
    for match in IDENTIFIER_RE.finditer(text):
        entities.add(match.group(0).lower())
    for match in CAPITALIZED_RE.finditer(text):
        token = match.group(0)
        if token in STOP_CAPITALIZED:
            continue
        start = match.start()
        prefix = text[:start].rstrip()
        # Sentence-initial verbs are not named entities.
        if not prefix or prefix[-1] in ".!?\n:":
            continue
        entities.add(token.lower())
    for token in re.findall(r"[A-Za-z][A-Za-z0-9+\-]*", text):
        if token.lower() in TECH_LEXICON:
            entities.add(token.lower())

    return InvariantSlots(
        numbers=tuple(sorted(numbers)),
        negation=bool(NEGATION_RE.search(text)),
        entities=tuple(sorted(entities)),
    )


def compare_slots(left: str, right: str) -> GuardResult:
    left_slots = extract_slots(left)
    right_slots = extract_slots(right)
    if left_slots.numbers != right_slots.numbers:
        return GuardResult(False, "numeric_mismatch")
    if left_slots.negation != right_slots.negation:
        return GuardResult(False, "negation_mismatch")
    if left_slots.entities != right_slots.entities:
        return GuardResult(False, "entity_mismatch")
    return GuardResult(True)
