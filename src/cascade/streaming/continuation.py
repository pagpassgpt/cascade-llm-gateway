"""Mid-stream continuation helpers for SSE failover."""

from __future__ import annotations

from typing import Any


def extract_delta_text(event_data: dict[str, Any] | None) -> str:
    if not event_data:
        return ""
    choices = event_data.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return content if isinstance(content, str) else ""


def continuation_messages(messages: list[Any], partial: str) -> list[dict[str, Any]]:
    updated: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, dict):
            updated.append(dict(message))
        else:
            dump = getattr(message, "model_dump", None)
            updated.append(dict(dump()) if callable(dump) else {"role": "user", "content": str(message)})
    updated.append({"role": "assistant", "content": partial})
    updated.append(
        {
            "role": "user",
            "content": (
                "Continue the previous assistant reply from the exact cutoff. "
                "Do not repeat any of this prefix:\n" + partial
            ),
        }
    )
    return updated


class PrefixFilter:
    """Drop a repeated prefix if the fallback provider restates already-emitted text."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.seen = ""
        self.done = not prefix

    def feed(self, text: str) -> str:
        if self.done or not text:
            return text
        self.seen += text
        if self.prefix.startswith(self.seen):
            # Still inside a restated prefix; hold until we know.
            if self.seen == self.prefix:
                self.done = True
                return ""
            return ""
        if self.seen.startswith(self.prefix):
            self.done = True
            return self.seen[len(self.prefix) :]
        # Fallback did not restate the prefix; emit everything buffered.
        self.done = True
        return self.seen

    def flush(self) -> str:
        if self.done:
            return ""
        held = self.seen
        self.done = True
        # A trailing restatement of the already-emitted prefix is a duplicate.
        if not held or self.prefix.startswith(held):
            return ""
        if held.startswith(self.prefix):
            return held[len(self.prefix) :]
        return held
