"""Rehydrate vault placeholders even when they are split across stream chunks."""

from __future__ import annotations

from cascade.guardrails.vault import PiiVault


class StreamRehydrator:
    def __init__(self, vault: PiiVault | None) -> None:
        self.vault = vault
        self._hold = ""

    def feed(self, text: str) -> str:
        if self.vault is None or not self.vault.active:
            return text
        combined = self._hold + text
        emit, self._hold = self._split(combined)
        return self.vault.rehydrate_text(emit)

    def flush(self) -> str:
        if self.vault is None or not self.vault.active:
            held = self._hold
            self._hold = ""
            return held
        held = self.vault.rehydrate_text(self._hold)
        self._hold = ""
        return held

    def _split(self, text: str) -> tuple[str, str]:
        if not text or self.vault is None:
            return text, ""
        max_len = max(self.vault.max_placeholder_len(), 1)
        start = text.rfind("<")
        if start == -1:
            return text, ""
        suffix = text[start:]
        if len(suffix) > max_len:
            return text, ""
        if ">" in suffix:
            return text, ""
        # Hold a trailing fragment that might still become a placeholder.
        prefixes = tuple(self.vault.reverse)
        if suffix == "<" or any(placeholder.startswith(suffix) for placeholder in prefixes):
            return text[:start], suffix
        # Unknown fragment: still hold a short tail that begins with '<' so a split
        # placeholder is not emitted before the closing bracket arrives.
        if len(suffix) <= max_len:
            return text[:start], suffix
        return text, ""
