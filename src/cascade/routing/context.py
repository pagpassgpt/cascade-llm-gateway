"""Context-window overflow recovery via middle-out message compaction."""

from __future__ import annotations

from typing import Any

from cascade.budget.tokens import estimate_prompt_tokens, message_text

SUMMARY_PREFIX = "Earlier conversation summary: "


def _as_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return dict(message)
    dump = getattr(message, "model_dump", None)
    if callable(dump):
        return dict(dump())
    return {"role": "user", "content": str(message)}


def _trim_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3] + "..."


def prompt_budget(context_window: int, max_tokens: int) -> int:
    reserved = min(max(1, max_tokens), max(1, context_window // 2))
    return max(8, context_window - reserved)


def compact_messages(
    messages: list[Any],
    *,
    max_tokens: int,
    keep_recent: int = 4,
) -> tuple[list[dict[str, Any]], bool]:
    """Preserve system prompts and the most recent turns; summarize the middle.

    When compaction runs, the returned prompt is estimated to fit ``max_tokens``
    whenever ``max_tokens`` is at least 8.
    """
    normalized = [_as_dict(message) for message in messages]
    if max_tokens <= 0 or estimate_prompt_tokens(normalized) <= max_tokens:
        return normalized, False

    system = [message for message in normalized if message.get("role") == "system"]
    rest = [message for message in normalized if message.get("role") != "system"]
    keep = max(1, keep_recent)
    tail = rest[-keep:] if rest else [{"role": "user", "content": ""}]
    middle = rest[:-keep] if len(rest) > keep else []

    summary_bits: list[str] = []
    for message in middle:
        role = str(message.get("role", "user"))
        text = message_text(message.get("content")).replace("\n", " ")
        summary_bits.append(f"{role}: {_trim_text(text, 120)}")
    compacted = list(system)
    if summary_bits:
        compacted.append({"role": "system", "content": SUMMARY_PREFIX + " | ".join(summary_bits)})
    compacted.extend(dict(message) for message in tail)

    guard = 0
    while estimate_prompt_tokens(compacted) > max_tokens and guard < 48:
        guard += 1
        summary_index = next(
            (
                index
                for index, message in enumerate(compacted)
                if message.get("role") == "system" and str(message.get("content", "")).startswith(SUMMARY_PREFIX)
            ),
            None,
        )
        if summary_index is not None:
            content = str(compacted[summary_index].get("content", ""))
            if len(content) > len(SUMMARY_PREFIX) + 8:
                compacted[summary_index]["content"] = _trim_text(
                    content, max(len(SUMMARY_PREFIX) + 4, len(content) // 2)
                )
                continue
            compacted.pop(summary_index)
            continue
        if len(compacted) > 1:
            victim_index = 0
            if compacted[0].get("role") == "system" and len(compacted) > 2:
                victim_index = 1 if compacted[1] is not compacted[-1] else 0
            if victim_index == 0 and compacted[0].get("role") == "system":
                victim_index = len(compacted) - 2
            victim = compacted[victim_index]
            text = message_text(victim.get("content"))
            if victim is not compacted[-1] and len(text) <= 16:
                compacted.pop(victim_index)
                continue
            victim["content"] = _trim_text(text, max(8, len(text) // 2))
            continue
        final = compacted[-1]
        final["content"] = _trim_text(message_text(final.get("content")), max(4, max_tokens * 2))

    if estimate_prompt_tokens(compacted) > max_tokens and compacted:
        compacted = _hard_cap(compacted, system, max_tokens)

    compacted = _repair_role_alternation(compacted)
    return compacted, True


def _hard_cap(
    compacted: list[dict[str, Any]],
    system: list[dict[str, Any]],
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Keep the original system prompt and the latest turn, then shrink to fit."""
    latest = dict(compacted[-1])
    kept: list[dict[str, Any]] = []
    if system and latest.get("role") != "system":
        kept.append(dict(system[0]))
    kept.append(latest)
    guard = 0
    while estimate_prompt_tokens(kept) > max_tokens and guard < 64:
        guard += 1
        victim = kept[-1]
        if len(kept) > 1 and len(message_text(kept[-1].get("content"))) <= 1:
            victim = kept[0]
        text = message_text(victim.get("content"))
        if len(text) <= 1:
            break
        victim["content"] = _trim_text(text, max(1, len(text) // 2))
    return kept


def _repair_role_alternation(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    repaired: list[dict[str, Any]] = []
    for message in messages:
        current = dict(message)
        if repaired and current.get("role") == repaired[-1].get("role") and current.get("role") != "system":
            previous = repaired[-1]
            previous["content"] = (
                message_text(previous.get("content")) + "\n" + message_text(current.get("content"))
            ).strip()
            continue
        repaired.append(current)
    return repaired


def context_limit_for(target_window: int | None, provider_window: int | None) -> int | None:
    values = [value for value in (target_window, provider_window) if value]
    if not values:
        return None
    return min(values)
