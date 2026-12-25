"""Incremental Server-Sent Events parser and encoder."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class SSEEvent:
    event: str | None
    data: str
    id: str | None = None
    retry: int | None = None

    @property
    def is_done(self) -> bool:
        return self.data.strip() == "[DONE]"


def encode_sse(data: str, *, event: str | None = None, done: bool = False) -> str:
    if done:
        return "data: [DONE]\n\n"
    lines: list[str] = []
    if event:
        lines.append(f"event: {event}")
    payload = data if data else ""
    for line in payload.split("\n"):
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


def parse_sse_block(block: str) -> SSEEvent | None:
    event_name: str | None = None
    event_id: str | None = None
    retry: int | None = None
    data_lines: list[str] = []
    saw_field = False
    for raw_line in block.split("\n"):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if not line or line.startswith(":"):
            continue
        saw_field = True
        if ":" in line:
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""
        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
        elif field == "id":
            event_id = value
        elif field == "retry":
            try:
                retry = int(value)
            except ValueError:
                retry = None
    if not saw_field:
        return None
    return SSEEvent(event=event_name, data="\n".join(data_lines), id=event_id, retry=retry)


class SSEDecoder:
    """Feed arbitrary text chunks and emit complete events."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk: str) -> list[SSEEvent]:
        self._buffer += chunk.replace("\r\n", "\n").replace("\r", "\n")
        events: list[SSEEvent] = []
        while "\n\n" in self._buffer:
            block, self._buffer = self._buffer.split("\n\n", 1)
            parsed = parse_sse_block(block)
            if parsed is not None:
                events.append(parsed)
        return events

    def flush(self) -> list[SSEEvent]:
        if not self._buffer.strip():
            self._buffer = ""
            return []
        parsed = parse_sse_block(self._buffer)
        self._buffer = ""
        return [parsed] if parsed is not None else []


def iter_sse_events(text: str) -> Iterator[SSEEvent]:
    decoder = SSEDecoder()
    yield from decoder.feed(text)
    yield from decoder.flush()


async def aiter_sse_lines(lines: AsyncIterator[str]) -> AsyncIterator[SSEEvent]:
    decoder = SSEDecoder()
    async for line in lines:
        for event in decoder.feed(line if line.endswith("\n") else line + "\n"):
            yield event
    for event in decoder.flush():
        yield event


def collect_data(events: Iterable[SSEEvent]) -> list[str]:
    return [event.data for event in events if event.data]
