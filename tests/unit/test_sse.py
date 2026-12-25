"""SSE parser tests."""

from __future__ import annotations

from cascade.streaming.sse import SSEDecoder, encode_sse, iter_sse_events, parse_sse_block


def test_encode_and_parse_roundtrip() -> None:
    encoded = encode_sse('{"ok":true}')
    events = list(iter_sse_events(encoded + encode_sse("", done=True)))
    assert events[0].data == '{"ok":true}'
    assert events[1].is_done


def test_incremental_chunks() -> None:
    decoder = SSEDecoder()
    assert decoder.feed("data: hel") == []
    events = decoder.feed("lo\n\n")
    assert len(events) == 1
    assert events[0].data == "hello"


def test_multiline_and_comments() -> None:
    block = ": keep-alive\nevent: message\ndata: line1\ndata: line2\nid: 9"
    event = parse_sse_block(block)
    assert event is not None
    assert event.event == "message"
    assert event.data == "line1\nline2"
    assert event.id == "9"


def test_crlf() -> None:
    decoder = SSEDecoder()
    events = decoder.feed("data: abc\r\n\r\n")
    assert events[0].data == "abc"
