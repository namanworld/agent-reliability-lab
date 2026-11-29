"""Spec for the SSE parser (src/arl/proxy/sse.py). Make these pass.

The parser must work on chunks exactly as they come off the network, which split
events (and even UTF-8 characters) at arbitrary byte positions.
"""

import pytest
from proxy_fixtures import EVENTS, STREAM_BYTES

from arl.proxy.sse import SSEEvent, SSEParser


def feed_all(parser: SSEParser, chunks: list[bytes]) -> list[SSEEvent]:
    events = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    return events + parser.flush()


def test_one_complete_event():
    events = SSEParser().feed(b"event: ping\ndata: {\"type\": \"ping\"}\n\n")
    assert events == [SSEEvent(event="ping", data='{"type": "ping"}')]


def test_whole_stream_in_one_chunk():
    events = feed_all(SSEParser(), [STREAM_BYTES])
    assert [e.event for e in events] == [name for name, _ in EVENTS]


@pytest.mark.parametrize("size", [1, 2, 7, 64])
def test_events_split_across_chunks_at_any_byte(size):
    chunks = [STREAM_BYTES[i:i + size] for i in range(0, len(STREAM_BYTES), size)]
    whole = feed_all(SSEParser(), [STREAM_BYTES])
    assert feed_all(SSEParser(), chunks) == whole


def test_incomplete_event_waits_for_the_blank_line():
    parser = SSEParser()
    assert parser.feed(b"event: ping\ndata: {}") == []
    assert parser.feed(b"\n\n") == [SSEEvent("ping", "{}")]


def test_comment_lines_are_ignored():
    # mlx-lm sent ": keepalive 16/17" lines in M0.1; they are comments, not events
    assert SSEParser().feed(b": keepalive 16/17\n\nevent: ping\ndata: x\n\n") == [SSEEvent("ping", "x")]


def test_multiple_data_lines_are_joined_with_newlines():
    assert SSEParser().feed(b"data: line one\ndata: line two\n\n") == [SSEEvent(None, "line one\nline two")]


def test_crlf_line_endings():
    assert SSEParser().feed(b"event: ping\r\ndata: x\r\n\r\n") == [SSEEvent("ping", "x")]


def test_utf8_character_split_across_chunks():
    data = "event: m\ndata: café\n\n".encode()
    split_at = data.index("é".encode()) + 1  # in the middle of the 2-byte é
    events = feed_all(SSEParser(), [data[:split_at], data[split_at:]])
    assert events == [SSEEvent("m", "café")]


def test_flush_returns_a_final_event_without_blank_line():
    parser = SSEParser()
    assert parser.feed(b"event: ping\ndata: x") == []
    assert parser.flush() == [SSEEvent("ping", "x")]
