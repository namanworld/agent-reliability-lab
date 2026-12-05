"""Step 1: parse Server-Sent Events (SSE) from raw bytes, chunk by chunk.

WHY THIS EXISTS
The proxy forwards bytes to the agent untouched, but it also wants to *read* them
(to record TTFT, tokens, tool calls). The network hands it arbitrary chunks: one chunk
may hold three events, half an event, or half of a UTF-8 character. So the parser
keeps a buffer and only emits an event once it is complete.

THE WIRE FORMAT (what Anthropic sends; you saw it with curl in M0.1)
    event: content_block_delta\\n
    data: {"type": "content_block_delta", ...}\\n
    \\n                      <- a blank line ends the event
Rules (from the SSE standard, simplified to what we need):
    - "event: NAME"  sets the event name (optional; may be missing -> None)
    - "data: TEXT"   adds a data line; several data lines are joined with "\\n"
    - a line starting with ":" is a comment (e.g. ": keepalive 16/17") -> ignore
    - after the colon, ONE leading space is removed if present
    - lines may end in "\\r\\n" instead of "\\n"
    - an event with neither a name nor data is not an event (skip it)

`SSEParser` buffers incoming bytes and emits complete events, preserving partial events between
chunks and decoding UTF-8 incrementally.
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass


@dataclass
class SSEEvent:
    event: str | None  # e.g. "content_block_delta", or None if no "event:" line
    data: str  # the data lines joined with "\n" (usually one JSON string)


class SSEParser:
    def __init__(self) -> None:
        # An incremental decoder remembers a half-received UTF-8 character between
        # chunks instead of raising or producing garbage (see the café test).
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self._buffer = ""  # decoded text not yet turned into events

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        decoded = self._decoder.decode(chunk)
        self._buffer += decoded
        self._buffer = self._buffer.replace("\r\n", "\n")

        events: list[SSEEvent] = []

        while "\n\n" in self._buffer:
            block, self._buffer = self._buffer.split("\n\n", 1)
            event = self._parse_block(block)
            if event is not None:
                events.append(event)

        return events

    def flush(self) -> list[SSEEvent]:
        remaining = self._decoder.decode(b"", final=True)
        self._buffer += remaining
        self._buffer = self._buffer.replace("\r\n", "\n")

        block = self._buffer.strip("\n")
        self._buffer = ""

        if not block:
            return []

        event = self._parse_block(block)
        return [event] if event is not None else []

    @staticmethod
    def _parse_block(block: str) -> SSEEvent | None:
        event_name: str | None = None
        data_lines: list[str] = []

        for line in block.split("\n"):
            if not line or line.startswith(":"):
                continue

            field, value = line.split(":", 1)
            value = value.removeprefix(" ")

            if field == "event":
                event_name = value
            elif field == "data":
                data_lines.append(value)

        if event_name is None and not data_lines:
            return None

        return SSEEvent(
            event=event_name,
            data="\n".join(data_lines),
        )