"""Step 2: turn the events of one model call into a CallRecord.

WHY THIS EXISTS
A trace is only as useful as what it records. One CallRecord per model call answers:
which model, how long until the first visible output, how long in total, how many
tokens (and how many from the cache), why it stopped, and which tools it asked for.
In M2.2 these go into SQLite; for now they are appended to a JSONL file.

IMPORTANT DESIGN RULE
ARL must work with ANY agent, so this file must NOT import anything from `pulse`.
Yes, pulse.llm.anthropic_provider.parse_events already does similar work. Copying the
small part you need keeps the dependency pointing one way (pulse may use arl, never
the reverse). That's the boundary from the plan: "arl never imports from pulse".

DEFINITIONS (same as Phase 1, so numbers stay comparable)
  ttft_ms        time of the first VISIBLE output: a text_delta whose text isn't only
                 whitespace, OR the start of a tool_use block. Not message_start, not ping.
  input_tokens   uncached + cache_read + cache_write (the API's input_tokens is only the
                 uncached part)
  output_tokens  from the final message_delta's usage
  tool_calls     names of tool_use blocks, in order
  outcome        completed, incomplete, client_disconnected, upstream_error, or injected
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from arl.proxy.sse import SSEEvent
from arl.proxy.tools import (
    ToolUse,
    ToolUseAssembler,
    new_tool_results,
    tool_uses_from_message,
)

CallOutcome = Literal["completed", "incomplete", "client_disconnected", "upstream_error", "injected"]


def _read_usage(usage: object) -> tuple[int, int, int, int | None]:
    if not isinstance(usage, dict):
        return 0, 0, 0, None

    uncached = usage.get("input_tokens") or 0
    cache_read = usage.get("cache_read_input_tokens") or 0
    cache_write = usage.get("cache_creation_input_tokens") or 0
    output = usage.get("output_tokens")

    if not isinstance(uncached, int):
        uncached = 0
    if not isinstance(cache_read, int):
        cache_read = 0
    if not isinstance(cache_write, int):
        cache_write = 0
    if not isinstance(output, int):
        output = None

    return uncached + cache_read + cache_write, cache_read, cache_write, output


@dataclass
class CallRecord:
    id: str  # uuid4 hex, unique per call
    started_at: str  # UTC wall-clock time the call began, ISO 8601 milliseconds
    model: str | None
    stream: bool
    status: int  # HTTP status returned by the API (or 502 if unreachable)
    outcome: CallOutcome
    ttft_ms: float | None
    total_ms: float
    input_tokens: int | None
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int | None
    stop_reason: str | None
    tool_calls: list[str] = field(default_factory=list)
    error: str | None = None  # upstream error type or proxy exception class name
    run_id: str | None = None
    injected: str | None = None  # Description of a fault ARL injected, if any

class CallRecorder:
    """Collects facts about one call as its events pass through, then builds a CallRecord."""

    def __init__(self, request_body: dict, stream: bool, run_id: str | None = None):
        self.model = request_body.get("model")
        self.stream = stream
        self.started_at = (
            datetime.now(UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        self.run_id = run_id
        self._assembler = ToolUseAssembler()
        self.ttft_ms: float | None = None
        self.input_tokens: int | None = None
        self.cache_read_tokens = 0
        self.cache_write_tokens = 0
        self.output_tokens: int | None = None
        self.stop_reason: str | None = None
        self.tool_calls: list[str] = []
        self.tool_results = new_tool_results(request_body)
        self.error: str | None = None
        self.outcome: CallOutcome = "incomplete" if stream else "completed"
        self.injected: str | None = None
        self._json_uses: list[ToolUse] = []

    def on_event(self, event: SSEEvent, elapsed_ms: float) -> None:
        try:
            body = json.loads(event.data)
        except (json.JSONDecodeError, TypeError):
            return

        if not isinstance(body, dict):
            return

        self._assembler.on_event(body)
        event_type = body.get("type")

        if event_type == "message_start":
            message = body.get("message")
            if not isinstance(message, dict):
                return
            input_tokens, cache_read, cache_write, _ = _read_usage(message.get("usage"))
            self.input_tokens = input_tokens
            self.cache_read_tokens = cache_read
            self.cache_write_tokens = cache_write

        elif event_type == "content_block_start":
            content_block = body.get("content_block")
            if not isinstance(content_block, dict):
                return
            if content_block.get("type") == "tool_use":
                name = content_block.get("name")
                if isinstance(name, str) and name:
                    self.tool_calls.append(name)
                if self.ttft_ms is None:
                    self.ttft_ms = elapsed_ms

        elif event_type == "content_block_delta":
            delta = body.get("delta")
            if not isinstance(delta, dict):
                return
            text = delta.get("text")
            if (
                delta.get("type") == "text_delta"
                and isinstance(text, str)
                and text.strip()
                and self.ttft_ms is None
            ):
                self.ttft_ms = elapsed_ms

        elif event_type == "message_delta":
            delta = body.get("delta")
            if isinstance(delta, dict):
                self.stop_reason = delta.get("stop_reason")
            _, _, _, output = _read_usage(body.get("usage"))
            self.output_tokens = output

        elif event_type == "error":
            error = body.get("error")
            if isinstance(error, dict):
                error_type = error.get("type")
                if isinstance(error_type, str):
                    self.error = error_type
                    self.outcome = "upstream_error"

        elif event_type == "message_stop" and self.outcome == "incomplete":
            self.outcome = "completed"

    def on_json(self, body: dict, elapsed_ms: float) -> None:
        if not isinstance(body, dict):
            return

        self._json_uses = tool_uses_from_message(body)

        input_tokens, cache_read, cache_write, output = _read_usage(body.get("usage"))
        self.input_tokens = input_tokens
        self.cache_read_tokens = cache_read
        self.cache_write_tokens = cache_write

        self.output_tokens = output
        self.stop_reason = body.get("stop_reason")

        content = body.get("content")
        if not isinstance(content, list):
            return

        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "tool_use":
                name = item.get("name")
                if isinstance(name, str) and name:
                    self.tool_calls.append(name)

    def tool_uses(self) -> list[ToolUse]:
        if self.stream:
            return self._assembler.finish()
        return list(self._json_uses)

    def finish(
        self,
        status: int,
        total_ms: float,
        error: str | None = None,
    ) -> CallRecord:
        return CallRecord(
            id=uuid.uuid4().hex,
            started_at=self.started_at,
            model=self.model,
            stream=self.stream,
            status=status,
            outcome=self.outcome,
            ttft_ms=self.ttft_ms,
            total_ms=total_ms,
            input_tokens=self.input_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens,
            output_tokens=self.output_tokens,
            stop_reason=self.stop_reason,
            tool_calls=list(self.tool_calls),
            error=self.error or error,
            run_id=self.run_id,
            injected=self.injected,
        )


def append_jsonl(path: Path, record: CallRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    line = json.dumps(asdict(record), ensure_ascii=False)
    with path.open("a", encoding="utf-8") as file:
        file.write(line + "\n")
