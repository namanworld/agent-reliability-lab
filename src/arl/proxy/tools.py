"""M2.3 Step 1: see tool calls and their results in the model traffic, and store them safely.

WHERE TOOL CALLS SHOW UP
The LLM proxy can't see tools run (they run inside the agent), but both halves travel
through the model API:
  - the model's RESPONSE asks for a tool: a tool_use block. Its arguments arrive in pieces:
        content_block_start  {"content_block": {"type": "tool_use", "id": ..., "name": ..., "input": {}}}
        content_block_delta  {"delta": {"type": "input_json_delta", "partial_json": "{\\"pa"}}
        content_block_delta  {"delta": {"type": "input_json_delta", "partial_json": "th\\": \\"a.py\\"}"}
        content_block_stop
    The pieces split anywhere (mid-string), like SSE chunks, so join them per block index and
    parse only at content_block_stop. If the stream ends before the stop, the block is cut off
    even when its accumulated JSON happens to parse.
  - the agent's NEXT REQUEST reports what happened: tool_result blocks appear in user messages
    after the last assistant message. Some clients append system messages afterward.

WHAT WE STORE (the policy decided in M2.3 design)
  default   name, id, HMAC of the canonical arguments, key id, status, result size. No content.
  opt-in    also the arguments and the result, redacted and truncated.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path

KEY_ENV = "ARL_HMAC_KEY"  # optional: 64 hex chars (32 bytes)
KEY_BYTES = 32


# ---------------------------------------------------------------- tool calls in a response


@dataclass
class ToolUse:
    tool_use_id: str
    name: str
    args: dict | None  # None when the arguments never completed or didn't parse
    args_ok: bool  # False -> status "invalid_args" when the block is complete
    complete: bool = True  # False until content_block_stop arrives


class ToolUseAssembler:
    def __init__(self) -> None:
        self._active: dict[int, tuple[str, str, list[str]]] = {}
        self._completed: dict[int, ToolUse] = {}

    def on_event(self, body: dict) -> None:
        if not isinstance(body, dict):
            return

        event_type = body.get("type")
        index = body.get("index")
        if type(index) is not int:
            return

        if event_type == "content_block_start":
            block = body.get("content_block")
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                return
            tool_id = block.get("id")
            name = block.get("name")
            if isinstance(tool_id, str) and isinstance(name, str):
                self._active[index] = (tool_id, name, [])

        elif event_type == "content_block_delta":
            active = self._active.get(index)
            delta = body.get("delta")
            if active is None or not isinstance(delta, dict):
                return
            piece = delta.get("partial_json")
            if delta.get("type") == "input_json_delta" and isinstance(piece, str):
                active[2].append(piece)

        elif event_type == "content_block_stop":
            active = self._active.pop(index, None)
            if active is None:
                return

            tool_id, name, pieces = active
            try:
                args = json.loads("".join(pieces)) if pieces else {}
            except (ValueError, RecursionError):
                args = None

            ok = isinstance(args, dict)
            self._completed[index] = ToolUse(
                tool_use_id=tool_id,
                name=name,
                args=args if ok else None,
                args_ok=ok,
            )

    def finish(self) -> list[ToolUse]:
        uses = dict(self._completed)
        for index, (tool_id, name, _) in self._active.items():
            uses[index] = ToolUse(tool_id, name, None, False, complete=False)
        return [uses[index] for index in sorted(uses)]


def tool_uses_from_message(message: dict) -> list[ToolUse]:
    if not isinstance(message, dict):
        return []
    content = message.get("content")
    if not isinstance(content, list):
        return []

    uses = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "tool_use":
            continue
        tool_id = block.get("id")
        name = block.get("name")
        if not isinstance(tool_id, str) or not isinstance(name, str):
            continue
        args = block.get("input")
        ok = isinstance(args, dict)
        uses.append(ToolUse(tool_id, name, args if ok else None, ok))
    return uses


# ---------------------------------------------------------------- results in the next request


@dataclass
class ToolResult:
    tool_use_id: str
    is_error: bool
    text: str  # the result as text (see result_text)
    call: ToolUse | None  # the matching tool_use from the request's history, if present


def result_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    parts = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
        else:
            parts.append(f"[{block_type}]")
    return "\n".join(parts)


def new_tool_results(request_body: dict) -> list[ToolResult]:
    if not isinstance(request_body, dict):
        return []
    messages = request_body.get("messages")
    if not isinstance(messages, list) or not messages:
        return []

    assistant_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], dict)
            and messages[index].get("role") == "assistant"
        ),
        None,
    )

    if assistant_index is None:
        last = messages[-1]
        if not isinstance(last, dict) or last.get("role") != "user":
            return []
        result_messages = [last]
        calls_by_id: dict[str, ToolUse] = {}
    else:
        assistant = messages[assistant_index]
        if not isinstance(assistant, dict):
            return []
        calls_by_id = {
            use.tool_use_id: use
            for use in tool_uses_from_message(assistant)
        }
        result_messages = messages[assistant_index + 1 :]

    results = []
    for message in result_messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue

        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            tool_id = block.get("tool_use_id")
            if not isinstance(tool_id, str):
                continue
            results.append(
                ToolResult(
                    tool_use_id=tool_id,
                    is_error=block.get("is_error") is True,
                    text=result_text(block.get("content")),
                    call=calls_by_id.get(tool_id),
                )
            )
    return results


# ---------------------------------------------------------------- hashing arguments


def canonical_json(args: object) -> str:
    return json.dumps(
        args,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def load_or_create_key(path: Path) -> bytes:
    env_key = os.environ.get(KEY_ENV)
    if env_key is not None:
        if re.fullmatch(r"[0-9a-fA-F]{64}", env_key) is None:
            raise ValueError(f"{KEY_ENV} must contain exactly 64 hexadecimal characters")
        return bytes.fromhex(env_key)

    if path.exists():
        if path.stat().st_mode & 0o077:
            raise PermissionError(f"HMAC key file must be private: {path}")
        key = path.read_bytes()
        if len(key) != KEY_BYTES:
            raise ValueError(f"HMAC key file must contain exactly {KEY_BYTES} bytes")
        return key

    path.parent.mkdir(parents=True, exist_ok=True)
    key = os.urandom(KEY_BYTES)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(key)
    return key


def key_id(key: bytes) -> str:
    return hashlib.sha256(key).hexdigest()[:8]


def args_hmac(key: bytes, args: object) -> str:
    message = canonical_json(args).encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


# ---------------------------------------------------------------- opt-in content: redact, truncate

# ARL's own copy (arl must not import pulse). Order matters: the specific patterns first.
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL)),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}")),
    ("openai_key", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}")),
]


def redact(text: str) -> str:
    for name, pattern in SECRET_PATTERNS:
        text = pattern.sub(f"[REDACTED:{name}]", text)
    return text


def truncate(text: str, max_bytes: int = 2048) -> str:
    if max_bytes < 0:
        raise ValueError("max_bytes cannot be negative")

    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text

    prefix = encoded[:max_bytes].decode("utf-8", errors="ignore")
    removed = len(encoded) - len(prefix.encode("utf-8"))
    return f"{prefix}...[truncated {removed} bytes]"


def normalize_arg(value: object) -> object:
    if isinstance(value, str) and value:
        return posixpath.normpath(value)
    return value


def arg_hmacs(key: bytes, args: dict) -> list[str]:
    return sorted(
        args_hmac(key, [name, normalize_arg(value)])
        for name, value in args.items()
    )