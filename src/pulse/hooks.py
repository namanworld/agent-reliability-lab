"""PulseAgent speaks Claude Code's HTTP hook protocol (M3.4 L2.4).

Instead of a PulseAgent-only way for ARL to reach its tools, PulseAgent reads the same `--settings` hook
JSON Claude Code reads and calls the same URLs with the same messages. ARL's `tool_adapter: claude_code`
then works unchanged, and so would any other agent that adopts the protocol.

    before a tool:  POST {"hook_event_name": "PreToolUse", "tool_name", "tool_use_id", "tool_input"}
                    a JSON answer with hookSpecificOutput.permissionDecision == "deny" -> don't run the
                    tool; the model gets the permissionDecisionReason as the tool's error
    after a tool:   POST PostToolUse (+ duration_ms) when it worked, PostToolUseFailure (+ error,
                    duration_ms) when it failed. Never sent for a denied tool: it didn't run.

Fail open, like Claude Code's default: if a hook can't be reached, times out, or answers something odd,
the tool call goes on as if there were no hook. A broken observer must never break the agent.
Only "http" hooks are supported; other hook types in the settings are ignored.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import httpx

EVENTS = ("PreToolUse", "PostToolUse", "PostToolUseFailure")
DEFAULT_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class HttpHook:
    url: str
    timeout_s: float = DEFAULT_TIMEOUT_S


def parse_settings(settings: object) -> dict[str, list[HttpHook]]:
    """{event: [HttpHook, ...]} from Claude Code's settings shape. Anything unusable is skipped."""
    if not isinstance(settings, dict) or not isinstance(settings.get("hooks"), dict):
        return {}

    parsed: dict[str, list[HttpHook]] = {}
    for event in EVENTS:
        groups = settings["hooks"].get(event)
        if not isinstance(groups, list):
            continue
        hooks = []
        for group in groups:
            if not isinstance(group, dict) or not isinstance(group.get("hooks"), list):
                continue
            for entry in group["hooks"]:
                if (
                    not isinstance(entry, dict)
                    or entry.get("type") != "http"
                    or not isinstance(entry.get("url"), str)
                    or not entry["url"]
                ):
                    continue
                timeout = entry.get("timeout")
                if (
                    isinstance(timeout, bool)
                    or not isinstance(timeout, (int, float))
                    or not math.isfinite(timeout)
                    or timeout <= 0
                ):
                    timeout = DEFAULT_TIMEOUT_S
                hooks.append(HttpHook(entry["url"], float(timeout)))
        if hooks:
            parsed[event] = hooks
    return parsed


class ToolHooks:
    def __init__(self, hooks: dict[str, list[HttpHook]], *, client: httpx.Client | None = None) -> None:
        self.hooks = hooks
        self.client = client or httpx.Client()

    @classmethod
    def from_settings_json(cls, text: str | None, **kwargs: Any) -> ToolHooks | None:
        """None when there's no text or no usable hook (so the agent runs exactly as without hooks).
        Text that isn't JSON raises ValueError: a typo in --settings should fail loudly at startup."""
        if not text:
            return None
        hooks = parse_settings(json.loads(text))
        return cls(hooks, **kwargs) if hooks else None

    def _post(self, event: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """POST {"hook_event_name": event, **payload} to every hook of this event; the JSON-object
        answers. FAIL OPEN: httpx.HTTPError, non-2xx, empty or non-JSON bodies are skipped."""
        answers = []
        for hook in self.hooks.get(event, []):
            try:
                response = self.client.post(
                    hook.url,
                    json={"hook_event_name": event, **payload},
                    timeout=hook.timeout_s,
                )
                if not response.is_success:
                    continue
                answer = response.json()
            except (httpx.HTTPError, httpx.InvalidURL, ValueError):
                continue
            if isinstance(answer, dict):
                answers.append(answer)
        return answers

    def pre_tool_use(self, tool_name: str, tool_use_id: str, tool_input: dict[str, Any]) -> str | None:
        """The deny reason if any hook says deny, else None (run the tool)."""
        answers = self._post(
            "PreToolUse",
            {
                "tool_name": tool_name,
                "tool_use_id": tool_use_id,
                "tool_input": tool_input,
            },
        )
        for answer in answers:
            specific = answer.get("hookSpecificOutput")
            if (
                isinstance(specific, dict)
                and specific.get("permissionDecision") == "deny"
            ):
                reason = specific.get("permissionDecisionReason")
                return (
                    reason
                    if isinstance(reason, str) and reason
                    else "Blocked by a PreToolUse hook."
                )
        return None

    def post_tool_use(self, tool_name: str, tool_use_id: str, duration_ms: int, *, ok: bool,
                      error: str | None = None) -> None:
        """PostToolUse {tool_name, tool_use_id, duration_ms} when ok; PostToolUseFailure, plus "error", when not."""
        event = "PostToolUse" if ok else "PostToolUseFailure"
        payload: dict[str, Any] = {
            "tool_name": tool_name,
            "tool_use_id": tool_use_id,
            "duration_ms": duration_ms,
        }
        if not ok:
            payload["error"] = error or "Tool failed."
        self._post(event, payload)
