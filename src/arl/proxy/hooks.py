"""M3.4 layer 2, step 1: the hook desk. Claude Code calls ARL before and after every tool call.

Claude Code (2.1.295+) supports HTTP hooks: before a tool runs (PreToolUse) and after it succeeds
(PostToolUse) or fails (PostToolUseFailure), it POSTs the event as JSON to a URL from its settings.
The suite passes those settings on the command line (`--settings '<json>'`), with ARL's per-run
address, so nothing in the user's ~/.claude changes and every event carries its run id in the URL:

    POST {arl_base_url}/hooks/PreToolUse          -> {arl}/runs/<ULID>/hooks/PreToolUse

Step 1 only OBSERVES: ARL records facts and answers 200 with an empty body, which Claude Code reads
as "no decision", so the tool call goes on exactly as it would without ARL.

Facts only: event, tool_use_id, tool name, duration and whether a failure was an interrupt. Never the
tool's input or output: ARL already sees both in the model traffic, and they can hold secrets.

What this answers that the model traffic can't: did the tool actually RUN (PostToolUse), FAIL
(PostToolUseFailure), or never get past permissions (a PreToolUse with nothing after it); and how
long it took.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # only for the type hint: suite.py imports this module, so no runtime import
    from arl.suite import ToolFault

HOOK_EVENTS = ("PreToolUse", "PostToolUse", "PostToolUseFailure")
HOOK_TIMEOUT_S = 10  # how long Claude Code waits for ARL before giving up on the hook


@dataclass(frozen=True)
class HookEvent:
    run_id: str
    event: str  # one of HOOK_EVENTS
    tool_use_id: str
    tool_name: str
    duration_ms: int | None = None  # Post* events, when Claude Code sends it
    is_interrupt: bool = False  # PostToolUseFailure: the user/harness interrupted the tool
    injected: str | None = None


def parse_hook_event(run_id: str, event: str, body: object) -> HookEvent | None:
    if event not in HOOK_EVENTS or not isinstance(body, dict):
        return None
    if body.get("hook_event_name") != event:
        return None

    tool_use_id = body.get("tool_use_id")
    tool_name = body.get("tool_name")
    if not isinstance(tool_use_id, str) or not tool_use_id:
        return None
    if not isinstance(tool_name, str) or not tool_name:
        return None

    duration = body.get("duration_ms")
    if isinstance(duration, bool) or not isinstance(duration, int) or duration < 0:
        duration = None

    is_interrupt = (
        event == "PostToolUseFailure" and body.get("is_interrupt") is True
    )
    return HookEvent(run_id, event, tool_use_id, tool_name, duration, is_interrupt)


def claude_code_hook_settings(base_url: str = "{arl_base_url}") -> str:
    settings = {
        "hooks": {
            event: [{
                "hooks": [{
                    "type": "http",
                    "url": f"{base_url}/hooks/{event}",
                    "timeout": HOOK_TIMEOUT_S,
                }]
            }]
            for event in HOOK_EVENTS
        }
    }
    return json.dumps(settings, separators=(",", ":"))


def describe_tool_fault(fault: ToolFault) -> str:
    """'deny' or 'delay 3s': stored with the hook event, so reports can say what ARL did."""
    if fault.kind == "deny":
        return "deny"
    if fault.seconds is None:
        raise ValueError("delay tool fault is missing seconds")
    return f"delay {fault.seconds:g}s"


def deny_body(message: str) -> dict:
    """Claude Code's PreToolUse answer for "don't run this tool"; the reason is shown to Claude."""
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": message,
        }
    }
