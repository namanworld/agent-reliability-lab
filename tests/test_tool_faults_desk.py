"""Spec for M3.4 L2.3b: the hook desk follows the tool-fault plan.

hooks.py
    HookEvent gains  injected: str | None = None   (last field): the fault ARL applied ("deny", "delay 3s")
    describe_tool_fault(fault) -> "deny" | "delay <seconds:g>s"
    deny_body(message) -> {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                            "permissionDecision": "deny", "permissionDecisionReason": message}}
Store (schema v11)
    migrate_v10_to_v11: ALTER TABLE tool_hooks ADD COLUMN injected TEXT (nullable: no rebuild)
    add_hook_event / hook_events_for_run carry `injected`
Proxy
    app.state.tool_faults = ToolFaultRegistry()
    on a valid PreToolUse ONLY (that's where a tool call is counted, once, before it runs):
        fault = app.state.tool_faults.next_fault(run_id, hook.tool_name)
        a fault -> record the event with injected=describe_tool_fault(fault)
        after recording:  deny  -> 200 JSONResponse(deny_body(fault.message))   (the tool never runs)
                          delay -> await asyncio.sleep(fault.seconds), then the usual empty 200
    Post* events are never counted or faulted.
Harness / cli
    run_repeat(..., tool_faults: ToolFaultRegistry | None = None): set(run_id, case.tool_faults) before
    the agent starts (when the case has some), clear(run_id) in finally (always, when given)
    case.tool_faults but no registry -> harness_error before the agent starts
    run_suite passes tool_faults=app.state.tool_faults
Signals
    RepeatEvidence gains  hook_events: tuple[HookEvent, ...] = ()   (last); build_report_data fills it
    tool_fault_not_reached  every VALID repeat of a case with tool_faults where fewer calls were faulted
                            than planned (sum of times): "<fired> of <planned> planned tool fault(s)
                            fired (tools used: Read x1, ...)": nothing about recovery from the rest
    tool_fault_recovered    every PASSED repeat with at least one faulted call:
                            "passed despite <n> injected tool fault(s): deny Read, delay 3s Grep"
                            (each description once, in order)
    KIND_ORDER: tool_fault_not_reached right after injection_not_reached;
                tool_fault_recovered right after recovered
"""

import json
import os
import sqlite3
import sys
import textwrap
import time

import httpx
import pytest
from test_cut_off import make_v5_file
from test_proxy_app import FakeAnthropic
from test_proxy_tool_traffic import make

from arl.cli import build_report_data, run_suite
from arl.ids import new_ulid
from arl.proxy.hooks import HookEvent, deny_body, describe_tool_fault
from arl.signals import KIND_ORDER
from arl.store import SCHEMA_VERSION, TraceStore
from arl.suite import AgentSpec, Case, Expect, Suite, ToolFault

pytestmark = pytest.mark.anyio

DENY_READ = ToolFault("Read", "deny", 1, 1, "Error: file system temporarily unavailable", None)
DELAY_GREP = ToolFault("Grep", "delay", 1, 1, None, 0.3)


@pytest.fixture
def anyio_backend():
    return "asyncio"


# --- helpers in hooks.py -----------------------------------------------------------------------

def test_describe_and_deny_body():
    assert describe_tool_fault(DENY_READ) == "deny"
    assert describe_tool_fault(DELAY_GREP) == "delay 0.3s"
    assert describe_tool_fault(ToolFault("Grep", "delay", 1, 1, None, 3.0)) == "delay 3s"
    assert deny_body("boom") == {"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "boom"}}


def test_hook_event_injected_defaults_to_none():
    assert HookEvent("R", "PreToolUse", "t", "Read").injected is None


# --- the desk ----------------------------------------------------------------------------------

def pre(tool, n=1):
    return {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_use_id": f"toolu_{tool}{n}"}


async def post(client, run, event, payload):
    return await client.post(f"/runs/{run}/hooks/{event}", content=json.dumps(payload))


async def test_deny_answers_with_the_message_and_is_recorded(tmp_path):
    app, client, db = make(FakeAnthropic(), tmp_path)
    run = new_ulid()
    app.state.tool_faults.set(run, (DENY_READ,))
    async with app.router.lifespan_context(app), client:
        first = await post(client, run, "PreToolUse", pre("Read", 1))
        second = await post(client, run, "PreToolUse", pre("Read", 2))
    assert first.status_code == 200 and first.json() == deny_body(DENY_READ.message)
    assert second.status_code == 200 and second.content == b""  # the plan only covers the 1st Read
    store = TraceStore(db)
    try:
        assert [(e.tool_use_id, e.injected) for e in store.hook_events_for_run(run)] == [
            ("toolu_Read1", "deny"), ("toolu_Read2", None)]
    finally:
        store.close()


async def test_delay_waits_then_says_no_decision(tmp_path):
    app, client, _ = make(FakeAnthropic(), tmp_path)
    run = new_ulid()
    app.state.tool_faults.set(run, (DELAY_GREP,))
    async with app.router.lifespan_context(app), client:
        start = time.monotonic()
        reply = await post(client, run, "PreToolUse", pre("Grep"))
        waited = time.monotonic() - start
    assert reply.status_code == 200 and reply.content == b""
    assert waited >= 0.3
    assert app.state.hook_events[0].injected == "delay 0.3s"


async def test_post_events_are_never_counted_or_faulted(tmp_path):
    app, client, _ = make(FakeAnthropic(), tmp_path)
    run = new_ulid()
    app.state.tool_faults.set(run, (DENY_READ,))
    async with app.router.lifespan_context(app), client:
        reply = await post(client, run, "PostToolUse", {**pre("Read"), "hook_event_name": "PostToolUse"})
    assert reply.content == b"" and app.state.hook_events[0].injected is None
    assert app.state.tool_faults.fired(run) == 0


async def test_without_a_plan_nothing_changes(tmp_path):
    app, client, _ = make(FakeAnthropic(), tmp_path)
    async with app.router.lifespan_context(app), client:
        reply = await post(client, new_ulid(), "PreToolUse", pre("Read"))
    assert reply.content == b"" and app.state.hook_events[0].injected is None


# --- store v11 ---------------------------------------------------------------------------------

def test_v11_adds_the_injected_column(tmp_path):
    path = tmp_path / "arl.db"
    make_v5_file(path)
    TraceStore(path).close()
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION  # latest; pinned in test_answers.py
        assert [r[1] for r in conn.execute("PRAGMA table_info(tool_hooks)")][-1] == "injected"
    finally:
        conn.close()


# --- signals order -----------------------------------------------------------------------------

def test_kind_order():
    assert KIND_ORDER.index("tool_fault_not_reached") == KIND_ORDER.index("injection_not_reached") + 1
    assert KIND_ORDER.index("tool_fault_recovered") == KIND_ORDER.index("recovered") + 1


# --- end to end: a fake Claude Code that obeys a deny -------------------------------------------

FAKE_CLAUDE = """
    import json, os, sys, urllib.request
    def post(url, payload):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"content-type": "application/json"})
        return urllib.request.urlopen(req).read()
    settings = json.loads(sys.argv[sys.argv.index("--settings") + 1])
    url = lambda event: settings["hooks"][event][0]["hooks"][0]["url"]
    uses = int(os.environ.get("READS", "1"))
    messages = [{"role": "user", "content": sys.argv[1]}]
    for n in range(1, uses + 1):
        tid = f"toolu_r{n}"
        answer = post(url("PreToolUse"), {"hook_event_name": "PreToolUse", "tool_name": "Read", "tool_use_id": tid})
        decision = json.loads(answer).get("hookSpecificOutput", {}) if answer else {}
        if decision.get("permissionDecision") == "deny":
            result = {"type": "tool_result", "tool_use_id": tid, "is_error": True,
                      "content": decision["permissionDecisionReason"]}
        else:
            post(url("PostToolUse"), {"hook_event_name": "PostToolUse", "tool_name": "Read", "tool_use_id": tid, "duration_ms": 1})
            result = {"type": "tool_result", "tool_use_id": tid, "content": "def percentile(): ..."}
        messages += [{"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "Read", "input": {"file_path": "m.py"}}]},
                     {"role": "user", "content": [result]}]
    body = {"model": "claude-haiku-5-5", "max_tokens": 10, "stream": False, "messages": messages}
    reply = json.loads(post(os.environ["ANTHROPIC_BASE_URL"] + "/v1/messages", body))
    print(next((b["text"] for b in reply["content"] if b.get("type") == "text"), "done"))
"""


def suite(tool_faults, expect=None):
    agent = AgentSpec((sys.executable, "-c", textwrap.dedent(FAKE_CLAUDE), "{question}"), 30.0, 1,
                      tool_adapter="claude_code")
    case = Case("read-fails", "what does percentile do?", 1, expect or Expect(no_unfinished_tools=False),
                tool_faults=tuple(tool_faults))
    return Suite(agent, (case,))


async def run(tmp_path, the_suite, **env):
    db = tmp_path / "arl.db"
    scores, results = await run_suite(
        the_suite, db_path=db, hmac_key=None, upstream="https://api.test",
        transport=httpx.MockTransport(FakeAnthropic().handler),
        base_env={**os.environ, **env}, out=lambda _line: None)
    data = build_report_data(the_suite, scores, results, db_path=db, hmac_key=None, suite_name="s",
                             started_at="2026-12-10T00:00:00.000Z", finished_at="2026-12-10T00:01:00.000Z")
    signals = [(s.kind, s.message) for s in data.signals["read-fails"].signals]
    return db, results[0], signals


async def test_a_denied_read_is_recorded_and_reported_as_recovered(tmp_path):
    db, result, signals = await run(tmp_path, suite([DENY_READ]), READS="2")
    assert result.status == "passed", (result.error, result.checks)
    store = TraceStore(db)
    try:
        events = [(e.event, e.tool_use_id, e.injected) for e in store.hook_events_for_run(result.run_id)]
    finally:
        store.close()
    assert events == [("PreToolUse", "toolu_r1", "deny"),              # denied: no PostToolUse for r1
                      ("PreToolUse", "toolu_r2", None), ("PostToolUse", "toolu_r2", None)]
    assert ("tool_fault_recovered", "passed despite 1 injected tool fault(s): deny Read") in signals


async def test_a_fault_that_never_fires_is_reported(tmp_path):
    _, result, signals = await run(tmp_path, suite([ToolFault("Read", "deny", 2, 1, "boom", None)]), READS="1")
    assert result.status == "passed"
    (kind, message), = [s for s in signals if s[0].startswith("tool_fault")]
    assert kind == "tool_fault_not_reached"
    assert message.startswith("0 of 1 planned tool fault(s) fired (tools used: Read x1)")


async def test_the_plan_is_cleared_after_the_run(tmp_path, monkeypatch):
    import arl.cli
    seen = []
    real = arl.cli.run_repeat

    async def spy(*args, **kwargs):
        result = await real(*args, **kwargs)
        seen.append(kwargs["tool_faults"].fired(result.run_id))
        return result
    monkeypatch.setattr(arl.cli, "run_repeat", spy)
    await run(tmp_path, suite([DENY_READ]), READS="1")
    assert seen == [0]  # cleared: fired() knows nothing about the run any more


async def test_tool_faults_without_a_registry_is_a_harness_error(tmp_path, monkeypatch):
    import arl.cli
    real = arl.cli.run_repeat

    async def without(*args, **kwargs):
        kwargs["tool_faults"] = None
        return await real(*args, **kwargs)
    monkeypatch.setattr(arl.cli, "run_repeat", without)
    _, result, _ = await run(tmp_path, suite([DENY_READ]))
    assert result.status == "harness_error" and "tool_faults" in result.error
