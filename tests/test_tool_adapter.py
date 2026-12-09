"""Spec for M3.4 layer 2, step 2 (L2.2): the tool adapter as ONE config line.

    agent:
      command: ["claude", "-p", "{question}", ...]
      tool_adapter: claude_code          # default "none"

Suite (suite.py)
    TOOL_ADAPTERS = ("none", "claude_code")
    AgentSpec.tool_adapter: str = "none"   (last field)
    parse_tool_adapter(value, command) -> str
        not in TOOL_ADAPTERS -> SuiteError("agent.tool_adapter: ...")
        claude_code with "--settings" already in the command -> SuiteError naming --settings
        (ARL adds it; two would be ambiguous)
build_command(agent, question, base_url)
    with tool_adapter "claude_code" AND a base_url: append ["--settings", claude_code_hook_settings(base_url)]
    so every run gets ITS OWN hook address. Setup commands are never touched.
Harness (no silent downgrade)
    tool_adapter != "none", and some tool really ran in the model traffic (a tool_calls row with
    status "ok" or "error"), but the hook desk got NO event for the run -> harness_error
    ("tool_adapter claude_code: tools ran but the agent never called ARL's hook desk ...").
    A run with no tool calls at all is fine: nothing to report.
"""

import json
import os
import sys
import textwrap

import httpx
import pytest
from test_proxy_app import FakeAnthropic

from arl.cli import run_suite
from arl.proxy.hooks import claude_code_hook_settings
from arl.store import TraceStore
from arl.suite import (
    TOOL_ADAPTERS,
    AgentSpec,
    Case,
    Expect,
    Suite,
    SuiteError,
    build_command,
    load_suite,
    parse_tool_adapter,
)

PY = sys.executable


@pytest.fixture
def anyio_backend():
    return "asyncio"


# --- suite -------------------------------------------------------------------------------------

def suite_yaml(extra, command='["claude", "-p", "{question}"]'):
    return f"agent: {{command: {command}{extra}}}\ncases: [{{id: c, question: q}}]"


def test_adapters():
    assert TOOL_ADAPTERS == ("none", "claude_code")
    assert AgentSpec(("a",), 1.0, 1).tool_adapter == "none"
    assert load_suite(suite_yaml("")).agent.tool_adapter == "none"
    assert load_suite(suite_yaml(", tool_adapter: claude_code")).agent.tool_adapter == "claude_code"


@pytest.mark.parametrize("bad", ["goose", "Claude_Code", "true", "[claude_code]"])
def test_unknown_adapters_are_rejected(bad):
    with pytest.raises(SuiteError, match="agent.tool_adapter"):
        load_suite(suite_yaml(f", tool_adapter: {bad}"))


def test_the_suite_may_not_bring_its_own_settings():
    with pytest.raises(SuiteError, match="--settings"):
        load_suite(suite_yaml(", tool_adapter: claude_code", command='["claude", "-p", "{question}", "--settings", "{}"]'))
    assert parse_tool_adapter("none", ["claude", "--settings", "{}"]) == "none"  # fine without the adapter


# --- build_command -----------------------------------------------------------------------------

def test_build_command_appends_this_runs_hook_settings():
    agent = AgentSpec(("claude", "-p", "{question}"), 1.0, 1, tool_adapter="claude_code")
    argv = build_command(agent, "hi", base_url="http://127.0.0.1:9/runs/RUN1")
    assert argv == ["claude", "-p", "hi", "--settings", claude_code_hook_settings("http://127.0.0.1:9/runs/RUN1")]


def test_build_command_without_the_adapter_or_without_a_base_url_is_unchanged():
    plain = AgentSpec(("claude", "-p", "{question}"), 1.0, 1)
    assert build_command(plain, "hi", base_url="http://x") == ["claude", "-p", "hi"]
    adapted = AgentSpec(("claude", "-p", "{question}"), 1.0, 1, tool_adapter="claude_code")
    assert build_command(adapted, "hi") == ["claude", "-p", "hi"]


# --- end to end: a fake "Claude Code" that reads --settings and phones the hook desk -----------

FAKE_CLAUDE = """
    import json, os, sys, urllib.request
    def post(url, payload):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"content-type": "application/json"})
        return urllib.request.urlopen(req).read()
    settings = json.loads(sys.argv[sys.argv.index("--settings") + 1]) if "--settings" in sys.argv else None
    # pretend we just ran Bash: phone the desk (if we got settings and are allowed to), then tell the model
    if settings and not os.environ.get("SKIP_HOOKS"):
        for event in ("PreToolUse", "PostToolUse"):
            url = settings["hooks"][event][0]["hooks"][0]["url"]
            payload = {"hook_event_name": event, "tool_name": "Bash", "tool_use_id": "toolu_9",
                       "tool_input": {"command": "ls"}}
            if event == "PostToolUse":
                payload["duration_ms"] = 5
            post(url, payload)
    messages = [{"role": "user", "content": sys.argv[1]}]
    if not os.environ.get("NO_TOOLS"):
        messages += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_9", "name": "Bash", "input": {"command": "ls"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_9", "content": "a.py"}]},
        ]
    body = {"model": "claude-haiku-5-5", "max_tokens": 10, "stream": False, "messages": messages}
    reply = post(os.environ["ANTHROPIC_BASE_URL"] + "/v1/messages", body)
    blocks = json.loads(reply)["content"]
    print(next((b["text"] for b in blocks if b.get("type") == "text"), "done"))
"""


def suite(adapter="claude_code"):
    agent = AgentSpec((PY, "-c", textwrap.dedent(FAKE_CLAUDE), "{question}"), 30.0, 1, tool_adapter=adapter)
    return Suite(agent, (Case("c", "hi", 1, Expect(no_unfinished_tools=False)),))


async def run(tmp_path, the_suite, **env):
    db = tmp_path / "arl.db"
    _, (result,) = await run_suite(
        the_suite, db_path=db, hmac_key=None, upstream="https://api.test",
        transport=httpx.MockTransport(FakeAnthropic().handler),
        base_env={**os.environ, **env}, out=lambda _line: None)
    return db, result


@pytest.mark.anyio
async def test_the_agent_gets_its_hook_address_and_the_desk_records_its_calls(tmp_path):
    db, result = await run(tmp_path, suite())
    assert result.status == "passed", (result.error, result.checks)
    store = TraceStore(db)
    try:
        events = store.hook_events_for_run(result.run_id)
    finally:
        store.close()
    assert [(e.event, e.tool_name, e.tool_use_id, e.duration_ms) for e in events] == [
        ("PreToolUse", "Bash", "toolu_9", None), ("PostToolUse", "Bash", "toolu_9", 5)]


@pytest.mark.anyio
async def test_tools_ran_but_no_hook_calls_is_a_harness_error(tmp_path):
    _, result = await run(tmp_path, suite(), SKIP_HOOKS="1")
    assert result.status == "harness_error"
    assert "never called ARL's hook desk" in result.error


@pytest.mark.anyio
async def test_no_tools_and_no_hook_calls_is_fine(tmp_path):
    _, result = await run(tmp_path, suite(), SKIP_HOOKS="1", NO_TOOLS="1")
    assert result.status == "passed", (result.error, result.checks)


@pytest.mark.anyio
async def test_without_the_adapter_nothing_is_required(tmp_path):
    _, result = await run(tmp_path, suite(adapter="none"))
    assert result.status == "passed", (result.error, result.checks)


def test_the_settings_survive_as_one_argument():
    # the JSON goes to Claude Code as ONE argv item (no shell), so its quotes and braces need no escaping
    agent = AgentSpec(("claude", "-p", "{question}"), 1.0, 1, tool_adapter="claude_code")
    argv = build_command(agent, "what's {up}?", base_url="http://127.0.0.1:9/runs/R")
    assert argv[2] == "what's {up}?" and json.loads(argv[-1])["hooks"]
