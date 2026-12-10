"""Spec for M3.4 L2.4: PulseAgent speaks Claude Code's HTTP hook protocol. Read src/pulse/hooks.py's docstring.

src/pulse/hooks.py
    EVENTS = ("PreToolUse", "PostToolUse", "PostToolUseFailure"); DEFAULT_TIMEOUT_S = 10.0
    HttpHook(url, timeout_s=DEFAULT_TIMEOUT_S)   frozen
    parse_settings(settings) -> {event: [HttpHook, ...]}
        Claude Code's shape: {"hooks": {event: [{"hooks": [{"type": "http", "url": ..., "timeout": ...}]}]}}
        only EVENTS, only type "http", only non-empty string urls; a missing/odd timeout (bool, <= 0,
        not a number) -> DEFAULT_TIMEOUT_S. Anything malformed is skipped, never an exception.
    ToolHooks(hooks, *, client=None)              client: an httpx.Client (tests pass a MockTransport one)
        from_settings_json(text, **kw) -> ToolHooks | None
            None for empty/None text or no usable hook; invalid JSON raises ValueError (fail loudly at start)
        pre_tool_use(tool_name, tool_use_id, tool_input) -> str | None
            POSTs {"hook_event_name": "PreToolUse", "tool_name", "tool_use_id", "tool_input"} to every
            PreToolUse hook; returns the permissionDecisionReason of the first "deny" answer
            ("Blocked by a PreToolUse hook." if the reason is missing), else None
        post_tool_use(tool_name, tool_use_id, duration_ms, *, ok, error=None)
            ok -> PostToolUse {"tool_name", "tool_use_id", "duration_ms"}
            not ok -> PostToolUseFailure, same plus "error"
        FAIL OPEN: connection errors, timeouts, non-2xx, empty or non-JSON bodies -> as if no hook
Agent (src/pulse/agent.py)
    Agent(..., hooks: ToolHooks | None = None)
    _run_tool with hooks: pre_tool_use first (tool_input = the call's arguments as a dict, {} if they
        aren't a JSON object); a deny reason -> ToolRun(ok=False, output="Error: <reason>"), the tool is
        NOT run and post_tool_use is NOT called. Otherwise run the tool, then post_tool_use with the tool's
        own duration (ms, int) and ok / error (the "Error: ..." output).
scripts/ask.py
    --settings TEXT  -> Agent(..., hooks=ToolHooks.from_settings_json(a.settings))
"""

import json
import threading
import time
from pathlib import Path

import httpx
import pytest
from test_agent import FakeProvider, answer, tool_turn

from arl.ids import new_ulid
from arl.proxy.hooks import claude_code_hook_settings
from arl.suite import ToolFault
from pulse.agent import Agent
from pulse.hooks import DEFAULT_TIMEOUT_S, EVENTS, HttpHook, ToolHooks, parse_settings
from pulse.tools.read_file import READ_FILE
from pulse.tools.search_code import SEARCH_CODE

SETTINGS = json.loads(claude_code_hook_settings("http://arl.test/runs/R"))  # exactly what ARL sends


# --- parse_settings ----------------------------------------------------------------------------

def test_reads_what_arl_sends():
    hooks = parse_settings(SETTINGS)
    assert list(hooks) == list(EVENTS)
    assert hooks["PreToolUse"] == [HttpHook("http://arl.test/runs/R/hooks/PreToolUse", 10.0)]


@pytest.mark.parametrize("settings", [None, [], {"hooks": []}, {"hooks": {"PreToolUse": "x"}},
                                      {"hooks": {"PreToolUse": [{"hooks": [{"type": "command", "command": "x"}]}]}},
                                      {"hooks": {"PreToolUse": [{"hooks": [{"type": "http", "url": ""}]}]}},
                                      {"hooks": {"Stop": [{"hooks": [{"type": "http", "url": "http://x"}]}]}}])
def test_unusable_settings_give_no_hooks(settings):
    assert parse_settings(settings) == {}


@pytest.mark.parametrize("timeout", [True, 0, -1, "5", None])
def test_odd_timeouts_fall_back(timeout):
    settings = {"hooks": {"PreToolUse": [{"hooks": [{"type": "http", "url": "http://x", "timeout": timeout}]}]}}
    assert parse_settings(settings)["PreToolUse"][0].timeout_s == DEFAULT_TIMEOUT_S


def test_from_settings_json():
    assert ToolHooks.from_settings_json(None) is None
    assert ToolHooks.from_settings_json("") is None
    assert ToolHooks.from_settings_json('{"hooks": {}}') is None
    assert ToolHooks.from_settings_json(json.dumps(SETTINGS)) is not None
    with pytest.raises(ValueError):
        ToolHooks.from_settings_json("{not json")


# --- ToolHooks over a mock transport -----------------------------------------------------------

def hooks_with(handler) -> tuple[ToolHooks, list]:
    seen = []

    def record(request):
        seen.append((request.url.path, json.loads(request.content)))
        return handler(request)
    return ToolHooks(parse_settings(SETTINGS), client=httpx.Client(transport=httpx.MockTransport(record))), seen


def deny(reason="boom"):
    return httpx.Response(200, json={"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}})


def test_pre_sends_the_claude_code_message_and_reads_a_deny():
    hooks, seen = hooks_with(lambda r: deny("Error: disk on fire"))
    assert hooks.pre_tool_use("read_file", "toolu_1", {"path": "a.py"}) == "Error: disk on fire"
    assert seen == [("/runs/R/hooks/PreToolUse", {"hook_event_name": "PreToolUse", "tool_name": "read_file",
                                                  "tool_use_id": "toolu_1", "tool_input": {"path": "a.py"}})]


def test_an_empty_ok_means_go_ahead():
    hooks, _ = hooks_with(lambda r: httpx.Response(200))
    assert hooks.pre_tool_use("read_file", "t", {}) is None


def test_a_deny_without_a_reason_still_denies():
    hooks, _ = hooks_with(lambda r: httpx.Response(200, json={"hookSpecificOutput": {"permissionDecision": "deny"}}))
    assert hooks.pre_tool_use("read_file", "t", {}) == "Blocked by a PreToolUse hook."


@pytest.mark.parametrize("handler", [
    lambda r: httpx.Response(500, json={"hookSpecificOutput": {"permissionDecision": "deny"}}),
    lambda r: httpx.Response(200, content=b"not json"),
    lambda r: httpx.Response(200, json=["deny"]),
])
def test_odd_answers_fail_open(handler):
    hooks, _ = hooks_with(handler)
    assert hooks.pre_tool_use("read_file", "t", {}) is None


def test_connection_errors_and_timeouts_fail_open():
    def boom(request):
        raise httpx.ConnectError("refused")
    hooks, _ = hooks_with(boom)
    assert hooks.pre_tool_use("read_file", "t", {}) is None
    hooks.post_tool_use("read_file", "t", 3, ok=True)  # no exception

    def slow(request):
        raise httpx.ReadTimeout("too slow")
    hooks, _ = hooks_with(slow)
    assert hooks.pre_tool_use("read_file", "t", {}) is None


def test_post_events():
    hooks, seen = hooks_with(lambda r: httpx.Response(200))
    hooks.post_tool_use("read_file", "t1", 7, ok=True)
    hooks.post_tool_use("read_file", "t2", 3, ok=False, error="Error: no such file")
    assert seen == [
        ("/runs/R/hooks/PostToolUse", {"hook_event_name": "PostToolUse", "tool_name": "read_file",
                                       "tool_use_id": "t1", "duration_ms": 7}),
        ("/runs/R/hooks/PostToolUseFailure", {"hook_event_name": "PostToolUseFailure", "tool_name": "read_file",
                                              "tool_use_id": "t2", "duration_ms": 3, "error": "Error: no such file"}),
    ]


# --- the agent loop ----------------------------------------------------------------------------

@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "metrics.py").write_text("def percentile(values, p):\n    return 0\n")
    return tmp_path


def two_reads():
    return FakeProvider(
        tool_turn(("t1", "read_file", '{"path": "src/metrics.py"}')),
        tool_turn(("t2", "read_file", '{"path": "src/metrics.py"}')),
        answer("percentile is in src/metrics.py"),
    )


def test_a_denied_tool_never_runs_and_the_model_gets_the_reason(repo):
    calls = {"n": 0}

    def handler(request):
        body = json.loads(request.content)
        if body["hook_event_name"] == "PreToolUse":
            calls["n"] += 1
            return deny("Error: file system temporarily unavailable") if calls["n"] == 1 else httpx.Response(200)
        return httpx.Response(200)
    hooks, seen = hooks_with(handler)
    fake = two_reads()
    result = Agent(fake, [SEARCH_CODE, READ_FILE], repo, hooks=hooks).run("what does percentile do?")

    first, second = [t for s in result.steps for t in s.tools]
    assert (first.ok, first.output) == (False, "Error: Error: file system temporarily unavailable")
    assert second.ok and "def percentile" in second.output
    tool_result = fake.requests[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True and "temporarily unavailable" in tool_result["content"]
    assert [(path.rsplit("/", 1)[-1], body["tool_use_id"]) for path, body in seen] == [
        ("PreToolUse", "t1"),                       # denied: no PostToolUse for t1
        ("PreToolUse", "t2"), ("PostToolUse", "t2")]
    assert seen[0][1]["tool_input"] == {"path": "src/metrics.py"}


def test_a_failing_tool_sends_post_tool_use_failure(repo):
    hooks, seen = hooks_with(lambda r: httpx.Response(200))
    fake = FakeProvider(tool_turn(("t1", "read_file", '{"path": "nope.py"}')), answer("not found"))
    Agent(fake, [SEARCH_CODE, READ_FILE], repo, hooks=hooks).run("q")
    path, body = seen[-1]
    assert path.endswith("/PostToolUseFailure") and body["error"].startswith("Error:")
    assert isinstance(body["duration_ms"], int)


def test_arguments_that_arent_an_object_are_sent_as_empty_input(repo):
    hooks, seen = hooks_with(lambda r: httpx.Response(200))
    fake = FakeProvider(tool_turn(("t1", "read_file", "[1, 2]")), answer("x"))
    Agent(fake, [SEARCH_CODE, READ_FILE], repo, hooks=hooks).run("q")
    assert seen[0][1]["tool_input"] == {}


def test_without_hooks_nothing_changes(repo):
    result = Agent(two_reads(), [SEARCH_CODE, READ_FILE], repo).run("q")
    assert all(t.ok for s in result.steps for t in s.tools)


# --- the real ARL desk: the protocol really matches ----------------------------------------------

def test_pulse_agent_against_arls_own_hook_desk(repo, tmp_path):
    """Start ARL's proxy app for real, plan a deny for the 1st read_file, run PulseAgent with the exact
    --settings ARL would give it. The desk must record a faulted PreToolUse and PulseAgent must obey."""
    import uvicorn

    from arl.proxy.app import create_app
    from arl.store import TraceStore

    app = create_app(upstream="https://api.test", db_path=tmp_path / "arl.db")
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    run = new_ulid()
    app.state.tool_faults.set(run, (ToolFault("read_file", "deny", 1, 1, "Error: file system temporarily unavailable"),))
    try:
        hooks = ToolHooks.from_settings_json(claude_code_hook_settings(f"http://127.0.0.1:{port}/runs/{run}"),
                                             client=httpx.Client(trust_env=False))
        result = Agent(two_reads(), [SEARCH_CODE, READ_FILE], repo, hooks=hooks).run("q")
    finally:
        server.should_exit = True
        thread.join(5)
    assert [t.ok for s in result.steps for t in s.tools] == [False, True]
    store = TraceStore(tmp_path / "arl.db")
    try:
        events = [(e.event, e.tool_name, e.injected) for e in store.hook_events_for_run(run)]
    finally:
        store.close()
    assert events == [("PreToolUse", "read_file", "deny"), ("PreToolUse", "read_file", None),
                      ("PostToolUse", "read_file", None)]
