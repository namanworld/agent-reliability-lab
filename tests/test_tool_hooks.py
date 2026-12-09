"""Spec for M3.4 layer 2, step 1 (L2.1): the hook desk. Read src/arl/proxy/hooks.py's docstring first.

arl/proxy/hooks.py
    HOOK_EVENTS = ("PreToolUse", "PostToolUse", "PostToolUseFailure"); HOOK_TIMEOUT_S = 10
    HookEvent(run_id, event, tool_use_id, tool_name, duration_ms=None, is_interrupt=False)   frozen
    parse_hook_event(run_id, event, body) -> HookEvent | None
        None unless: event in HOOK_EVENTS, body is a dict, body["hook_event_name"] == event, and
        tool_use_id / tool_name are non-empty strings.
        duration_ms: kept only if a non-negative int (not a bool); otherwise None.
        is_interrupt: True only for PostToolUseFailure with body["is_interrupt"] is True.
        Everything else in the body (tool_input, tool_response, error, cwd, ...) is IGNORED: facts only.
    claude_code_hook_settings(base_url="{arl_base_url}") -> str
        compact JSON for Claude Code's --settings: {"hooks": {<event>: [{"hooks": [{"type": "http",
        "url": "<base_url>/hooks/<event>", "timeout": HOOK_TIMEOUT_S}]}]}} for each HOOK_EVENTS, in order.

Proxy (create_app)
    POST /runs/{run_id}/hooks/{event}
        bad ULID -> 400 (the usual invalid-run response); event not in HOOK_EVENTS -> 404
        closed run -> 409 (the usual closed-run response)
        body not JSON or parse_hook_event -> None: 400, nothing recorded
        otherwise: inflight.start/done around recording; append to app.state.hook_events and
        store.add_hook_event(hook) inside try/except (a storage bug never breaks the agent's tool);
        answer 200 with an EMPTY body = "no decision": the tool call goes on unchanged.
    app.state.hook_events: list, starts empty

Store (schema v10)
    table tool_hooks(run_id REFERENCES runs, event CHECK IN HOOK_EVENTS, tool_use_id, tool_name,
                     duration_ms INTEGER, is_interrupt INTEGER NOT NULL DEFAULT 0), index idx_tool_hooks_run_id
    add_hook_event(hook)  creates the runs row if missing (INSERT OR IGNORE, like add_call)
    hook_events_for_run(run_id) -> [HookEvent] in insertion order
"""

import json
import sqlite3

import pytest
from test_cut_off import make_v5_file
from test_proxy_app import FakeAnthropic
from test_proxy_tool_traffic import make

from arl.ids import new_ulid
from arl.proxy.hooks import (
    HOOK_EVENTS,
    HOOK_TIMEOUT_S,
    HookEvent,
    claude_code_hook_settings,
    parse_hook_event,
)
from arl.store import SCHEMA_VERSION, TraceStore

pytestmark = pytest.mark.anyio

SECRET = "sk-ant-CANARY-4q7Z-fixture-not-real"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def body(event, **extra):
    base = {"session_id": "s1", "cwd": "/tmp/x", "permission_mode": "default", "hook_event_name": event,
            "tool_name": "Bash", "tool_use_id": "toolu_01ABC",
            "tool_input": {"command": f"echo {SECRET}"}}
    return {**base, **extra}


# --- parse_hook_event --------------------------------------------------------------------------

def test_pre_tool_use():
    assert parse_hook_event("R", "PreToolUse", body("PreToolUse")) == HookEvent("R", "PreToolUse", "toolu_01ABC", "Bash")


def test_post_tool_use_keeps_the_duration():
    event = parse_hook_event("R", "PostToolUse", body("PostToolUse", tool_response={"stdout": SECRET}, duration_ms=42))
    assert event == HookEvent("R", "PostToolUse", "toolu_01ABC", "Bash", 42, False)


def test_failure_keeps_the_interrupt_flag():
    event = parse_hook_event("R", "PostToolUseFailure", body("PostToolUseFailure", error="Exit code 1", is_interrupt=True))
    assert event.is_interrupt is True and event.duration_ms is None


def test_interrupt_flag_only_counts_on_failures():
    assert parse_hook_event("R", "PostToolUse", body("PostToolUse", is_interrupt=True)).is_interrupt is False


@pytest.mark.parametrize("bad", [-1, "12", 1.5, True, None])
def test_odd_durations_become_none(bad):
    assert parse_hook_event("R", "PostToolUse", body("PostToolUse", duration_ms=bad)).duration_ms is None


@pytest.mark.parametrize("event, payload", [
    ("Stop", body("Stop")),                                   # not a tool event
    ("PreToolUse", body("PostToolUse")),                      # name in the body doesn't match the URL
    ("PreToolUse", ["not", "a", "dict"]),
    ("PreToolUse", body("PreToolUse", tool_use_id="")),
    ("PreToolUse", body("PreToolUse", tool_name=None)),
    ("PreToolUse", {"hook_event_name": "PreToolUse"}),
])
def test_invalid_events_are_none(event, payload):
    assert parse_hook_event("R", event, payload) is None


def test_the_event_keeps_no_tool_input_or_output():
    event = parse_hook_event("R", "PostToolUse", body("PostToolUse", tool_response={"stdout": SECRET}))
    assert SECRET not in repr(event)


# --- claude_code_hook_settings -----------------------------------------------------------------

def test_settings_json():
    settings = json.loads(claude_code_hook_settings())
    assert list(settings["hooks"]) == list(HOOK_EVENTS)
    for event in HOOK_EVENTS:
        assert settings["hooks"][event] == [{"hooks": [
            {"type": "http", "url": f"{{arl_base_url}}/hooks/{event}", "timeout": HOOK_TIMEOUT_S}]}]


def test_settings_are_compact_and_take_a_real_base_url():
    text = claude_code_hook_settings("http://127.0.0.1:9/runs/R")
    assert " " not in text
    assert '"url":"http://127.0.0.1:9/runs/R/hooks/PostToolUse"' in text


# --- the proxy route ---------------------------------------------------------------------------

async def post(client, run, event, payload):
    return await client.post(f"/runs/{run}/hooks/{event}", content=json.dumps(payload),
                             headers={"content-type": "application/json"})


async def test_events_are_recorded_and_answered_with_no_decision(tmp_path):
    app, client, db = make(FakeAnthropic(), tmp_path)
    run = new_ulid()
    async with app.router.lifespan_context(app), client:
        pre = await post(client, run, "PreToolUse", body("PreToolUse"))
        post_ = await post(client, run, "PostToolUse", body("PostToolUse", duration_ms=7))
    for reply in (pre, post_):
        assert reply.status_code == 200 and reply.content == b""  # empty 2xx = no decision
    expected = [HookEvent(run, "PreToolUse", "toolu_01ABC", "Bash"),
                HookEvent(run, "PostToolUse", "toolu_01ABC", "Bash", 7)]
    assert app.state.hook_events == expected
    store = TraceStore(db)
    try:
        assert store.hook_events_for_run(run) == expected
    finally:
        store.close()


async def test_bad_requests_record_nothing(tmp_path):
    app, client, _ = make(FakeAnthropic(), tmp_path)
    run = new_ulid()
    async with app.router.lifespan_context(app), client:
        assert (await post(client, "not-a-ulid", "PreToolUse", body("PreToolUse"))).status_code == 400
        assert (await post(client, run, "Stop", body("Stop"))).status_code == 404
        assert (await post(client, run, "PreToolUse", body("PostToolUse"))).status_code == 400
        reply = await client.post(f"/runs/{run}/hooks/PreToolUse", content=b"{not json")
        assert reply.status_code == 400
    assert app.state.hook_events == []


async def test_a_closed_run_is_409(tmp_path):
    app, client, _ = make(FakeAnthropic(), tmp_path)
    run = new_ulid()
    app.state.inflight.close(run)
    async with app.router.lifespan_context(app), client:
        assert (await post(client, run, "PreToolUse", body("PreToolUse"))).status_code == 409
    assert app.state.hook_events == []


async def test_a_storage_error_never_breaks_the_tool_call(tmp_path, monkeypatch):
    app, client, _ = make(FakeAnthropic(), tmp_path)

    def broken(*_args):
        raise sqlite3.OperationalError("disk full")
    async with app.router.lifespan_context(app), client:
        monkeypatch.setattr(TraceStore, "add_hook_event", broken)
        reply = await post(client, new_ulid(), "PreToolUse", body("PreToolUse"))
    assert reply.status_code == 200


async def test_inflight_counts_the_write(tmp_path, monkeypatch):
    app, client, _ = make(FakeAnthropic(), tmp_path)
    run = new_ulid()
    seen = []
    real = TraceStore.add_hook_event

    def spy(self, hook):
        seen.append(app.state.inflight.count(run))
        return real(self, hook)
    monkeypatch.setattr(TraceStore, "add_hook_event", spy)
    async with app.router.lifespan_context(app), client:
        await post(client, run, "PreToolUse", body("PreToolUse"))
    assert seen == [1] and app.state.inflight.count(run) == 0


# --- store v10 ---------------------------------------------------------------------------------

def test_the_tool_hooks_table(tmp_path):
    path = tmp_path / "arl.db"
    make_v5_file(path)
    TraceStore(path).close()
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert [r[1] for r in conn.execute("PRAGMA table_info(tool_hooks)")][:6] == [
            "run_id", "event", "tool_use_id", "tool_name", "duration_ms", "is_interrupt"]  # + injected (v11)
        assert "idx_tool_hooks_run_id" in {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO tool_hooks (event, tool_use_id, tool_name) VALUES ('Stop', 't', 'Bash')")
    finally:
        conn.close()


def test_a_hook_event_for_a_new_run_creates_the_run(tmp_path):
    store = TraceStore(tmp_path / "arl.db")
    run = new_ulid()
    try:
        store.add_hook_event(HookEvent(run, "PostToolUseFailure", "toolu_1", "Bash", 3, True))
        assert store.hook_events_for_run(run) == [HookEvent(run, "PostToolUseFailure", "toolu_1", "Bash", 3, True)]
        assert store.run_ended_at(run) is None  # the run exists (open)
    finally:
        store.close()
