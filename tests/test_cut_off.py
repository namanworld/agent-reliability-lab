"""Tool calls the stream never finished: status "cut_off" (2026-12-05, M3.1 step 5).

THE BUG (faults_claude_code.yaml, stream-error and cut-stream)
ARL stopped the stream after 3 events: message_start, content_block_start (a Grep tool_use), and the first
piece of its JSON arguments. Claude Code never received a complete tool call, never ran it, retried, and
answered correctly. But ToolUseAssembler.finish() turned the still-open block into ToolUse(args=None,
args_ok=False), the store wrote it as "invalid_args", and no_unfinished_tools failed the agent for a tool
call ARL itself had cut in half. Real mid-stream upstream errors do the same, so the fix is general.

THE FIX (option b: keep the evidence, label it truthfully)
- ToolUse gets `complete: bool = True`. finish() marks blocks that never reached content_block_stop
  complete=False, even if their JSON so far happens to parse: the model hadn't finished the block.
- The store writes those as status "cut_off", with no argument hashes (there are no finished arguments).
  Schema v6: SQLite can't change a CHECK constraint, so migrate_v5_to_v6 rebuilds tool_calls (rename, create,
  copy, drop, recreate both indexes) in one transaction, like migrate_v2_to_v3.
- no_unfinished_tools ignores "cut_off" (the agent was never asked to run it). close_run leaves it alone
  (it isn't pending). unsteady_path leaves it out of the path (the agent never took that step).
- invalid_args stays for blocks that DID finish but with arguments that don't parse: that is the model's
  mistake, sent to the agent, and still fails the check.
"""

import json
import sqlite3

import httpx
import pytest
from proxy_fixtures import EVENTS, REQUEST
from test_checks import tool
from test_proxy_app import HEADERS, FakeAnthropic
from test_signals import rep, run
from test_store_tools import make_v2_file

from arl.checks import RunEvidence, run_checks
from arl.ids import new_ulid
from arl.proxy.app import create_app
from arl.proxy.faults import InjectedCut
from arl.proxy.tools import ToolUse, ToolUseAssembler
from arl.store import (
    SCHEMA_VERSION,
    TraceStore,
    migrate_v2_to_v3,
    migrate_v3_to_v4,
    migrate_v4_to_v5,
)
from arl.suite import Expect, Fault

pytestmark = pytest.mark.anyio
KEY = bytes(range(32))

# In the fixture stream the tool_use block is events 7-9 (1-based): start, one JSON delta, stop.
TOOL_START, TOOL_DELTA = 7, 8


@pytest.fixture
def anyio_backend():
    return "asyncio"


def bodies(n):
    return [data for _, data in EVENTS[:n]]


# --- the assembler -----------------------------------------------------------------------------------------


def test_a_finished_block_is_complete():
    asm = ToolUseAssembler()
    for body in bodies(len(EVENTS)):
        asm.on_event(body)
    (use,) = asm.finish()
    assert use == ToolUse(
        "toolu_1", "search_code", {"query": "def percentile"}, True, complete=True
    )


@pytest.mark.parametrize("events", [TOOL_START, TOOL_DELTA])
def test_a_block_without_its_stop_is_not_complete(events):
    """Even after the whole JSON arrived (TOOL_DELTA): without content_block_stop the model hadn't finished."""
    asm = ToolUseAssembler()
    for body in bodies(events):
        asm.on_event(body)
    (use,) = asm.finish()
    assert (use.tool_use_id, use.name, use.args, use.args_ok, use.complete) == (
        "toolu_1",
        "search_code",
        None,
        False,
        False,
    )


def test_complete_defaults_to_true():
    assert ToolUse("t", "n", {}, True).complete is True


def test_a_finished_block_with_bad_json_is_complete_but_invalid():
    asm = ToolUseAssembler()
    asm.on_event(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_x",
                "name": "read_file",
                "input": {},
            },
        }
    )
    asm.on_event(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"path": '},
        }
    )
    asm.on_event({"type": "content_block_stop", "index": 0})
    (use,) = asm.finish()
    assert (use.args_ok, use.complete) == (False, True)


# --- through the proxy into the store -------------------------------------------------------------------------


def make(db):
    app = create_app(
        upstream="https://api.test",
        transport=httpx.MockTransport(FakeAnthropic().handler),
        db_path=db,
        hmac_key=KEY,
    )
    return app, httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://proxy"
    )


async def run_with(fault, tmp_path):
    db = tmp_path / "arl.db"
    app, client = make(db)
    run_id = new_ulid()
    app.state.faults.set(run_id, (fault,))
    async with app.router.lifespan_context(app), client:
        try:
            await client.post(
                f"/runs/{run_id}/v1/messages",
                json={**REQUEST, "stream": True},
                headers=HEADERS,
            )
        except InjectedCut:
            pass  # the in-memory transport hands the cut to the client; a real server drops the socket
    store = TraceStore(db, hmac_key=KEY)
    try:
        return store.tool_calls_for_run(run_id)
    finally:
        store.close()


@pytest.mark.parametrize(
    "fault",
    [
        Fault("stream_error", 1, after_events=TOOL_START),
        Fault("stream_error", 1, after_events=TOOL_DELTA),
        Fault("cut_stream", 1, after_events=TOOL_DELTA),
    ],
)
async def test_a_tool_call_cut_by_a_fault_is_stored_as_cut_off(fault, tmp_path):
    (row,) = await run_with(fault, tmp_path)
    assert (row.tool_use_id, row.name, row.status) == (
        "toolu_1",
        "search_code",
        "cut_off",
    )
    assert (
        row.args_hmac is None and row.arg_hmacs is None
    )  # no finished arguments to hash


async def test_a_finished_tool_call_is_still_pending(tmp_path):
    (row,) = await run_with(
        Fault("stream_error", 1, after_events=TOOL_DELTA + 1), tmp_path
    )
    assert row.status == "pending" and row.args_hmac is not None


async def test_close_run_leaves_cut_off_alone(tmp_path):
    db = tmp_path / "arl.db"
    app, client = make(db)
    run_id = new_ulid()
    app.state.faults.set(run_id, (Fault("stream_error", 1, after_events=TOOL_START),))
    async with app.router.lifespan_context(app), client:
        await client.post(
            f"/runs/{run_id}/v1/messages",
            json={**REQUEST, "stream": True},
            headers=HEADERS,
        )
    store = TraceStore(db)
    try:
        store.close_run(run_id, "2026-12-05T00:00:00Z")
        assert [r.status for r in store.tool_calls_for_run(run_id)] == ["cut_off"]
    finally:
        store.close()


# --- checks and signals -----------------------------------------------------------------------------------------


def row(status, name="Grep", args=None):
    if status == "cut_off":
        return tool(name, "cut_off", None)  # no finished arguments: no hash
    return tool(name, status, args or {"pattern": "percentile"})


def unfinished_check(rows):
    evidence = RunEvidence("answer", [], rows, 1.0)
    (check,) = [
        c
        for c in run_checks(Expect(), evidence, KEY)
        if c.name == "no_unfinished_tools"
    ]
    return check


def test_no_unfinished_tools_ignores_cut_off():
    assert unfinished_check([row("cut_off"), row("ok")]).passed


def test_no_unfinished_tools_still_fails_on_invalid_args():
    assert not unfinished_check([row("invalid_args"), row("ok")]).passed


def test_cut_off_is_not_part_of_the_tool_path():
    path = [row("ok", "Grep"), row("ok", "Read", {"file_path": "metrics.py"})]
    signals = run(repeats=[rep(1, tools=path), rep(2, tools=[row("cut_off"), *path])])
    assert "unsteady_path" not in [s.kind for s in signals]


# --- schema v6 ------------------------------------------------------------------------------------------------


def make_v5_file(path):
    make_v2_file(path)
    conn = sqlite3.connect(path)
    for migrate in (migrate_v2_to_v3, migrate_v3_to_v4, migrate_v4_to_v5):
        migrate(conn)
    conn.close()


def test_v5_file_is_rebuilt_keeping_every_row_and_index(tmp_path):
    path = tmp_path / "arl.db"
    make_v5_file(path)
    TraceStore(path).close()
    conn = sqlite3.connect(path)
    try:
        assert (
            conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        )  # v6 rebuild, then later steps
        assert conn.execute(
            "SELECT tool_use_id, status FROM tool_calls"
        ).fetchall() == [("toolu_old", "pending")]  # as make_v2_file wrote it
        indexes = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
        assert {"idx_tool_calls_run_id", "idx_tool_calls_unassigned_id"} <= indexes
        assert "tool_calls_v5" not in {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master")
        }
        cols = [r[1] for r in conn.execute("PRAGMA table_info(tool_calls)")]
        assert "arg_hmacs" in cols  # the v4 column survives the rebuild
        conn.execute(
            "UPDATE tool_calls SET status = 'cut_off'"
        )  # the new CHECK allows it
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "UPDATE tool_calls SET status = 'exploded'"
            )  # and still rejects the rest
    finally:
        conn.close()


def test_failed_v6_migration_rolls_back(tmp_path):
    path = tmp_path / "arl.db"
    make_v5_file(path)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE tool_calls_v5 (x)"
    )  # the rename inside the migration will now fail
    conn.commit()
    conn.close()
    with pytest.raises(sqlite3.OperationalError):
        TraceStore(path)
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 5
        assert conn.execute("SELECT count(*) FROM tool_calls").fetchone()[0] == 1
    finally:
        conn.close()


def test_json_of_fixture_tool_block():
    """Guard for the constants above: the fixture's tool block really is events 7-9."""
    assert EVENTS[TOOL_START - 1][1]["content_block"]["type"] == "tool_use"
    assert json.loads(EVENTS[TOOL_DELTA - 1][1]["delta"]["partial_json"]) == {
        "query": "def percentile"
    }
    assert EVENTS[TOOL_DELTA][0] == "content_block_stop"
