"""Spec for M2.3 Step 2: tool calls in the trace store, closing runs, and the v1 -> v2 migration."""

import sqlite3
from dataclasses import replace

import pytest
from test_store import RUN_A, make_record

from arl.proxy.tools import ToolResult, ToolUse, args_hmac, key_id
from arl.store import SCHEMA_VERSION, TraceStore

KEY = bytes(range(32))
READ = ToolUse("toolu_1", "read_file", {"path": "src/a.py"}, True)
SEARCH = ToolUse(
    "toolu_2", "search_code", {"pattern": "sk-ant-api03-AbCdEfGhIjKlMn"}, True
)
BROKEN = ToolUse("toolu_3", "read_file", None, False)


@pytest.fixture
def store(tmp_path):
    s = TraceStore(tmp_path / "arl.db", hmac_key=KEY)
    s.add_call(make_record(1))  # call0001 in RUN_A
    yield s
    s.close()


def result(tool_use_id, text="ok", is_error=False, call=None):
    return ToolResult(tool_use_id, is_error, text, call)


def test_tool_tables_arrived_by_schema_v11():
    assert SCHEMA_VERSION >= 11  # the current version is pinned in test_answers.py


def test_tool_uses_are_stored_pending_with_hmac_and_no_content(store):
    store.add_tool_uses("call0001", RUN_A, [READ, BROKEN])
    read, broken = store.tool_calls_for_run(RUN_A)
    assert (read.tool_use_id, read.call_id, read.name, read.status, read.seen_in) == (
        "toolu_1",
        "call0001",
        "read_file",
        "pending",
        "response",
    )
    assert read.args_hmac == args_hmac(KEY, {"path": "src/a.py"})
    assert read.key_id == key_id(KEY)
    assert read.args_text is None and read.result_text is None  # default: no content
    assert broken.status == "invalid_args"
    assert broken.args_hmac is None


def test_without_a_key_no_hash_is_stored(tmp_path):
    s = TraceStore(tmp_path / "arl.db")
    s.add_tool_uses(None, None, [READ])
    (row,) = s.tool_calls_for_run(None)
    assert row.args_hmac is None and row.key_id is None and row.status == "pending"
    s.close()


def test_results_complete_pending_calls(store):
    store.add_tool_uses("call0001", RUN_A, [READ, SEARCH])
    store.add_tool_results(
        RUN_A, [result("toolu_1", "é" * 10), result("toolu_2", "boom", is_error=True)]
    )
    read, search = store.tool_calls_for_run(RUN_A)
    assert (read.status, read.result_bytes) == ("ok", 20)  # bytes, not characters
    assert search.status == "error"
    assert read.result_text is None  # still no content by default


def test_a_result_never_overwrites_an_answered_call(store):
    store.add_tool_uses("call0001", RUN_A, [READ])
    store.add_tool_results(RUN_A, [result("toolu_1", "first")])
    store.add_tool_results(
        RUN_A, [result("toolu_1", "second, much longer", is_error=True)]
    )
    (row,) = store.tool_calls_for_run(RUN_A)
    assert (row.status, row.result_bytes) == ("ok", 5)


def test_same_tool_use_id_twice_keeps_the_first_row(store):
    store.add_tool_uses("call0001", RUN_A, [READ])
    store.add_tool_uses("call0001", RUN_A, [replace(READ, name="something_else")])
    (row,) = store.tool_calls_for_run(RUN_A)
    assert row.name == "read_file"


def test_orphan_result_is_rebuilt_from_history(store):
    store.add_tool_results(RUN_A, [result("toolu_9", "content", call=READ)])
    (row,) = store.tool_calls_for_run(RUN_A)
    assert (row.tool_use_id, row.call_id, row.name, row.status, row.seen_in) == (
        "toolu_9",
        None,
        "read_file",
        "ok",
        "history",
    )
    assert row.args_hmac == args_hmac(KEY, {"path": "src/a.py"})


def test_orphan_result_without_any_call_info(store):
    store.add_tool_results(RUN_A, [result("toolu_x", "?", is_error=True)])
    (row,) = store.tool_calls_for_run(RUN_A)
    assert (row.name, row.args_hmac, row.status, row.seen_in) == (
        None,
        None,
        "error",
        "result_only",
    )


def test_close_run_marks_pending_calls_not_returned(store):
    store.add_tool_uses("call0001", RUN_A, [READ, SEARCH, BROKEN])
    store.add_tool_results(RUN_A, [result("toolu_1")])
    assert (
        store.close_run(RUN_A, "2026-11-30T10:05:00.000Z") == 1
    )  # only SEARCH was pending
    statuses = {r.tool_use_id: r.status for r in store.tool_calls_for_run(RUN_A)}
    assert statuses == {
        "toolu_1": "ok",
        "toolu_2": "not_returned",
        "toolu_3": "invalid_args",
    }
    assert store.run_ended_at(RUN_A) == "2026-11-30T10:05:00.000Z"


def test_closing_twice_keeps_the_first_end_time(store):
    store.close_run(RUN_A, "2026-11-30T10:05:00.000Z")
    assert store.close_run(RUN_A, "2026-11-30T11:00:00.000Z") == 0
    assert store.run_ended_at(RUN_A) == "2026-11-30T10:05:00.000Z"


def test_close_unknown_run(store):
    assert (
        store.close_run("01JDQ0000000000000000000ZZ", "2026-11-30T10:05:00.000Z") == 0
    )
    assert store.run_ended_at("01JDQ0000000000000000000ZZ") is None


def test_open_run_has_no_end(store):
    assert store.run_ended_at(RUN_A) is None


def test_opt_in_content_is_redacted_and_truncated(tmp_path):
    s = TraceStore(tmp_path / "arl.db", hmac_key=KEY, capture_content=True)
    s.add_tool_uses(None, None, [SEARCH])
    s.add_tool_results(
        None, [result("toolu_2", "x" * 5000 + " sk-ant-api03-AbCdEfGhIjKlMn")]
    )
    (row,) = s.tool_calls_for_run(None)
    assert row.args_text == '{"pattern":"[REDACTED:anthropic_key]"}'
    assert "sk-ant" not in row.args_text
    assert row.result_text.startswith("x" * 2048) and "[truncated" in row.result_text
    assert row.result_bytes == 5000 + 1 + len(
        "sk-ant-api03-AbCdEfGhIjKlMn"
    )  # size of the real result
    s.close()


def test_tool_rows_need_their_run_to_exist_first(store):
    # Contract for Step 3: store the call (add_call creates the run) BEFORE its tool rows.
    with pytest.raises(sqlite3.IntegrityError):
        store.add_tool_results("01JDQ0000000000000000000ZZ", [result("toolu_7")])


def test_the_same_tool_use_id_in_two_runs_is_stored_for_both(tmp_path):
    # Replayed or recorded responses can repeat tool_use_ids across runs.
    s = TraceStore(tmp_path / "arl.db", hmac_key=KEY)
    other = "01JDQ0000000000000000000BB"
    s.add_call(make_record(1))
    s.add_call(make_record(2, run_id=other, id="call0002"))
    s.add_tool_uses("call0001", RUN_A, [READ])
    s.add_tool_uses("call0002", other, [READ])  # same tool_use_id, different run
    try:
        (first_run_call,) = s.tool_calls_for_run(RUN_A)
        (second_run_call,) = s.tool_calls_for_run(other)
        assert (
            first_run_call.tool_use_id
            == second_run_call.tool_use_id
            == READ.tool_use_id
        )

        s.add_tool_results(other, [result(READ.tool_use_id, "second run result")])
        (first_run_call,) = s.tool_calls_for_run(RUN_A)
        (second_run_call,) = s.tool_calls_for_run(other)
        assert first_run_call.status == "pending"
        assert (second_run_call.status, second_run_call.result_bytes) == ("ok", 17)
    finally:
        s.close()


def test_database_refuses_an_unknown_status(store):
    with pytest.raises(sqlite3.IntegrityError), store._conn:
        store._conn.execute(
            "INSERT INTO tool_calls (tool_use_id, status, seen_in) VALUES ('t', 'pendng', 'response')"
        )


# ------------------------------------------------------------------ migration


def make_v1_file(path):
    """A database exactly as M2.2 created it, with one run and one call."""
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE runs (run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
        CREATE TABLE calls (id TEXT PRIMARY KEY, run_id TEXT REFERENCES runs(run_id),
            started_at TEXT NOT NULL, model TEXT, stream INTEGER NOT NULL, status INTEGER NOT NULL,
            outcome TEXT NOT NULL, ttft_ms REAL, total_ms REAL NOT NULL, input_tokens INTEGER,
            cache_read_tokens INTEGER NOT NULL, cache_write_tokens INTEGER NOT NULL,
            output_tokens INTEGER, stop_reason TEXT, tool_calls TEXT NOT NULL, error TEXT);
        CREATE INDEX calls_run ON calls(run_id, started_at);
        INSERT INTO runs VALUES ('01JDQ0000000000000000000AA', '2026-11-30T10:00:00Z');
        INSERT INTO calls VALUES ('old1', '01JDQ0000000000000000000AA', '2026-11-30T10:00:00Z',
            'claude-sonnet-5-5', 1, 200, 'completed', 100, 1000, 10, 0, 0, 5, 'end_turn', '[]', NULL);
        PRAGMA user_version = 1;
    """)
    conn.close()


def columns(path, table):
    conn = sqlite3.connect(path)
    cols = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
    conn.close()
    return cols


def test_v1_file_is_migrated_and_keeps_its_data(tmp_path):
    path = tmp_path / "arl.db"
    make_v1_file(path)
    s = TraceStore(path)
    assert [c.id for c in s.calls_for_run(RUN_A)] == ["old1"]
    s.add_tool_uses("old1", RUN_A, [READ])  # the new table works
    assert len(s.tool_calls_for_run(RUN_A)) == 1
    s.close()
    assert "ended_at" in columns(path, "runs")
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    conn.close()


def test_failed_migration_leaves_a_clean_v1_file(tmp_path):
    # A v1 file that already has a conflicting `tool_calls` table: the migration adds
    # runs.ended_at first, then fails on CREATE TABLE tool_calls. All of it must roll back.
    path = tmp_path / "arl.db"
    make_v1_file(path)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE tool_calls (x TEXT)")
    conn.commit()
    conn.close()
    with pytest.raises(sqlite3.OperationalError):
        TraceStore(path)
    assert "ended_at" not in columns(path, "runs")  # the ALTER TABLE was rolled back
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    conn.close()


def make_v2_file(path):
    """Create a v2 database containing one stored tool call."""
    make_v1_file(path)
    conn = sqlite3.connect(path)
    conn.executescript("""
        ALTER TABLE runs ADD COLUMN ended_at TEXT;
        CREATE TABLE tool_calls (
            tool_use_id TEXT PRIMARY KEY,
            call_id TEXT REFERENCES calls(id),
            run_id TEXT REFERENCES runs(run_id),
            name TEXT,
            args_hmac TEXT,
            key_id TEXT,
            status TEXT NOT NULL CHECK (
                status IN ('pending', 'ok', 'error', 'invalid_args', 'not_returned')
            ),
            seen_in TEXT NOT NULL CHECK (
                seen_in IN ('response', 'history', 'result_only')
            ),
            result_bytes INTEGER,
            args_text TEXT,
            result_text TEXT
        );
        CREATE INDEX idx_tool_calls_run_id ON tool_calls(run_id);
        INSERT INTO tool_calls (
            tool_use_id, call_id, run_id, name, args_hmac, key_id,
            status, seen_in, result_bytes, args_text, result_text
        ) VALUES (
            'toolu_old', 'old1', '01JDQ0000000000000000000AA', 'read_file',
            'old_hash', 'old_key', 'pending', 'response', NULL, NULL, NULL
        );
        PRAGMA user_version = 2;
    """)
    conn.close()


def test_v2_file_is_migrated_and_keeps_tool_data(tmp_path):
    path = tmp_path / "arl.db"
    make_v2_file(path)
    store = TraceStore(path)
    try:
        (row,) = store.tool_calls_for_run(RUN_A)
        assert (row.tool_use_id, row.call_id, row.status) == (
            "toolu_old",
            "old1",
            "pending",
        )
    finally:
        store.close()

    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    conn.close()


def test_failed_v2_migration_rolls_back(tmp_path):
    path = tmp_path / "arl.db"
    make_v2_file(path)
    conn = sqlite3.connect(path)
    conn.execute("CREATE INDEX idx_tool_calls_unassigned_id ON runs(run_id)")
    conn.commit()
    conn.close()

    with pytest.raises(sqlite3.OperationalError):
        TraceStore(path)

    assert "tool_use_id" in columns(path, "tool_calls")
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    assert (
        conn.execute(
            "SELECT status FROM tool_calls WHERE tool_use_id = 'toolu_old'"
        ).fetchone()[0]
        == "pending"
    )
    conn.close()


def test_new_file_is_created_at_the_current_version(tmp_path):
    TraceStore(tmp_path / "arl.db").close()
    assert "ended_at" in columns(tmp_path / "arl.db", "runs")
    assert "status" in columns(tmp_path / "arl.db", "tool_calls")
    conn = sqlite3.connect(tmp_path / "arl.db")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    conn.close()
