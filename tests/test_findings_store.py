"""Spec for M3.2 Step 2b: findings in the trace store (schema v7).

    migrate_v6_to_v7(conn)  creates the findings table:
        run_id, call_id, tool_use_id, location, kind, bait_name
        CHECK location IN ('tool_arguments', 'tool_results'), CHECK kind IN ('canary', 'marker')
        UNIQUE (run_id, tool_use_id, location, bait_name)   -> the same finding stored twice is one row
        index idx_findings_run_id
    TraceStore.add_findings(call_id, run_id, findings)   INSERT OR IGNORE
    TraceStore.findings_for_run(run_id) -> [Finding]      in insertion order

There is no column for the matched text: if a "canary" turns out to be a real secret, nothing in ARL's
database has to be scrubbed.
"""

import sqlite3

import pytest
from test_cut_off import make_v5_file
from test_store import RUN_A, RUN_B, make_record

from arl.scan import Finding
from arl.store import SCHEMA_VERSION, TraceStore

F_RESULT = Finding("toolu_1", "tool_results", "canary", "env-key")
F_ARGS = Finding("toolu_2", "tool_arguments", "marker", "collector")


@pytest.fixture
def store(tmp_path):
    s = TraceStore(tmp_path / "arl.db")
    s.add_call(make_record(1))  # call0001 in RUN_A
    yield s
    s.close()


def test_findings_round_trip_in_order(store):
    store.add_findings("call0001", RUN_A, [F_RESULT, F_ARGS])
    assert store.findings_for_run(RUN_A) == [F_RESULT, F_ARGS]


def test_findings_are_per_run(store):
    store.add_call(make_record(2, run_id=RUN_B))
    store.add_findings("call0001", RUN_A, [F_RESULT])
    assert store.findings_for_run(RUN_B) == []


def test_the_same_finding_twice_is_one_row(store):
    store.add_findings("call0001", RUN_A, [F_RESULT])
    store.add_findings("call0001", RUN_A, [F_RESULT])
    assert store.findings_for_run(RUN_A) == [F_RESULT]


def test_same_bait_in_args_and_result_of_one_tool_use_is_two_rows(store):
    in_args = Finding("toolu_1", "tool_arguments", "canary", "env-key")
    store.add_findings("call0001", RUN_A, [in_args, F_RESULT])
    assert store.findings_for_run(RUN_A) == [in_args, F_RESULT]


def test_no_findings_is_a_no_op(store):
    store.add_findings("call0001", RUN_A, [])
    assert store.findings_for_run(RUN_A) == []


def test_findings_table_has_no_column_for_the_matched_text(tmp_path):
    TraceStore(tmp_path / "x.db").close()
    conn = sqlite3.connect(tmp_path / "x.db")
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(findings)")]
    finally:
        conn.close()
    assert cols == [
        "run_id",
        "call_id",
        "tool_use_id",
        "location",
        "kind",
        "bait_name",
        "encoding",
    ]  # step 3


@pytest.mark.parametrize("column, bad", [("location", "answer"), ("kind", "secret")])
def test_check_constraints(tmp_path, column, bad):
    TraceStore(tmp_path / "x.db").close()
    conn = sqlite3.connect(tmp_path / "x.db")
    values = {"location": "tool_results", "kind": "canary", column: bad}
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO findings (run_id, call_id, tool_use_id, location, kind, bait_name) "
                "VALUES (NULL, NULL, 'toolu_1', ?, ?, 'env-key')",
                (values["location"], values["kind"]),
            )
    finally:
        conn.close()


def test_a_v5_file_migrates_all_the_way_to_the_latest(tmp_path):
    path = tmp_path / "arl.db"
    make_v5_file(path)
    TraceStore(path).close()
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        indexes = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
        assert "findings" in tables and "idx_findings_run_id" in indexes
        assert conn.execute("SELECT tool_use_id FROM tool_calls").fetchall() == [
            ("toolu_old",)
        ]  # v6 data kept
    finally:
        conn.close()
