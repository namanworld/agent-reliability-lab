import sqlite3
import threading
from dataclasses import replace

import pytest

from arl.proxy.record import CallRecord
from arl.store import SCHEMA_VERSION, TraceStore

RUN_A = "01JDQ0000000000000000000AA"
RUN_B = "01JDQ0000000000000000000BB"


def make_record(n: int, run_id: str | None = RUN_A, **changes) -> CallRecord:
    record = CallRecord(
        id=f"call{n:04d}",
        started_at=f"2026-11-30T10:00:{n:02d}Z",
        model="claude-sonnet-5-5",
        stream=True,
        status=200,
        outcome="completed",
        ttft_ms=100.0 + n,
        total_ms=1000.0 + n,
        input_tokens=1000,
        cache_read_tokens=800,
        cache_write_tokens=100,
        output_tokens=50,
        stop_reason="end_turn",
        tool_calls=["search_code", "read_file"],
        error=None,
        run_id=run_id,
    )
    return replace(record, **changes)


@pytest.fixture
def store(tmp_path):
    s = TraceStore(tmp_path / "traces" / "arl.db")
    yield s
    s.close()


def test_creates_file_schema_and_pragmas(tmp_path):
    path = tmp_path / "traces" / "arl.db"
    TraceStore(path).close()
    assert path.exists()
    conn = sqlite3.connect(path)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"runs", "calls"} <= tables
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"  # persists in the file
    conn.close()


def test_record_round_trips_exactly(store):
    record = make_record(1)
    store.add_call(record)
    assert store.calls_for_run(RUN_A) == [record]  # tool_calls list, bool, None all survive


def test_nulls_round_trip(store):
    record = make_record(1, ttft_ms=None, input_tokens=None, output_tokens=None,
                         stop_reason=None, model=None, tool_calls=[], outcome="incomplete")
    store.add_call(record)
    assert store.calls_for_run(RUN_A) == [record]


def test_calls_are_grouped_by_run_and_ordered(store):
    # Interleaved like two agents running at once; same-second ties keep insertion order.
    store.add_call(make_record(3, RUN_A))
    store.add_call(make_record(1, RUN_B, id="b0001"))
    store.add_call(make_record(1, RUN_A, id="call0001-second"))
    store.add_call(make_record(1, RUN_A))
    ids = [r.id for r in store.calls_for_run(RUN_A)]
    assert ids == ["call0001-second", "call0001", "call0003"]
    assert [r.id for r in store.calls_for_run(RUN_B)] == ["b0001"]


def test_unassigned_calls_are_stored_and_found_with_none(store):
    store.add_call(make_record(1, run_id=None))
    store.add_call(make_record(2, RUN_A))
    assert [r.id for r in store.calls_for_run(None)] == ["call0001"]  # the `= NULL` trap
    assert [s.run_id for s in store.runs()] == [RUN_A]  # unassigned is not a run


def test_unknown_run_is_empty(store):
    assert store.calls_for_run("01JDQ0000000000000000000ZZ") == []


def test_run_summaries(store):
    store.add_call(make_record(1, RUN_A))
    store.add_call(make_record(2, RUN_A, outcome="upstream_error", status=529,
                               output_tokens=None, error="overloaded_error"))
    store.add_call(make_record(5, RUN_B))
    summaries = store.runs()
    assert [s.run_id for s in summaries] == [RUN_B, RUN_A]  # newest first: ULID order
    a = summaries[1]
    assert a.calls == 2
    assert a.created_at == "2026-11-30T10:00:01Z"
    assert a.first_started_at == "2026-11-30T10:00:01Z"
    assert a.total_ms == pytest.approx(2003.0)
    assert a.input_tokens == 2000
    assert a.output_tokens == 50  # the NULL counts as 0
    assert a.errors == 1


def test_wall_time_includes_gaps_between_calls(store):
    # Call 1: 0.000 s -> 1.000 s. 0.5 s of tool work. Call 2: 1.500 s -> 3.500 s.
    store.add_call(make_record(1, started_at="2026-11-30T10:00:00.000Z", total_ms=1000.0))
    store.add_call(make_record(2, started_at="2026-11-30T10:00:01.500Z", total_ms=2000.0))
    (summary,) = store.runs()
    assert summary.total_ms == pytest.approx(3000.0)  # model time
    assert summary.wall_ms == pytest.approx(3500.0, abs=0.1)  # what the user waited


def test_overlapping_calls_make_model_time_exceed_wall_time(store):
    # Two calls in parallel (e.g. two subagents), both 0.000 s -> 1.000 s.
    store.add_call(make_record(1, started_at="2026-11-30T10:00:00.000Z", total_ms=1000.0))
    store.add_call(make_record(2, started_at="2026-11-30T10:00:00.000Z", total_ms=1000.0))
    (summary,) = store.runs()
    assert summary.total_ms == pytest.approx(2000.0)
    assert summary.wall_ms == pytest.approx(1000.0, abs=0.1)


def test_runs_limit(store):
    store.add_call(make_record(1, RUN_A))
    store.add_call(make_record(2, RUN_B))
    assert [s.run_id for s in store.runs(limit=1)] == [RUN_B]


def test_injection_strings_are_stored_as_data(store):
    evil = "x'); DROP TABLE calls;--"
    store.add_call(make_record(1, error=evil, stop_reason="' OR '1'='1"))
    (record,) = store.calls_for_run(RUN_A)
    assert record.error == evil
    assert record.stop_reason == "' OR '1'='1"
    assert store.calls_for_run(RUN_A)  # the table still exists


def test_foreign_keys_are_enforced(store, tmp_path):
    # Bypass add_call: a call pointing at a run that doesn't exist must be refused.
    with pytest.raises(sqlite3.IntegrityError), store._conn:
        store._conn.execute(
            "INSERT INTO calls (id, run_id, started_at, stream, status, outcome, total_ms,"
            " cache_read_tokens, cache_write_tokens, tool_calls)"
            " VALUES ('x', 'no-such-run', 't', 0, 200, 'completed', 1, 0, 0, '[]')"
        )


def test_duplicate_call_id_is_refused(store):
    store.add_call(make_record(1))
    with pytest.raises(sqlite3.IntegrityError):
        store.add_call(make_record(1))


def test_data_survives_reopening(tmp_path):
    path = tmp_path / "arl.db"
    s = TraceStore(path)
    s.add_call(make_record(1))
    s.close()
    s = TraceStore(path)
    assert [r.id for r in s.calls_for_run(RUN_A)] == ["call0001"]
    s.close()


def test_refuses_a_newer_schema(tmp_path):
    path = tmp_path / "arl.db"
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(RuntimeError):
        TraceStore(path)


def test_usable_from_another_thread(store):
    errors = []

    def worker(n):
        try:
            store.add_call(make_record(n))
        except Exception as exc:  # noqa: BLE001 - the test reports it below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(store.calls_for_run(RUN_A)) == 20
