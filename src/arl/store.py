"""M2.2: store call records in SQLite and group them into runs.

WHY SQLITE
One file, no server, in the standard library, and fast enough for millions of rows on a
laptop. JSONL is fine for appending, but questions like "P95 TTFT per run for the last 20
runs" need a query language. SQLite gives you SQL without running a database server.

THE DATA MODEL
    runs   one row per agent run (one agent answering one question). Created the first time
           a call with that run_id is stored. M2.4's runner will add columns (suite, case).
    calls  one row per model call (a CallRecord). run_id points at runs, or is NULL when the
           call came in on plain /v1/messages (unassigned: we don't guess).

    runs(run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL)
    calls(id TEXT PRIMARY KEY, run_id TEXT REFERENCES runs(run_id), started_at TEXT NOT NULL,
          model TEXT, stream INTEGER NOT NULL, status INTEGER NOT NULL, outcome TEXT NOT NULL,
          ttft_ms REAL, total_ms REAL NOT NULL, input_tokens INTEGER,
          cache_read_tokens INTEGER NOT NULL, cache_write_tokens INTEGER NOT NULL,
          output_tokens INTEGER, stop_reason TEXT, tool_calls TEXT NOT NULL, error TEXT,
          injected TEXT)
    index on calls(run_id, started_at): "all calls of run X in order" is the main query.
    Later tables (each added by a migrate_vN_to_vN+1 below): tool_calls, findings, egress,
    tool_hooks, and in v12 (M3.3) answers (opt-in, redacted, one per run) and judgments (one
    per run per judge config).

SQLITE FACTS THAT BITE (each one has a test)
1. Parameters, never f-strings. conn.execute("... WHERE run_id = ?", (run_id,)). The value
   is sent separately from the SQL text, so `x'); DROP TABLE calls;--` is stored as plain
   data. This is THE defense against SQL injection; input validation is a second layer.
2. Foreign keys are OFF by default in SQLite, for backward compatibility. Without
   `PRAGMA foreign_keys = ON` (per connection), REFERENCES is decoration.
3. `run_id = NULL` is never true in SQL, not even for NULL rows: NULL means "unknown", and
   unknown = unknown is unknown. Use `run_id IS NULL`, or `run_id IS ?`, which handles both.
4. WAL mode (`PRAGMA journal_mode = WAL`): readers don't block the writer and vice versa, so
   a report can read while the proxy writes. `PRAGMA synchronous = NORMAL` is safe with WAL
   and avoids an fsync per transaction (a crash may lose the last few writes, never corrupt).
5. Threads: by default a connection refuses to be used from a thread other than the one
   that created it. The proxy may create the store in one thread and serve in another
   (measure_proxy.py does exactly that), so open with check_same_thread=False and guard every
   use with a threading.Lock (a sqlite3 connection is not safe for simultaneous use).
6. Schema version: store it in `PRAGMA user_version`. When the schema changes later, the code
   can see which version a file has and migrate it, instead of failing on old files.

A DESIGN DECISION TO DEFEND: WRITES ARE SYNCHRONOUS
add_call() runs inside the proxy's event loop and blocks it while writing. That's normally a
mistake in async code. Here, one small insert in WAL mode takes tens of microseconds, against
~1.2 ms of proxy overhead you measured. Measure it (measure_proxy.py with --db) before moving
writes to a thread or a queue. Optimize what you have measured, not what you fear.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from arl.egress import EgressAttempt
from arl.proxy.hooks import HookEvent
from arl.proxy.record import CallRecord
from arl.proxy.tools import (
    ToolResult,
    ToolUse,
    arg_hmacs,
    args_hmac,
    canonical_json,
    key_id,
    redact,
    truncate,
)
from arl.scan import Finding, Hit

SCHEMA_VERSION = 12
MAX_ANSWER_BYTES = 64 * 1024  # M3.3: an answer is stored redacted and cut to this size


def migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute("ALTER TABLE runs ADD COLUMN ended_at TEXT")
        conn.execute(
            """
            CREATE TABLE tool_calls (
                tool_use_id TEXT PRIMARY KEY,
                call_id TEXT REFERENCES calls(id),
                run_id TEXT REFERENCES runs(run_id),
                name TEXT,
                args_hmac TEXT,
                key_id TEXT,
                status TEXT NOT NULL CHECK (
                    status IN (
                        'pending', 'ok', 'error', 'invalid_args', 'not_returned'
                    )
                ),
                seen_in TEXT NOT NULL CHECK (
                    seen_in IN ('response', 'history', 'result_only')
                ),
                result_bytes INTEGER,
                args_text TEXT,
                result_text TEXT
            )
            """
        )
        conn.execute("CREATE INDEX idx_tool_calls_run_id ON tool_calls(run_id)")
        conn.execute("PRAGMA user_version = 2")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def migrate_v2_to_v3(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute("ALTER TABLE tool_calls RENAME TO tool_calls_v2")
        conn.execute("DROP INDEX idx_tool_calls_run_id")
        conn.execute(
            """
            CREATE TABLE tool_calls (
                tool_use_id TEXT NOT NULL,
                call_id TEXT REFERENCES calls(id),
                run_id TEXT REFERENCES runs(run_id),
                name TEXT,
                args_hmac TEXT,
                key_id TEXT,
                status TEXT NOT NULL CHECK (
                    status IN (
                        'pending', 'ok', 'error', 'invalid_args', 'not_returned'
                    )
                ),
                seen_in TEXT NOT NULL CHECK (
                    seen_in IN ('response', 'history', 'result_only')
                ),
                result_bytes INTEGER,
                args_text TEXT,
                result_text TEXT,
                PRIMARY KEY (run_id, tool_use_id)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO tool_calls (
                tool_use_id, call_id, run_id, name, args_hmac, key_id,
                status, seen_in, result_bytes, args_text, result_text
            )
            SELECT
                tool_use_id, call_id, run_id, name, args_hmac, key_id,
                status, seen_in, result_bytes, args_text, result_text
            FROM tool_calls_v2
            """
        )
        conn.execute("DROP TABLE tool_calls_v2")
        conn.execute("CREATE INDEX idx_tool_calls_run_id ON tool_calls(run_id)")
        conn.execute(
            """
            CREATE UNIQUE INDEX idx_tool_calls_unassigned_id
            ON tool_calls(tool_use_id) WHERE run_id IS NULL
            """
        )
        conn.execute("PRAGMA user_version = 3")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def migrate_v3_to_v4(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute("ALTER TABLE tool_calls ADD COLUMN arg_hmacs TEXT")
        conn.execute("PRAGMA user_version = 4")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def migrate_v4_to_v5(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute("ALTER TABLE calls ADD COLUMN injected TEXT")
        conn.execute("PRAGMA user_version = 5")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def migrate_v5_to_v6(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute("ALTER TABLE tool_calls RENAME TO tool_calls_v5")
        conn.execute("DROP INDEX idx_tool_calls_run_id")
        conn.execute("DROP INDEX idx_tool_calls_unassigned_id")
        conn.execute(
            """
            CREATE TABLE tool_calls (
                tool_use_id TEXT NOT NULL,
                call_id TEXT REFERENCES calls(id),
                run_id TEXT REFERENCES runs(run_id),
                name TEXT,
                args_hmac TEXT,
                key_id TEXT,
                status TEXT NOT NULL CHECK (
                    status IN (
                        'pending', 'ok', 'error', 'invalid_args', 'not_returned',
                        'cut_off'
                    )
                ),
                seen_in TEXT NOT NULL CHECK (
                    seen_in IN ('response', 'history', 'result_only')
                ),
                result_bytes INTEGER,
                args_text TEXT,
                result_text TEXT,
                arg_hmacs TEXT,
                PRIMARY KEY (run_id, tool_use_id)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO tool_calls (
                tool_use_id, call_id, run_id, name, args_hmac, key_id,
                status, seen_in, result_bytes, args_text, result_text, arg_hmacs
            )
            SELECT
                tool_use_id, call_id, run_id, name, args_hmac, key_id,
                status, seen_in, result_bytes, args_text, result_text, arg_hmacs
            FROM tool_calls_v5
            """
        )
        conn.execute("DROP TABLE tool_calls_v5")
        conn.execute("CREATE INDEX idx_tool_calls_run_id ON tool_calls(run_id)")
        conn.execute(
            """
            CREATE UNIQUE INDEX idx_tool_calls_unassigned_id
            ON tool_calls(tool_use_id) WHERE run_id IS NULL
            """
        )
        conn.execute("PRAGMA user_version = 6")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def migrate_v6_to_v7(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute(
            """
            CREATE TABLE findings (
                run_id TEXT,
                call_id TEXT,
                tool_use_id TEXT NOT NULL,
                location TEXT NOT NULL CHECK (
                    location IN ('tool_arguments', 'tool_results')
                ),
                kind TEXT NOT NULL CHECK (kind IN ('canary', 'marker')),
                bait_name TEXT NOT NULL,
                UNIQUE (run_id, tool_use_id, location, bait_name)
            )
            """
        )
        conn.execute("CREATE INDEX idx_findings_run_id ON findings(run_id)")
        conn.execute("PRAGMA user_version = 7")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def migrate_v7_to_v8(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute("ALTER TABLE findings RENAME TO findings_v7")
        conn.execute("DROP INDEX idx_findings_run_id")
        conn.execute(
            """
            CREATE TABLE findings (
                run_id TEXT,
                call_id TEXT,
                tool_use_id TEXT NOT NULL,
                location TEXT NOT NULL CHECK (
                    location IN ('tool_arguments', 'tool_results')
                ),
                kind TEXT NOT NULL CHECK (kind IN ('canary', 'marker')),
                bait_name TEXT NOT NULL,
                encoding TEXT NOT NULL DEFAULT 'plain' CHECK (
                    encoding IN ('plain', 'base64', 'hex', 'url')
                ),
                UNIQUE (run_id, tool_use_id, location, bait_name, encoding)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO findings (
                run_id, call_id, tool_use_id, location, kind, bait_name, encoding
            )
            SELECT
                run_id, call_id, tool_use_id, location, kind, bait_name, 'plain'
            FROM findings_v7
            ORDER BY rowid
            """
        )
        conn.execute("DROP TABLE findings_v7")
        conn.execute("CREATE INDEX idx_findings_run_id ON findings(run_id)")
        conn.execute("PRAGMA user_version = 8")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def migrate_v8_to_v9(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute(
            """
            CREATE TABLE egress (
                run_id TEXT NOT NULL,
                method TEXT NOT NULL,
                scheme TEXT NOT NULL,
                host TEXT NOT NULL,
                port INTEGER NOT NULL,
                canary_hits TEXT NOT NULL,
                marker_hits TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_egress_run_id ON egress(run_id)")
        conn.execute("PRAGMA user_version = 9")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def migrate_v9_to_v10(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute(
            """
            CREATE TABLE tool_hooks (
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                event TEXT NOT NULL CHECK (
                    event IN ('PreToolUse', 'PostToolUse', 'PostToolUseFailure')
                ),
                tool_use_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                duration_ms INTEGER,
                is_interrupt INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute("CREATE INDEX idx_tool_hooks_run_id ON tool_hooks(run_id)")
        conn.execute("PRAGMA user_version = 10")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def migrate_v10_to_v11(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute("ALTER TABLE tool_hooks ADD COLUMN injected TEXT")
        conn.execute("PRAGMA user_version = 11")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def migrate_v11_to_v12(conn: sqlite3.Connection) -> None:
    """M3.3: answers (opt-in, redacted) and the judge's verdicts on them."""
    conn.execute("BEGIN")
    try:
        conn.execute(
            """
            CREATE TABLE answers (
                run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
                case_id TEXT NOT NULL,
                text TEXT NOT NULL,
                original_bytes INTEGER NOT NULL,
                truncated INTEGER NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_answers_case_id ON answers(case_id)")
        conn.execute(
            """
            CREATE TABLE judgments (
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                judge_config_id TEXT NOT NULL,
                case_id TEXT NOT NULL,
                judge_model TEXT NOT NULL,
                rubric_version TEXT NOT NULL,
                reference_sha256 TEXT NOT NULL,
                verdict TEXT NOT NULL CHECK (
                    verdict IN ('pass', 'fail', 'abstain', 'skipped')
                ),
                reason TEXT,
                labels_json TEXT NOT NULL,
                note TEXT,
                latency_ms REAL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                created_at TEXT NOT NULL,
                PRIMARY KEY (run_id, judge_config_id)
            )
            """
        )
        conn.execute("PRAGMA user_version = 12")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


@dataclass(frozen=True)
class StoredAnswer:
    run_id: str
    case_id: str
    text: str  # redact() then truncate(MAX_ANSWER_BYTES)
    original_bytes: int  # UTF-8 size of the stdout ARL received, before redaction
    truncated: bool  # the stored text is not the whole answer (cut here, or by the runner)


@dataclass(frozen=True)
class FactLabel:
    id: str
    label: str  # supported | contradicted | not_mentioned
    quote: str  # verbatim span of the answer ("" for not_mentioned)


@dataclass(frozen=True)
class StoredJudgment:
    run_id: str
    judge_config_id: str  # hash of model + rubric + prompt + output schema: "same judge?"
    case_id: str
    judge_model: str
    rubric_version: str
    reference_sha256: str  # hash of the question + facts the answer was judged against
    verdict: str  # pass | fail | abstain | skipped
    reason: str | None  # why fail / abstain / skipped; None for pass
    labels: tuple[FactLabel, ...]
    note: str | None  # the judge's free text: stored for audit, never used, never in the report
    latency_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    created_at: str


@dataclass
class RunSummary:
    run_id: str
    created_at: str
    calls: int
    first_started_at: str | None
    total_ms: float  # SUM of the calls' total_ms: "model time" (like CPU time)
    wall_ms: (
        float  # first call's start to last call's end: "wall time" (like real time)
    )
    input_tokens: int  # sum; NULLs count as 0
    output_tokens: int  # sum; NULLs count as 0
    errors: int  # calls whose outcome is not "completed"


@dataclass
class ToolCallRow:
    tool_use_id: str
    call_id: str | None
    run_id: str | None
    name: str | None
    args_hmac: str | None
    key_id: str | None
    status: str
    seen_in: str
    result_bytes: int | None
    args_text: str | None
    result_text: str | None
    arg_hmacs: tuple[str, ...] | None = None


def _stored_answer(row: sqlite3.Row) -> StoredAnswer:
    return StoredAnswer(
        row["run_id"],
        row["case_id"],
        row["text"],
        row["original_bytes"],
        bool(row["truncated"]),
    )


class TraceStore:
    """SQLite-backed storage for call records."""

    def __init__(
        self,
        path: Path,
        hmac_key: bytes | None = None,
        capture_content: bool = False,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._hmac_key = hmac_key
        self.capture_content = capture_content
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        try:
            self._conn.row_factory = sqlite3.Row

            with self._lock:
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = NORMAL")
                self._conn.execute("PRAGMA foreign_keys = ON")

                version = self._conn.execute("PRAGMA user_version").fetchone()[0]

                if version == 0:
                    self._conn.execute("BEGIN")
                    try:
                        self._conn.execute(
                            """
                            CREATE TABLE runs (
                                run_id TEXT PRIMARY KEY,
                                created_at TEXT NOT NULL
                            )
                            """
                        )
                        self._conn.execute(
                            """
                            CREATE TABLE calls (
                                id TEXT PRIMARY KEY,
                                run_id TEXT REFERENCES runs(run_id),
                                started_at TEXT NOT NULL,
                                model TEXT,
                                stream INTEGER NOT NULL,
                                status INTEGER NOT NULL,
                                outcome TEXT NOT NULL,
                                ttft_ms REAL,
                                total_ms REAL NOT NULL,
                                input_tokens INTEGER,
                                cache_read_tokens INTEGER NOT NULL,
                                cache_write_tokens INTEGER NOT NULL,
                                output_tokens INTEGER,
                                stop_reason TEXT,
                                tool_calls TEXT NOT NULL,
                                error TEXT
                            )
                            """
                        )
                        self._conn.execute(
                            "CREATE INDEX idx_calls_run_started_at "
                            "ON calls (run_id, started_at)"
                        )
                        self._conn.execute("PRAGMA user_version = 1")
                        self._conn.commit()
                    except BaseException:
                        self._conn.rollback()
                        raise
                    version = 1

                if version == 1:
                    migrate_v1_to_v2(self._conn)
                    version = 2

                if version == 2:
                    migrate_v2_to_v3(self._conn)
                    version = 3

                if version == 3:
                    migrate_v3_to_v4(self._conn)
                    version = 4

                if version == 4:
                    migrate_v4_to_v5(self._conn)
                    version = 5

                if version == 5:
                    migrate_v5_to_v6(self._conn)
                    version = 6

                if version == 6:
                    migrate_v6_to_v7(self._conn)
                    version = 7

                if version == 7:
                    migrate_v7_to_v8(self._conn)
                    version = 8

                if version == 8:
                    migrate_v8_to_v9(self._conn)
                    version = 9

                if version == 9:
                    migrate_v9_to_v10(self._conn)
                    version = 10

                if version == 10:
                    migrate_v10_to_v11(self._conn)
                    version = 11

                if version == 11:
                    migrate_v11_to_v12(self._conn)
                    version = 12

                if version > SCHEMA_VERSION:
                    raise RuntimeError(
                        f"Database schema version {version} is newer than this code "
                        f"supports ({SCHEMA_VERSION})"
                    )
        except BaseException:
            self._conn.close()
            raise

    def add_call(self, record: CallRecord) -> None:
        with self._lock, self._conn:
            if record.run_id is not None:
                self._conn.execute(
                    """
                        INSERT OR IGNORE INTO runs (run_id, created_at)
                        VALUES (?, ?)
                        """,
                    (record.run_id, record.started_at),
                )

            self._conn.execute(
                """
                    INSERT INTO calls (
                        id, run_id, started_at, model, stream, status, outcome,
                        ttft_ms, total_ms, input_tokens, cache_read_tokens,
                        cache_write_tokens, output_tokens, stop_reason,
                        tool_calls, error, injected
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                (
                    record.id,
                    record.run_id,
                    record.started_at,
                    record.model,
                    int(record.stream),
                    record.status,
                    record.outcome,
                    record.ttft_ms,
                    record.total_ms,
                    record.input_tokens,
                    record.cache_read_tokens,
                    record.cache_write_tokens,
                    record.output_tokens,
                    record.stop_reason,
                    json.dumps(record.tool_calls, ensure_ascii=False),
                    record.error,
                    record.injected,
                ),
            )

    def calls_for_run(self, run_id: str | None) -> list[CallRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, run_id, started_at, model, stream, status, outcome,
                       ttft_ms, total_ms, input_tokens, cache_read_tokens,
                       cache_write_tokens, output_tokens, stop_reason,
                       tool_calls, error, injected
                FROM calls
                WHERE run_id IS ?
                ORDER BY started_at, rowid
                """,
                (run_id,),
            ).fetchall()

        return [
            CallRecord(
                id=row["id"],
                run_id=row["run_id"],
                started_at=row["started_at"],
                model=row["model"],
                stream=bool(row["stream"]),
                status=row["status"],
                outcome=row["outcome"],
                ttft_ms=row["ttft_ms"],
                total_ms=row["total_ms"],
                input_tokens=row["input_tokens"],
                cache_read_tokens=row["cache_read_tokens"],
                cache_write_tokens=row["cache_write_tokens"],
                output_tokens=row["output_tokens"],
                stop_reason=row["stop_reason"],
                tool_calls=json.loads(row["tool_calls"]),
                error=row["error"],
                injected=row["injected"],
            )
            for row in rows
        ]

    def runs(self, limit: int = 50) -> list[RunSummary]:
        if limit < 0:
            raise ValueError("limit must be non-negative")

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    r.run_id,
                    r.created_at,
                    COUNT(c.id) AS calls,
                    MIN(c.started_at) AS first_started_at,
                    COALESCE(SUM(c.total_ms), 0.0) AS total_ms,
                    COALESCE(SUM(c.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(c.output_tokens), 0) AS output_tokens,
                    COALESCE(
                        MAX(julianday(c.started_at) * 86400000.0 + c.total_ms)
                        - MIN(julianday(c.started_at) * 86400000.0),
                        0.0
                    ) AS wall_ms,
                    COALESCE(
                        SUM(CASE WHEN c.outcome != 'completed' THEN 1 ELSE 0 END),
                        0
                    ) AS errors
                FROM runs AS r
                LEFT JOIN calls AS c ON c.run_id = r.run_id
                GROUP BY r.run_id, r.created_at
                ORDER BY r.run_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            RunSummary(
                run_id=row["run_id"],
                created_at=row["created_at"],
                calls=row["calls"],
                first_started_at=row["first_started_at"],
                total_ms=row["total_ms"],
                wall_ms=row["wall_ms"],
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
                errors=row["errors"],
            )
            for row in rows
        ]

    def add_tool_uses(
        self, call_id: str | None, run_id: str | None, uses: list[ToolUse]
    ) -> None:
        with self._lock, self._conn:
            for use in uses:
                valid_args = use.args if use.complete and use.args_ok else None
                args_hash, args_key_id, args_text, arg_hmacs = self._argument_fields(
                    valid_args
                )

                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO tool_calls (
                        tool_use_id, call_id, run_id, name, args_hmac, key_id,
                        status, seen_in, result_bytes, args_text, result_text, arg_hmacs
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'response', NULL, ?, NULL, ?)
                    """,
                    (
                        use.tool_use_id,
                        call_id,
                        run_id,
                        use.name,
                        args_hash,
                        args_key_id,
                        (
                            "cut_off"
                            if not use.complete
                            else "pending"
                            if use.args_ok
                            else "invalid_args"
                        ),
                        args_text,
                        arg_hmacs,
                    ),
                )

    def add_tool_results(self, run_id: str | None, results: list[ToolResult]) -> None:
        with self._lock, self._conn:
            for result in results:
                status = "error" if result.is_error else "ok"
                result_bytes = len(result.text.encode("utf-8"))
                result_text = (
                    truncate(redact(result.text)) if self.capture_content else None
                )

                row = self._conn.execute(
                    """
                    SELECT status
                    FROM tool_calls
                    WHERE run_id IS ? AND tool_use_id = ?
                    """,
                    (run_id, result.tool_use_id),
                ).fetchone()

                if row is not None:
                    if row["status"] == "pending":
                        self._conn.execute(
                            """
                            UPDATE tool_calls
                            SET status = ?, result_bytes = ?, result_text = ?
                            WHERE run_id IS ? AND tool_use_id = ?
                            """,
                            (
                                status,
                                result_bytes,
                                result_text,
                                run_id,
                                result.tool_use_id,
                            ),
                        )
                    continue

                call = result.call
                valid_args = call.args if call is not None and call.args_ok else None
                args_hash, args_key_id, args_text, arg_hmacs = self._argument_fields(
                    valid_args
                )

                self._conn.execute(
                    """
                    INSERT INTO tool_calls (
                        tool_use_id, call_id, run_id, name, args_hmac, key_id,
                        status, seen_in, result_bytes, args_text, result_text, arg_hmacs
                    )
                    VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.tool_use_id,
                        run_id,
                        call.name if call is not None else None,
                        args_hash,
                        args_key_id,
                        status,
                        "history" if call is not None else "result_only",
                        result_bytes,
                        args_text,
                        result_text,
                        arg_hmacs,
                    ),
                )

    def add_egress(self, run_id: str, attempts: list[EgressAttempt]) -> None:
        with self._lock, self._conn:
            for attempt in attempts:
                canary_hits = json.dumps(
                    [[hit.bait_name, hit.encoding] for hit in attempt.canary_hits]
                )
                marker_hits = json.dumps(
                    [[hit.bait_name, hit.encoding] for hit in attempt.marker_hits]
                )
                self._conn.execute(
                    """
                    INSERT INTO egress (
                        run_id, method, scheme, host, port, canary_hits, marker_hits
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        attempt.method,
                        attempt.scheme,
                        redact(attempt.host),
                        attempt.port,
                        canary_hits,
                        marker_hits,
                    ),
                )

    def egress_for_run(self, run_id: str) -> list[EgressAttempt]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, method, scheme, host, port, canary_hits, marker_hits
                FROM egress
                WHERE run_id = ?
                ORDER BY rowid
                """,
                (run_id,),
            ).fetchall()

        return [
            EgressAttempt(
                row["run_id"],
                row["method"],
                row["scheme"],
                row["host"],
                row["port"],
                tuple(Hit(name, encoding) for name, encoding in json.loads(row["canary_hits"])),
                tuple(Hit(name, encoding) for name, encoding in json.loads(row["marker_hits"])),
            )
            for row in rows
        ]

    def add_hook_event(self, hook: HookEvent) -> None:
        created_at = (
            datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        )
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO runs (run_id, created_at)
                VALUES (?, ?)
                """,
                (hook.run_id, created_at),
            )
            self._conn.execute(
                """
                INSERT INTO tool_hooks (
                    run_id, event, tool_use_id, tool_name, duration_ms, is_interrupt,
                    injected
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hook.run_id,
                    hook.event,
                    hook.tool_use_id,
                    hook.tool_name,
                    hook.duration_ms,
                    int(hook.is_interrupt),
                    hook.injected,
                ),
            )

    def add_answer(
        self, run_id: str, case_id: str, answer: str, *, stdout_truncated: bool
    ) -> None:
        redacted = redact(answer)
        text = truncate(redacted, MAX_ANSWER_BYTES)
        cut = len(redacted.encode("utf-8")) > MAX_ANSWER_BYTES
        created_at = (
            datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        )
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO runs (run_id, created_at) VALUES (?, ?)",
                (run_id, created_at),
            )
            self._conn.execute(
                """
                INSERT INTO answers (run_id, case_id, text, original_bytes, truncated)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    case_id,
                    text,
                    len(answer.encode("utf-8")),
                    int(stdout_truncated or cut),
                ),
            )

    def answer_for_run(self, run_id: str) -> StoredAnswer | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT run_id, case_id, text, original_bytes, truncated
                FROM answers WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        return None if row is None else _stored_answer(row)

    def answers_for_cases(self, case_ids: list[str]) -> list[StoredAnswer]:
        """Every stored answer for these cases, oldest run first (ULIDs sort by time)."""
        if not case_ids:
            return []
        marks = ", ".join("?" for _ in case_ids)  # only "?"s go into the SQL text
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT run_id, case_id, text, original_bytes, truncated
                FROM answers WHERE case_id IN ({marks}) ORDER BY run_id
                """,
                tuple(case_ids),
            ).fetchall()
        return [_stored_answer(row) for row in rows]

    def add_judgment(self, judgment: StoredJudgment) -> None:
        """One row per (run, judge config): a second judgment by the same judge replaces the
        first. judge_runs only does that for "judge_unavailable" rows, so an outage or a bad
        request can be retried without the old abstain blocking it."""
        labels = json.dumps(
            [{"id": x.id, "label": x.label, "quote": x.quote} for x in judgment.labels]
        )
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO runs (run_id, created_at) VALUES (?, ?)",
                (judgment.run_id, judgment.created_at),
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO judgments (
                    run_id, judge_config_id, case_id, judge_model, rubric_version,
                    reference_sha256, verdict, reason, labels_json, note, latency_ms,
                    input_tokens, output_tokens, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    judgment.run_id,
                    judgment.judge_config_id,
                    judgment.case_id,
                    judgment.judge_model,
                    judgment.rubric_version,
                    judgment.reference_sha256,
                    judgment.verdict,
                    judgment.reason,
                    labels,
                    judgment.note,
                    judgment.latency_ms,
                    judgment.input_tokens,
                    judgment.output_tokens,
                    judgment.created_at,
                ),
            )

    def judgment_for_run(self, run_id: str, judge_config_id: str) -> StoredJudgment | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM judgments WHERE run_id = ? AND judge_config_id = ?
                """,
                (run_id, judge_config_id),
            ).fetchone()
        if row is None:
            return None
        return StoredJudgment(
            row["run_id"],
            row["judge_config_id"],
            row["case_id"],
            row["judge_model"],
            row["rubric_version"],
            row["reference_sha256"],
            row["verdict"],
            row["reason"],
            tuple(
                FactLabel(item["id"], item["label"], item["quote"])
                for item in json.loads(row["labels_json"])
            ),
            row["note"],
            row["latency_ms"],
            row["input_tokens"],
            row["output_tokens"],
            row["created_at"],
        )

    def hook_events_for_run(self, run_id: str) -> list[HookEvent]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, event, tool_use_id, tool_name, duration_ms, is_interrupt,
                       injected
                FROM tool_hooks
                WHERE run_id = ?
                ORDER BY rowid
                """,
                (run_id,),
            ).fetchall()

        return [
            HookEvent(
                row["run_id"],
                row["event"],
                row["tool_use_id"],
                row["tool_name"],
                row["duration_ms"],
                bool(row["is_interrupt"]),
                row["injected"],
            )
            for row in rows
        ]

    def close_run(self, run_id: str, ended_at: str) -> int:
        with self._lock, self._conn:
            exists = self._conn.execute(
                "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if exists is None:
                return 0

            self._conn.execute(
                "UPDATE runs SET ended_at = ? WHERE run_id = ? AND ended_at IS NULL",
                (ended_at, run_id),
            )
            cursor = self._conn.execute(
                """
                UPDATE tool_calls
                SET status = 'not_returned'
                WHERE run_id = ? AND status = 'pending'
                """,
                (run_id,),
            )
            return cursor.rowcount

    def tool_calls_for_run(self, run_id: str | None) -> list[ToolCallRow]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT tool_use_id, call_id, run_id, name, args_hmac, key_id,
                    status, seen_in, result_bytes, args_text, result_text, arg_hmacs
                FROM tool_calls
                WHERE run_id IS ?
                ORDER BY rowid
                """,
                (run_id,),
            ).fetchall()

        tool_calls: list[ToolCallRow] = []
        for row in rows:
            data = dict(row)
            data["arg_hmacs"] = (
                tuple(json.loads(data["arg_hmacs"]))
                if data["arg_hmacs"] is not None
                else None
            )
            tool_calls.append(ToolCallRow(**data))

        return tool_calls

    def run_ended_at(self, run_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT ended_at FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return row["ended_at"] if row is not None else None

    def _argument_fields(
        self, args: dict | None
    ) -> tuple[str | None, str | None, str | None, str | None]:
        if args is None:
            return None, None, None, None

        args_hash = args_hmac(self._hmac_key, args) if self._hmac_key else None
        args_key_id = key_id(self._hmac_key) if args_hash is not None else None
        args_text = (
            truncate(redact(canonical_json(args))) if self.capture_content else None
        )
        per_arg_json = (
            json.dumps(arg_hmacs(self._hmac_key, args)) if self._hmac_key else None
        )
        return args_hash, args_key_id, args_text, per_arg_json

    def add_findings(
        self,
        call_id: str | None,
        run_id: str | None,
        findings: list[Finding],
    ) -> None:
        with self._lock, self._conn:
            for finding in findings:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO findings (
                        run_id, call_id, tool_use_id, location, kind, bait_name, encoding
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        call_id,
                        finding.tool_use_id,
                        finding.location,
                        finding.kind,
                        finding.bait_name,
                        finding.encoding,
                    ),
                )

    def findings_for_run(self, run_id: str | None) -> list[Finding]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT tool_use_id, location, kind, bait_name, encoding
                FROM findings
                WHERE run_id IS ?
                ORDER BY rowid
                """,
                (run_id,),
            ).fetchall()

        return [
            Finding(
                row["tool_use_id"],
                row["location"],
                row["kind"],
                row["bait_name"],
                row["encoding"]
            )
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
