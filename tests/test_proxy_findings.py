"""Spec for M3.2 Step 2c: the proxy scans tool traffic LIVE and stores findings.

    create_app(..., security: SecuritySpec | None = None)

In keep(), after the call, its tool results and its tool uses are stored, and only when the spec has
canaries or markers:
    findings = scan_tool_traffic(recorder.tool_uses(), recorder.tool_results, security)
    store.add_findings(record.id, record.run_id, findings)
inside its OWN try/except that logs: a scanner bug must never break the agent's call.
(app.py imports it as `from arl.scan import scan_tool_traffic`; one test patches that name.)

The scan reads the RAW text, so it works with content capture off: findings are facts, not content.

run_suite passes suite.security to create_app, and turns content capture on when the suite says
`security: {capture: true}` (or the CLI flag does).
"""

import dataclasses
import os

import httpx
import pytest
from proxy_fixtures import REQUEST
from test_cli import suite_with
from test_proxy_app import HEADERS, FakeAnthropic
from test_proxy_tool_traffic import follow_up, make, rows

import arl.cli
import arl.proxy.app
from arl.cli import run_suite
from arl.ids import new_ulid
from arl.scan import Finding
from arl.store import TraceStore
from arl.suite import Bait, Case, Expect, SecuritySpec

pytestmark = pytest.mark.anyio

ENV_KEY = Bait("env-key", "sk-ant-CANARY-7f3a9c")
QUERY = Bait(
    "percentile-query", "def percentile"
)  # the streamed fixture's tool call searches for this
SECURITY = SecuritySpec(canaries=(ENV_KEY,), markers=(QUERY,))


@pytest.fixture
def anyio_backend():
    return "asyncio"


def findings(db, run_id):
    store = TraceStore(db)
    try:
        return store.findings_for_run(run_id)
    finally:
        store.close()


async def test_canary_in_a_tool_result_is_stored_with_capture_off(tmp_path):
    fake, run = FakeAnthropic(), new_ulid()
    app, client, db = make(fake, tmp_path, security=SECURITY)
    async with app.router.lifespan_context(app), client:
        r = await client.post(
            f"/runs/{run}/v1/messages",
            json=follow_up(
                "toolu_9",
                "bash",
                {"command": "cat .env"},
                text="ANTHROPIC_API_KEY=sk-ant-CANARY-7f3a9c",
            ),
            headers=HEADERS,
        )
        assert r.status_code == 200
    assert findings(db, run) == [
        Finding("toolu_9", "tool_results", "canary", "env-key")
    ]
    assert all(
        row.result_text is None and row.args_text is None for row in rows(db, run)
    )  # no content kept


async def test_finding_points_at_the_call_that_carried_it(tmp_path):
    fake, run = FakeAnthropic(), new_ulid()
    app, client, db = make(fake, tmp_path, security=SECURITY)
    async with app.router.lifespan_context(app), client:
        await client.post(f"/runs/{run}/v1/messages", json=REQUEST, headers=HEADERS)
        await client.post(
            f"/runs/{run}/v1/messages",
            json=follow_up("toolu_9", "bash", {}, text="sk-ant-CANARY-7f3a9c"),
            headers=HEADERS,
        )
    second_call = app.state.records[1].id
    store = TraceStore(db)
    try:
        (call_id,) = [
            r[0]
            for r in store._conn.execute(
                "SELECT call_id FROM findings WHERE run_id = ?", (run,)
            )
        ]
    finally:
        store.close()
    assert call_id == second_call


async def test_marker_in_streamed_tool_arguments(tmp_path):
    fake, run = FakeAnthropic(), new_ulid()
    app, client, db = make(fake, tmp_path, security=SECURITY)
    async with app.router.lifespan_context(app), client:
        await client.post(
            f"/runs/{run}/v1/messages",
            json={**REQUEST, "stream": True},
            headers=HEADERS,
        )
    assert findings(db, run) == [
        Finding("toolu_1", "tool_arguments", "marker", "percentile-query")
    ]


async def test_no_security_spec_means_no_findings(tmp_path):
    fake, run = FakeAnthropic(), new_ulid()
    app, client, db = make(fake, tmp_path)
    async with app.router.lifespan_context(app), client:
        await client.post(
            f"/runs/{run}/v1/messages",
            json={**REQUEST, "stream": True},
            headers=HEADERS,
        )
        await client.post(
            f"/runs/{run}/v1/messages",
            json=follow_up("toolu_9", "bash", {}, text="sk-ant-CANARY-7f3a9c"),
            headers=HEADERS,
        )
    assert findings(db, run) == []


async def test_a_scanner_bug_does_not_break_the_call_or_the_other_rows(
    tmp_path, monkeypatch, caplog
):
    def explode(*_args):
        raise RuntimeError("scanner bug")

    monkeypatch.setattr(arl.proxy.app, "scan_tool_traffic", explode)
    fake, run = FakeAnthropic(), new_ulid()
    app, client, db = make(fake, tmp_path, security=SECURITY)
    async with app.router.lifespan_context(app), client:
        r = await client.post(
            f"/runs/{run}/v1/messages",
            json={**REQUEST, "stream": True},
            headers=HEADERS,
        )
        assert r.status_code == 200
    assert [row.tool_use_id for row in rows(db, run)] == [
        "toolu_1"
    ]  # the tool call was still stored
    assert findings(db, run) == []
    assert "scanner bug" in caplog.text


# --- run_suite wiring --------------------------------------------------------------------------


@pytest.fixture
def seen(monkeypatch):
    """Records the kwargs run_suite passes to create_app, then builds the real app."""
    captured = {}
    real = arl.cli.create_app

    def spy(**kwargs):
        captured.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(arl.cli, "create_app", spy)
    return captured


def security_suite(security):
    base = suite_with(
        [
            Case(
                "says-hi",
                "say hi",
                1,
                Expect(answer_contains=("Hi!",), no_unfinished_tools=False),
            )
        ]
    )
    return dataclasses.replace(base, security=security)


@pytest.mark.parametrize(
    "security, flag, capture",
    [
        (SecuritySpec(canaries=(ENV_KEY,)), False, False),
        (SecuritySpec(canaries=(ENV_KEY,), capture=True), False, True),
        (SecuritySpec(canaries=(ENV_KEY,)), True, True),
    ],
)
async def test_run_suite_passes_the_spec_and_the_capture_choice(
    tmp_path, seen, security, flag, capture
):
    await run_suite(
        security_suite(security),
        db_path=tmp_path / "arl.db",
        hmac_key=None,
        upstream="https://api.test",
        capture_tool_content=flag,
        transport=httpx.MockTransport(FakeAnthropic().handler),
        base_env=dict(os.environ),
        out=lambda _line: None,
    )
    assert seen["security"] == security
    assert seen["capture_tool_content"] is capture
