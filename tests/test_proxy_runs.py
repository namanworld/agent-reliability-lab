"""Spec for M2.2's proxy changes: /runs/{run_id}/v1/messages and the SQLite store.

The test runner (M2.4) will start each agent with
    ANTHROPIC_BASE_URL=http://127.0.0.1:8787/runs/<ULID>
and the Anthropic SDK keeps that path, so every call of the run arrives at
/runs/<ULID>/v1/messages with no change to the agent.
"""

import json
import sqlite3

import httpx
import pytest
from proxy_fixtures import NON_STREAM_BODY, REQUEST, STREAM_BYTES
from test_proxy_app import HEADERS, FakeAnthropic

from arl.ids import new_ulid
from arl.proxy.app import create_app
from arl.store import TraceStore

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_client(fake, db_path=None):
    app = create_app(upstream="https://api.test", db_path=db_path,
                     transport=httpx.MockTransport(fake.handler))
    return app, httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")


async def test_run_path_records_the_run_id_and_forwards_to_v1_messages(tmp_path):
    fake = FakeAnthropic()
    db = tmp_path / "arl.db"
    run_id = new_ulid()
    app, client = make_client(fake, db)
    async with app.router.lifespan_context(app), client:
        r = await client.post(f"/runs/{run_id}/v1/messages",
                              json={**REQUEST, "stream": True}, headers=HEADERS)
    assert r.status_code == 200
    assert r.content == STREAM_BYTES
    assert fake.requests[0].url.path == "/v1/messages"  # the prefix is ARL's, not Anthropic's
    assert app.state.records[-1].run_id == run_id
    store = TraceStore(db)
    assert [c.id for c in store.calls_for_run(run_id)] == [app.state.records[-1].id]
    store.close()


async def test_plain_path_is_unassigned(tmp_path):
    fake = FakeAnthropic()
    db = tmp_path / "arl.db"
    app, client = make_client(fake, db)
    async with app.router.lifespan_context(app), client:
        r = await client.post("/v1/messages", json=REQUEST, headers=HEADERS)
    assert r.status_code == 200
    assert app.state.records[-1].run_id is None
    store = TraceStore(db)
    assert len(store.calls_for_run(None)) == 1
    assert store.runs() == []
    store.close()


async def test_interleaved_runs_are_grouped_exactly(tmp_path):
    fake = FakeAnthropic()
    db = tmp_path / "arl.db"
    run_a, run_b = new_ulid(), new_ulid()
    app, client = make_client(fake, db)
    async with app.router.lifespan_context(app), client:
        for run in (run_a, run_b, run_a, run_b, run_a):
            await client.post(f"/runs/{run}/v1/messages", json=REQUEST, headers=HEADERS)
    store = TraceStore(db)
    assert len(store.calls_for_run(run_a)) == 3
    assert len(store.calls_for_run(run_b)) == 2
    store.close()


@pytest.mark.parametrize(
    "bad",
    [
        "not-a-ulid",
        "01aryz6s41tsv4rrffq69g5fav",  # lowercase
        "01ARYZ6S41TSV4RRFFQ69G5FA",  # 25 chars
        "x');%20DROP%20TABLE%20calls;--",
        "%3Cimg%20src=x%20onerror=alert(1)%3E",
        "01ARYZ6S41TSV4RRFFQ69G5FAV%0A",  # URL-encoded newline after a valid ULID
        "A" * 5000,
    ],
)
async def test_invalid_run_id_is_rejected_before_anything_happens(tmp_path, bad):
    fake = FakeAnthropic()
    app, client = make_client(fake, tmp_path / "arl.db")
    async with app.router.lifespan_context(app), client:
        r = await client.post(f"/runs/{bad}/v1/messages", json=REQUEST, headers=HEADERS)
    assert r.status_code == 400
    body = r.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"
    assert "onerror" not in r.text and "DROP" not in r.text  # never echo the bad value back
    assert fake.requests == []  # nothing was forwarded
    assert app.state.records == []  # nothing was recorded


async def test_store_is_optional():
    fake = FakeAnthropic()
    app, client = make_client(fake, db_path=None)
    async with app.router.lifespan_context(app), client:
        r = await client.post(f"/runs/{new_ulid()}/v1/messages", json=REQUEST, headers=HEADERS)
    assert r.status_code == 200
    assert json.loads(r.content)["type"] == "message"


@pytest.mark.parametrize("stream", [False, True])
async def test_database_write_failure_does_not_break_response(monkeypatch, tmp_path, stream):
    def fail_add_call(self, record):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(TraceStore, "add_call", fail_add_call)

    fake = FakeAnthropic()
    app, client = make_client(fake, tmp_path / "arl.db")
    async with app.router.lifespan_context(app), client:
        response = await client.post(
            f"/runs/{new_ulid()}/v1/messages",
            json={**REQUEST, "stream": stream},
            headers=HEADERS,
        )

    assert response.status_code == 200
    if stream:
        assert response.content == STREAM_BYTES
    else:
        assert response.json() == NON_STREAM_BODY
