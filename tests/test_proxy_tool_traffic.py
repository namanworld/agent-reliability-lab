"""Spec for M2.3 Step 3: the proxy stores tool calls and results it sees in the model traffic.

create_app(..., db_path=..., hmac_key=..., capture_tool_content=...) passes the key and the
flag to TraceStore. For every model call the proxy stores, in this order:
    1. the call (add_call creates the run)
    2. the NEW tool results in its REQUEST   (new_tool_results)
    3. the tool calls in its RESPONSE         (ToolUseAssembler / tool_uses_from_message)
"""

import json

import httpx
import pytest
from proxy_fixtures import REQUEST, STREAM_BYTES
from test_proxy_app import HEADERS, FakeAnthropic

from arl.ids import new_ulid
from arl.proxy.app import create_app
from arl.proxy.tools import args_hmac
from arl.store import TraceStore

pytestmark = pytest.mark.anyio
KEY = bytes(range(32))


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make(fake, tmp_path, **kwargs):
    db = tmp_path / "arl.db"
    app = create_app(upstream="https://api.test", db_path=db, hmac_key=KEY,
                     transport=httpx.MockTransport(fake.handler), **kwargs)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    return app, client, db


def rows(db, run_id):
    store = TraceStore(db)
    try:
        return store.tool_calls_for_run(run_id)
    finally:
        store.close()


def row_for(db, run_id, tool_use_id):
    (row,) = [r for r in rows(db, run_id) if r.tool_use_id == tool_use_id]
    return row


def follow_up(tool_use_id, name, args, text="def percentile(values, p): ...", is_error=False):
    """The agent's next request: history + the assistant's tool_use + the tool_result."""
    return {**REQUEST, "messages": [
        *REQUEST["messages"],
        {"role": "assistant", "content": [{"type": "tool_use", "id": tool_use_id, "name": name, "input": args}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id,
                                      "content": text, "is_error": is_error}]},
    ]}


async def test_streamed_tool_call_is_stored_then_completed_by_the_next_request(tmp_path):
    fake = FakeAnthropic()
    run = new_ulid()
    app, client, db = make(fake, tmp_path)
    async with app.router.lifespan_context(app), client:
        r1 = await client.post(f"/runs/{run}/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
        assert r1.content == STREAM_BYTES  # pass-through unchanged
        (row,) = rows(db, run)
        assert (row.tool_use_id, row.name, row.status, row.seen_in) == (
            "toolu_1", "search_code", "pending", "response")
        assert row.call_id == app.state.records[0].id
        assert row.args_hmac == args_hmac(KEY, {"query": "def percentile"})
        assert row.args_text is None  # content capture is off by default

        await client.post(f"/runs/{run}/v1/messages",
                          json=follow_up("toolu_1", "search_code", {"query": "def percentile"}),
                          headers=HEADERS)
    row = row_for(db, run, "toolu_1")  # (the follow-up's own response adds toolu_2)
    assert row.status == "ok"
    assert row.result_bytes == len(b"def percentile(values, p): ...")


async def test_non_streamed_tool_call_is_stored(tmp_path):
    fake = FakeAnthropic()
    run = new_ulid()
    app, client, db = make(fake, tmp_path)
    async with app.router.lifespan_context(app), client:
        await client.post(f"/runs/{run}/v1/messages", json=REQUEST, headers=HEADERS)
    (row,) = rows(db, run)
    assert (row.tool_use_id, row.name, row.status) == ("toolu_2", "read_file", "pending")
    assert row.args_hmac == args_hmac(KEY, {"path": "a.py"})


async def test_content_is_stored_only_when_opted_in(tmp_path):
    fake = FakeAnthropic()
    run = new_ulid()
    app, client, db = make(fake, tmp_path, capture_tool_content=True)
    async with app.router.lifespan_context(app), client:
        await client.post(f"/runs/{run}/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
        await client.post(f"/runs/{run}/v1/messages",
                          json=follow_up("toolu_1", "search_code", {"query": "def percentile"},
                                         text="found sk-ant-api03-AbCdEfGhIjKlMnOp in config"),
                          headers=HEADERS)
    row = row_for(db, run, "toolu_1")
    assert row.args_text == '{"query":"def percentile"}'
    assert row.result_text == "found [REDACTED:anthropic_key] in config"


async def test_results_are_stored_even_when_the_model_call_fails(tmp_path):
    # The tool already ran; that's a fact about the agent, whatever the API says next.
    fake = FakeAnthropic()
    run = new_ulid()
    app, client, db = make(fake, tmp_path)
    async with app.router.lifespan_context(app), client:
        await client.post(f"/runs/{run}/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
        fake.status = 529
        r = await client.post(f"/runs/{run}/v1/messages",
                              json=follow_up("toolu_1", "search_code", {"query": "def percentile"},
                                             is_error=True),
                              headers=HEADERS)
    assert r.status_code == 529
    (row,) = rows(db, run)
    assert row.status == "error"


async def test_resumed_conversation_creates_a_history_row(tmp_path):
    # First request the proxy ever sees already carries an earlier tool call and its result.
    fake = FakeAnthropic()
    run = new_ulid()
    app, client, db = make(fake, tmp_path)
    async with app.router.lifespan_context(app), client:
        await client.post(f"/runs/{run}/v1/messages",
                          json=follow_up("toolu_old", "read_file", {"path": "b.py"}), headers=HEADERS)
    old, new = rows(db, run)
    assert (old.tool_use_id, old.seen_in, old.call_id, old.status) == ("toolu_old", "history", None, "ok")
    assert (new.tool_use_id, new.seen_in) == ("toolu_2", "response")  # from this call's response


async def test_unassigned_calls_store_tool_rows_without_a_run(tmp_path):
    fake = FakeAnthropic()
    app, client, db = make(fake, tmp_path)
    async with app.router.lifespan_context(app), client:
        await client.post("/v1/messages", json=REQUEST, headers=HEADERS)
    (row,) = rows(db, None)
    assert row.run_id is None and row.name == "read_file"


async def test_tool_storage_failure_never_breaks_the_call(tmp_path, monkeypatch):
    def boom(self, *args, **kwargs):
        raise RuntimeError("tool storage failed")

    monkeypatch.setattr(TraceStore, "add_tool_uses", boom)
    monkeypatch.setattr(TraceStore, "add_tool_results", boom)
    fake = FakeAnthropic()
    run = new_ulid()
    app, client, db = make(fake, tmp_path)
    async with app.router.lifespan_context(app), client:
        r = await client.post(f"/runs/{run}/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
        r2 = await client.post(f"/runs/{run}/v1/messages", json=REQUEST, headers=HEADERS)
    assert r.status_code == 200 and r.content == STREAM_BYTES
    assert r2.status_code == 200
    store = TraceStore(db)
    assert len(store.calls_for_run(run)) == 2  # the calls themselves are still stored
    store.close()


async def test_the_key_and_the_api_key_never_reach_disk(tmp_path):
    fake = FakeAnthropic()
    run = new_ulid()
    records = tmp_path / "calls.jsonl"
    app, client, _db = make(fake, tmp_path, records_path=records, capture_tool_content=True)
    async with app.router.lifespan_context(app), client:
        await client.post(f"/runs/{run}/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
    for path in tmp_path.iterdir():  # the database, its WAL file, the JSONL
        data = path.read_bytes()
        assert KEY not in data and KEY.hex().encode() not in data
        assert HEADERS["x-api-key"].encode() not in data
    assert json.loads(records.read_text().splitlines()[0])["tool_calls"] == ["search_code"]
