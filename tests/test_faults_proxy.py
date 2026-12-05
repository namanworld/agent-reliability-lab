"""M3.1 Step 2a spec: the proxy injects `status` and `delay` faults, per run, and records them as injected.

Read src/arl/proxy/faults.py first: it explains the design. Step 2b adds stream_error and cut_stream.
"""

import asyncio
import json
import sqlite3
import time

import httpx
import pytest
from proxy_fixtures import NON_STREAM_BODY, REQUEST, STREAM_BYTES
from test_proxy_app import HEADERS, FakeAnthropic
from test_store import make_record

from arl.ids import new_ulid
from arl.proxy.app import create_app
from arl.proxy.faults import FaultRegistry, describe, status_fault_response
from arl.proxy.record import CallRecord
from arl.store import SCHEMA_VERSION, TraceStore
from arl.suite import Fault

pytestmark = pytest.mark.anyio

OVERLOAD = Fault("status", 1, status=529)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make(fake=None, db=None):
    fake = fake or FakeAnthropic()
    app = create_app(upstream="https://api.test", transport=httpx.MockTransport(fake.handler), db_path=db)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    return app, client, fake


async def post(client, run_id, stream=False):
    return await client.post(f"/runs/{run_id}/v1/messages", json={**REQUEST, "stream": stream}, headers=HEADERS)


# --- the registry ------------------------------------------------------------------------------------

def test_registry_counts_calls_per_run_from_one():
    reg = FaultRegistry()
    a, b = new_ulid(), new_ulid()
    reg.set(a, (Fault("status", 2, times=2, status=529),))
    reg.set(b, (Fault("status", 1, status=500),))
    assert [reg.next_fault(a) for _ in range(4)] == [None, *[Fault("status", 2, times=2, status=529)] * 2, None]
    assert reg.next_fault(b) == Fault("status", 1, status=500)  # b has its own counter


def test_no_plan_or_no_run_id_means_no_fault():
    reg = FaultRegistry()
    assert reg.next_fault(new_ulid()) is None
    assert reg.next_fault(None) is None


def test_set_resets_the_counter_and_clear_forgets_the_run():
    reg = FaultRegistry()
    run = new_ulid()
    reg.set(run, (OVERLOAD,))
    assert reg.next_fault(run) == OVERLOAD
    reg.set(run, (OVERLOAD,))  # the same run ID set again starts from call 1
    assert reg.next_fault(run) == OVERLOAD
    reg.clear(run)
    assert reg.next_fault(run) is None
    reg.clear(run)  # clearing twice is harmless


@pytest.mark.parametrize("fault, text", [
    (Fault("status", 1, status=529), "status 529"),
    (Fault("delay", 1, seconds=2.5), "delay 2.5s"),
    (Fault("delay", 1, seconds=20.0), "delay 20s"),
    (Fault("stream_error", 1, after_events=5), "stream_error after 5 events"),
    (Fault("cut_stream", 1, after_events=0), "cut_stream after 0 events"),
])
def test_describe(fault, text):
    assert describe(fault) == text


# --- the fake error looks like the real one ----------------------------------------------------------

@pytest.mark.parametrize("status, error_type", [
    (400, "invalid_request_error"), (429, "rate_limit_error"), (500, "api_error"), (529, "overloaded_error"),
])
def test_status_response_has_anthropics_error_shape(status, error_type):
    response = status_fault_response(Fault("status", 1, status=status))
    body = json.loads(response.body)
    assert response.status_code == status
    assert body["type"] == "error" and body["error"]["type"] == error_type
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    assert response.headers["content-type"] == "application/json"
    assert "retry-after" not in response.headers


def test_retry_after_header_only_when_asked_for():
    response = status_fault_response(Fault("status", 1, status=429, retry_after_s=3))
    assert response.headers["retry-after"] == "3"


# --- the proxy: status faults -------------------------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True])
async def test_status_fault_is_answered_by_the_proxy_without_calling_upstream(stream):
    app, client, fake = make()
    run = new_ulid()
    app.state.faults.set(run, (OVERLOAD,))
    async with client:
        r = await post(client, run, stream=stream)
    assert r.status_code == 529 and r.json()["error"]["type"] == "overloaded_error"
    assert fake.requests == []  # nothing forwarded: an injected status costs no tokens
    rec = app.state.records[-1]
    assert (rec.run_id, rec.status, rec.outcome, rec.injected, rec.error) == (
        run, 529, "injected", "status 529", "overloaded_error")
    assert rec.input_tokens is None and rec.output_tokens is None


async def test_the_retry_is_the_next_call_and_goes_through():
    app, client, fake = make()
    run = new_ulid()
    app.state.faults.set(run, (OVERLOAD,))
    async with client:
        first = await post(client, run)
        retry = await post(client, run)
    assert (first.status_code, retry.status_code) == (529, 200)
    assert retry.json() == NON_STREAM_BODY and len(fake.requests) == 1
    assert [(r.outcome, r.injected) for r in app.state.records] == [("injected", "status 529"), ("completed", None)]


async def test_times_fails_consecutive_calls():
    app, client, _ = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault("status", 1, times=3, status=429, retry_after_s=1),))
    async with client:
        statuses = [(await post(client, run)).status_code for _ in range(4)]
    assert statuses == [429, 429, 429, 200]


async def test_runs_without_a_plan_and_plain_calls_are_untouched():
    app, client, fake = make()
    faulted, other = new_ulid(), new_ulid()
    app.state.faults.set(faulted, (Fault("status", 1, times=5, status=500),))
    async with client:
        assert (await post(client, other)).status_code == 200
        assert (await client.post("/v1/messages", json=REQUEST, headers=HEADERS)).status_code == 200
    assert len(fake.requests) == 2 and all(r.injected is None for r in app.state.records)


async def test_auxiliary_calls_are_not_counted():
    app, client, _ = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault("status", 2, status=529),))  # the 2nd MODEL call
    async with client:
        await client.post(f"/runs/{run}/v1/messages/count_tokens", json=REQUEST, headers=HEADERS)
        assert (await post(client, run)).status_code == 200
        assert (await post(client, run)).status_code == 529


async def test_injected_calls_are_not_upstream_errors():
    """The harness's "every call upstream_error -> harness_error" rule must never see an injected fault."""
    app, client, _ = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault("status", 1, times=3, status=529),))
    async with client:
        for _ in range(3):
            await post(client, run)
    assert {r.outcome for r in app.state.records} == {"injected"}


async def test_the_run_becomes_idle_after_an_injected_call():
    app, client, _ = make()
    run = new_ulid()
    app.state.faults.set(run, (OVERLOAD,))
    async with client:
        await post(client, run)
    assert await app.state.inflight.wait_idle(run, 1.0)


# --- the proxy: delay faults --------------------------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True])
async def test_delay_waits_then_forwards_the_real_response(stream):
    app, client, fake = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault("delay", 1, seconds=0.3),))
    async with client:
        t0 = time.perf_counter()
        r = await post(client, run, stream=stream)
        waited = time.perf_counter() - t0
    assert waited >= 0.3 and r.status_code == 200
    assert (r.content == STREAM_BYTES) if stream else (r.json() == NON_STREAM_BODY)
    assert len(fake.requests) == 1
    rec = app.state.records[-1]
    assert rec.outcome == "completed" and rec.injected == "delay 0.3s"  # real response, real outcome
    assert rec.total_ms >= 300


async def test_agent_giving_up_during_a_delay_is_still_recorded():
    app, client, fake = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault("delay", 1, seconds=30.0),))
    async with client:
        task = asyncio.create_task(post(client, run))
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await app.state.inflight.wait_idle(run, 1.0)  # otherwise the runner would wait for nothing
    rec = app.state.records[-1]
    assert (rec.outcome, rec.injected) == ("client_disconnected", "delay 30s")
    assert fake.requests == []


# --- storage: schema v5 --------------------------------------------------------------------------------

def test_call_record_has_an_injected_field_defaulting_to_none():
    assert make_record(1).injected is None
    assert "injected" in CallRecord.__dataclass_fields__


async def test_injected_is_stored_and_read_back(tmp_path):
    db = tmp_path / "arl.db"
    app, client, _ = make(db=db)
    run = new_ulid()
    app.state.faults.set(run, (OVERLOAD,))
    async with app.router.lifespan_context(app), client:
        await post(client, run)
        await post(client, run)
    store = TraceStore(db)
    try:
        assert [(c.outcome, c.injected) for c in store.calls_for_run(run)] == [
            ("injected", "status 529"), ("completed", None)]
    finally:
        store.close()


def test_v4_file_is_migrated_to_v5(tmp_path):
    from test_forbid_match import make_v3_file

    from arl.store import migrate_v3_to_v4

    path = tmp_path / "arl.db"
    make_v3_file(path)
    conn = sqlite3.connect(path)
    migrate_v3_to_v4(conn)
    conn.close()
    TraceStore(path).close()
    conn = sqlite3.connect(path)
    cols = [row[1] for row in conn.execute("PRAGMA table_info(calls)")]
    assert "injected" in cols and conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 5
    conn.close()
