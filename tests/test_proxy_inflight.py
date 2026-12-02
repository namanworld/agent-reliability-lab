"""Spec for M2.4 Step 3a: the in-flight tracker, and its wiring into the proxy.

Wiring (in app.py):
- create_app makes one InflightTracker and exposes it as app.state.inflight.
- In forward(), right after `await request.body()`: if run_id is set and inflight.is_closed(run_id)
  -> 409 {"type": "error", "error": {"type": "invalid_request_error", "message": "run is closed"}},
  nothing forwarded, nothing recorded. (Check AFTER the body read: the run may have been closed
  while the body was arriving, and there must be no `await` between this check and start().)
- inflight.start(run_id) right after the CallRecorder is created, and not earlier: from that point
  every path ends in keep(), so every start() has a matching done(). Starting earlier (e.g. in
  the route) leaks a count when the client leaves before sending its body.
- keep() calls inflight.done(run_id) in a `finally`, when the recorder has a run_id, so the count
  goes down on EVERY path: success, upstream error, 502, client disconnect, storage failure.
- Plain /v1/messages (no run) is not tracked.
"""

import asyncio
import json
import time

import httpx
import pytest
from proxy_fixtures import API_KEY, REQUEST, STREAM_BYTES
from starlette.requests import ClientDisconnect
from test_proxy_app import HEADERS, FakeAnthropic

from arl.ids import new_ulid
from arl.proxy.app import create_app
from arl.proxy.inflight import InflightTracker
from arl.store import TraceStore

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ------------------------------------------------------------------ the tracker


def test_counts_per_run():
    t = InflightTracker()
    t.start("A")
    t.start("A")
    t.start("B")
    assert (t.count("A"), t.count("B"), t.count("C")) == (2, 1, 0)
    t.done("A")
    assert t.count("A") == 1


def test_count_never_goes_negative():
    t = InflightTracker()
    t.done("A")  # a stray done() ...
    t.start("A")
    assert t.count("A") == 1  # ... must not hide a real in-flight request


def test_finished_runs_are_forgotten():
    t = InflightTracker()
    t.start("A")
    t.done("A")
    assert t._counts == {}  # no unbounded growth (the docstring names this dict)


async def test_wait_idle_returns_at_once_when_idle():
    start = time.monotonic()
    assert await InflightTracker().wait_idle("A", timeout_s=5)
    assert time.monotonic() - start < 0.5


async def test_wait_idle_waits_for_the_last_done():
    t = InflightTracker()
    t.start("A")

    async def finish_later():
        await asyncio.sleep(0.2)
        t.done("A")

    task = asyncio.create_task(finish_later())
    start = time.monotonic()
    assert await t.wait_idle("A", timeout_s=5)
    assert 0.15 < time.monotonic() - start < 2
    await task


async def test_wait_idle_times_out():
    t = InflightTracker()
    t.start("A")  # a leaked count: never done()
    start = time.monotonic()
    assert await t.wait_idle("A", timeout_s=0.3) is False
    assert time.monotonic() - start < 2


async def test_other_runs_do_not_block():
    t = InflightTracker()
    t.start("B")
    assert await t.wait_idle("A", timeout_s=0.3)


def test_close():
    t = InflightTracker()
    assert not t.is_closed("A")
    t.close("A")
    assert t.is_closed("A") and not t.is_closed("B")


# ------------------------------------------------------------------ wiring into the proxy


def make(fake, tmp_path):
    app = create_app(upstream="https://api.test", db_path=tmp_path / "arl.db",
                     transport=httpx.MockTransport(fake.handler))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    return app, client


@pytest.mark.parametrize("stream, status", [(True, 200), (False, 200), (False, 529), (True, 529)])
async def test_count_returns_to_zero_after_every_call(tmp_path, stream, status):
    fake = FakeAnthropic(status=status)
    run = new_ulid()
    app, client = make(fake, tmp_path)
    async with app.router.lifespan_context(app), client:
        r = await client.post(f"/runs/{run}/v1/messages", json={**REQUEST, "stream": stream}, headers=HEADERS)
        assert r.status_code == status
        assert app.state.inflight.count(run) == 0


async def test_count_returns_to_zero_when_upstream_is_unreachable(tmp_path):
    def refuse(request):
        raise httpx.ConnectError("refused")

    run = new_ulid()
    app = create_app(upstream="https://api.test", db_path=tmp_path / "arl.db",
                     transport=httpx.MockTransport(refuse))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
        r = await client.post(f"/runs/{run}/v1/messages", json=REQUEST, headers=HEADERS)
    assert r.status_code == 502
    assert app.state.inflight.count(run) == 0


async def test_count_returns_to_zero_when_storage_fails(tmp_path, monkeypatch):
    def boom(self, record):
        raise RuntimeError("disk full")

    monkeypatch.setattr(TraceStore, "add_call", boom)
    run = new_ulid()
    app, client = make(FakeAnthropic(), tmp_path)
    async with app.router.lifespan_context(app), client:
        await client.post(f"/runs/{run}/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
        assert app.state.inflight.count(run) == 0


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_count_returns_to_zero_after_a_client_disconnect(tmp_path, spec_version):
    run = new_ulid()
    app, _ = make(FakeAnthropic(), tmp_path)
    body = json.dumps({**REQUEST, "stream": True}).encode()
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        if spec_version == "2.4":
            await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            raise OSError("client gone")

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": spec_version}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": f"/runs/{run}/v1/messages",
        "raw_path": f"/runs/{run}/v1/messages".encode(), "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"x-api-key", API_KEY.encode()),
                    (b"anthropic-version", b"2023-06-01")],
        "server": ("proxy", 80), "client": ("client", 1), "root_path": "",
    }
    async with app.router.lifespan_context(app):
        try:
            await app(scope, receive, send)
        except (ClientDisconnect, OSError, asyncio.CancelledError):
            pass
    assert app.state.inflight.count(run) == 0


async def test_count_stays_zero_when_the_client_leaves_before_sending_the_body(tmp_path):
    run = new_ulid()
    app, _ = make(FakeAnthropic(), tmp_path)

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": f"/runs/{run}/v1/messages",
        "raw_path": f"/runs/{run}/v1/messages".encode(), "query_string": b"", "headers": [],
        "server": ("proxy", 80), "client": ("client", 1), "root_path": "",
    }
    async with app.router.lifespan_context(app):
        try:
            await app(scope, receive, send)
        except (ClientDisconnect, OSError, asyncio.CancelledError):
            pass
    assert app.state.inflight.count(run) == 0


async def test_closed_run_is_refused(tmp_path):
    fake = FakeAnthropic()
    run = new_ulid()
    app, client = make(fake, tmp_path)
    async with app.router.lifespan_context(app), client:
        app.state.inflight.close(run)
        r = await client.post(f"/runs/{run}/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
    assert r.status_code == 409
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert fake.requests == []  # not forwarded
    assert app.state.records == []  # not recorded
    assert app.state.inflight.count(run) == 0


async def test_plain_path_is_not_tracked(tmp_path):
    app, client = make(FakeAnthropic(), tmp_path)
    async with app.router.lifespan_context(app), client:
        r = await client.post("/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
    assert r.content == STREAM_BYTES
