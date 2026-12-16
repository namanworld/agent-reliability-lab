"""Spec (M3.5 bug): a client that gives up while the proxy waits for the upstream must still be recorded.

FOUND BY THE LOAD TEST (2026-12-16)
At 300 streams, 99 proxied calls had no row in `calls`. Reading the code: forward() awaits
`client.send(...)` until the upstream answers with headers (or a pool connection frees up). If the
client disconnects during that wait, the coroutine is cancelled with asyncio.CancelledError. That
isn't an httpx.HTTPError, so nothing calls keep():
    - the call is never recorded (no row, nothing in app.state.records), and
    - inflight.done() never runs, so the run stays "in flight" forever: the harness's
      wait_idle() then times out and the repeat becomes a harness_error
      ("proxy still writing after 10 s") instead of whatever really happened.
In a normal ARL run this happens when an agent is stopped (timeout) while one of its calls is still
waiting for the model's first byte.

THE RULE (same as the injected-delay path a few lines above it already follows)
Cancelled while waiting -> outcome "client_disconnected", status 499, keep() it, then re-raise
(swallowing a CancelledError would break the server's shutdown and its own cancellation).
"""

import asyncio
import sqlite3

import httpx
import pytest

from arl.ids import new_ulid
from arl.proxy.app import create_app

REQUEST = {"model": "m", "max_tokens": 1, "stream": True, "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def anyio_backend():
    return "asyncio"


class StuckUpstream(httpx.AsyncBaseTransport):
    """Never answers: like a model that hasn't sent its first byte, or a full connection pool."""

    def __init__(self):
        self.reached = asyncio.Event()

    async def handle_async_request(self, request):
        self.reached.set()
        await asyncio.Event().wait()


async def give_up_while_waiting(tmp_path):
    db = tmp_path / "arl.db"
    upstream = StuckUpstream()
    app = create_app(upstream="http://upstream.test", transport=upstream, db_path=db)
    run_id = new_ulid()
    async with app.router.lifespan_context(app):
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test")
        call = asyncio.create_task(client.post(f"/runs/{run_id}/v1/messages", json=REQUEST))
        await asyncio.wait_for(upstream.reached.wait(), 5)  # the proxy is now waiting on the upstream
        call.cancel()  # the client gives up
        with pytest.raises(asyncio.CancelledError):
            await call
        await client.aclose()
        in_flight = app.state.inflight.count(run_id)
        records = list(app.state.records)
    rows = sqlite3.connect(db).execute("SELECT run_id, status, outcome FROM calls").fetchall()
    return run_id, in_flight, records, rows


@pytest.mark.anyio
async def test_the_call_is_recorded_as_client_disconnected(tmp_path):
    run_id, _in_flight, records, rows = await give_up_while_waiting(tmp_path)
    assert rows == [(run_id, 499, "client_disconnected")]
    assert [r.outcome for r in records] == ["client_disconnected"]


@pytest.mark.anyio
async def test_the_run_is_not_left_in_flight(tmp_path):
    _run_id, in_flight, _records, _rows = await give_up_while_waiting(tmp_path)
    assert in_flight == 0  # otherwise wait_idle() times out and the repeat becomes a harness_error


# ------------------------------------------------------------------ and a hang-up MID-stream: still one row

# Found 2026-12-17 in the first version of the fix: an extra `except asyncio.CancelledError` inside
# relay() called keep(), and relay()'s `finally` called keep() again, so a client that hung up
# mid-stream was recorded twice (499 and 200) and inflight.done() ran twice. The branch
# `except (asyncio.CancelledError, GeneratorExit)` already handles this case; the new branch belongs
# only around `client.send(...)`.


class StallsMidStream(httpx.AsyncBaseTransport):
    """Sends the first bytes of a reply, then stalls."""

    def __init__(self):
        self.first_bytes_sent = asyncio.Event()

    async def handle_async_request(self, request):
        sent = self.first_bytes_sent

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'event: message_start\ndata: {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1, "output_tokens": 0}}}\n\n'
                sent.set()
                await asyncio.Event().wait()

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Body())


@pytest.mark.anyio
async def test_a_hang_up_mid_stream_is_recorded_once(tmp_path):
    db = tmp_path / "arl.db"
    upstream = StallsMidStream()
    app = create_app(upstream="http://upstream.test", transport=upstream, db_path=db)
    run_id = new_ulid()
    async with app.router.lifespan_context(app):
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test")

        async def read_all():
            async with client.stream("POST", f"/runs/{run_id}/v1/messages", json=REQUEST) as response:
                async for _ in response.aiter_raw():
                    pass

        call = asyncio.create_task(read_all())
        await asyncio.wait_for(upstream.first_bytes_sent.wait(), 5)
        await asyncio.sleep(0.05)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        await client.aclose()
        await asyncio.sleep(0.05)
        in_flight = app.state.inflight.count(run_id)
        records = [(r.status, r.outcome) for r in app.state.records]
    rows = sqlite3.connect(db).execute("SELECT status, outcome FROM calls").fetchall()
    assert records == [(200, "client_disconnected")]
    assert rows == [(200, "client_disconnected")]
    assert in_flight == 0
