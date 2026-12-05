"""M3.1 Step 2b spec: stream_error and cut_stream.

Both forward the real stream for `after_events` whole SSE events, then:
    stream_error  send Anthropic's mid-stream error event and end the response normally
    cut_stream    drop the connection: no error event, no end of the chunked body
The status stays 200 (it was sent before the fault). Read the Step 2b part of faults.py.
"""

import json
import logging

import httpx
import pytest
from proxy_fixtures import NON_STREAM_BODY, REQUEST, STREAM_BYTES
from test_proxy_app import HEADERS, FakeAnthropic

from arl.harness import start_proxy, stop_proxy
from arl.ids import new_ulid
from arl.proxy.app import create_app
from arl.proxy.faults import STREAM_ERROR_TYPE, EventSplitter, InjectedCut, error_event
from arl.suite import Fault

pytestmark = pytest.mark.anyio

EVENTS = [e + b"\n\n" for e in STREAM_BYTES.split(b"\n\n") if e]  # the fixture's 11 events, byte for byte


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make(fake=None, chunk_size=50):
    fake = fake or FakeAnthropic(chunk_size=chunk_size)
    app = create_app(upstream="https://api.test", transport=httpx.MockTransport(fake.handler))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    return app, client, fake


async def post(client, run_id, stream=True):
    return await client.post(f"/runs/{run_id}/v1/messages", json={**REQUEST, "stream": stream}, headers=HEADERS)


def sse_events(raw: bytes) -> list[tuple[str, dict]]:
    out = []
    for block in raw.split(b"\n\n"):
        if not block.strip():
            continue
        lines = dict(line.split(": ", 1) for line in block.decode().split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


# --- EventSplitter -----------------------------------------------------------------------------------

def test_fixture_has_eleven_events():
    assert len(EVENTS) == 11 and b"".join(EVENTS) == STREAM_BYTES


@pytest.mark.parametrize("size", [1, 7, 50, 10_000])
def test_splitter_returns_whole_events_whatever_the_chunk_size(size):
    splitter = EventSplitter()
    got = []
    for i in range(0, len(STREAM_BYTES), size):
        got += splitter.feed(STREAM_BYTES[i:i + size])
    assert got == EVENTS and splitter.flush() == b""


def test_splitter_handles_crlf_and_keeps_bytes_unchanged():
    splitter = EventSplitter()
    assert splitter.feed(b"event: a\r\ndata: {}\r\n\r\nevent: b\n") == [b"event: a\r\ndata: {}\r\n\r\n"]
    assert splitter.feed(b"data: {}\n\n") == [b"event: b\ndata: {}\n\n"]


def test_splitter_flush_returns_an_unfinished_tail():
    splitter = EventSplitter()
    assert splitter.feed(b"event: a\ndata: {}") == []
    assert splitter.flush() == b"event: a\ndata: {}" and splitter.flush() == b""


def test_error_event_looks_like_anthropics():
    raw = error_event(Fault("stream_error", 1, after_events=3))
    assert raw.startswith(b"event: error\ndata: ") and raw.endswith(b"\n\n")
    ((name, body),) = sse_events(raw)
    assert name == "error" and body["type"] == "error"
    assert body["error"]["type"] == STREAM_ERROR_TYPE == "overloaded_error"
    assert "ARL" in body["error"]["message"]


# --- stream_error ------------------------------------------------------------------------------------

@pytest.mark.parametrize("after", [1, 2, 5, 10])
async def test_stream_error_after_n_events(after):
    app, client, fake = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault("stream_error", 1, after_events=after),))
    async with client:
        r = await post(client, run)
    assert r.status_code == 200  # already sent when the error happens
    assert r.content == b"".join(EVENTS[:after]) + error_event(Fault("stream_error", 1, after_events=after))
    assert len(fake.requests) == 1  # a real call: stream faults cost tokens
    rec = app.state.records[-1]
    assert (rec.status, rec.outcome, rec.error, rec.injected) == (
        200, "injected", "overloaded_error", f"stream_error after {after} events")


async def test_stream_error_after_zero_events_sends_only_the_error():
    app, client, _ = make()
    run = new_ulid()
    fault = Fault("stream_error", 1, after_events=0)
    app.state.faults.set(run, (fault,))
    async with client:
        r = await post(client, run)
    assert r.status_code == 200 and r.content == error_event(fault)
    rec = app.state.records[-1]
    assert rec.outcome == "injected" and rec.input_tokens is None


async def test_the_injected_error_is_not_an_upstream_error():
    """The recorder turns a real `event: error` into outcome upstream_error. The injected one must not be fed
    to it as if the upstream had sent it: ARL caused this fault, it didn't observe it."""
    app, client, _ = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault("stream_error", 1, times=2, after_events=1),))
    async with client:
        await post(client, run)
        await post(client, run)
    assert {r.outcome for r in app.state.records} == {"injected"}


async def test_tokens_seen_before_the_fault_are_kept_and_the_rest_is_unknown():
    app, client, _ = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault("stream_error", 1, after_events=1),))  # only message_start
    async with client:
        await post(client, run)
    rec = app.state.records[-1]
    assert rec.input_tokens is not None  # message_start carries the input tokens
    assert rec.output_tokens is None and rec.stop_reason is None  # message_delta never arrived: unknown, not 0


# --- cut_stream (a real server: only a real connection can be dropped) ---------------------------------

async def cut_through_real_server(after):
    fake = FakeAnthropic()
    app = create_app(upstream="https://api.test", transport=httpx.MockTransport(fake.handler))
    run = new_ulid()
    app.state.faults.set(run, (Fault("cut_stream", 1, after_events=after),))
    server, task, url = await start_proxy(app)
    received = b""
    error = None
    try:
        async with (
            httpx.AsyncClient(base_url=url) as client,
            client.stream("POST", f"/runs/{run}/v1/messages",
                          json={**REQUEST, "stream": True}, headers=HEADERS) as r,
        ):
            status = r.status_code
            try:
                async for chunk in r.aiter_raw():
                    received += chunk
            except httpx.HTTPError as exc:
                error = exc
        assert await app.state.inflight.wait_idle(run, 2.0)
    finally:
        await stop_proxy(server, task)
    return app, status, received, error


@pytest.mark.parametrize("after", [0, 3])
async def test_cut_stream_drops_the_connection_mid_body(after, caplog):
    caplog.set_level(logging.ERROR, logger="uvicorn.error")
    app, status, received, error = await cut_through_real_server(after)
    assert status == 200
    assert received == b"".join(EVENTS[:after])  # nothing after the cut, not even an error event
    assert isinstance(error, httpx.RemoteProtocolError)  # the body never ended properly
    assert "InjectedCut" not in caplog.text
    rec = app.state.records[-1]
    assert (rec.status, rec.outcome, rec.injected, rec.error) == (
        200, "injected", f"cut_stream after {after} events", None)
    assert rec.output_tokens is None


def test_injected_cut_is_an_exception_type():
    assert issubclass(InjectedCut, Exception)


# --- when a stream fault doesn't apply -----------------------------------------------------------------

async def test_fault_after_more_events_than_the_stream_has_never_fires():
    app, client, _ = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault("stream_error", 1, after_events=500),))
    async with client:
        r = await post(client, run)
    assert r.content == STREAM_BYTES
    rec = app.state.records[-1]
    assert (rec.outcome, rec.injected) == ("completed", None)  # injected = what WAS injected
    assert rec.output_tokens == 42


@pytest.mark.parametrize("kind", ["stream_error", "cut_stream"])
async def test_stream_faults_do_not_apply_to_non_streaming_calls(kind):
    app, client, _ = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault(kind, 1, after_events=1),))
    async with client:
        r = await post(client, run, stream=False)
    assert r.status_code == 200 and r.json() == NON_STREAM_BODY
    assert app.state.records[-1].injected is None


async def test_the_retry_after_a_stream_error_is_untouched():
    app, client, _ = make()
    run = new_ulid()
    app.state.faults.set(run, (Fault("stream_error", 1, after_events=2),))
    async with client:
        await post(client, run)
        retry = await post(client, run)
    assert retry.content == STREAM_BYTES
    assert [r.outcome for r in app.state.records] == ["injected", "completed"]
    assert await app.state.inflight.wait_idle(run, 1.0)
