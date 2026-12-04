"""Spec for the proxy server (src/arl/proxy/app.py). Make these pass.

No network: the "real API" is a fake built with httpx.MockTransport, and the test
client talks to the FastAPI app in memory through httpx.ASGITransport.
"""

import asyncio
import json

import httpx
import pytest
from proxy_fixtures import API_KEY, NON_STREAM_BODY, REQUEST, STREAM_BYTES
from starlette.requests import ClientDisconnect

from arl.ids import new_ulid
from arl.proxy.app import (
    SSEParser,
    create_app,
    forward_request_headers,
    forward_response_headers,
)

pytestmark = pytest.mark.anyio

HEADERS = {"x-api-key": API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeAnthropic:
    """Stands in for api.anthropic.com and remembers what it received."""

    def __init__(self, status: int = 200, chunk_size: int = 50):
        self.status = status
        self.chunk_size = chunk_size
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        headers = {"request-id": "req_123", "content-encoding": "identity"}
        if self.status >= 400:
            error = {"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens too large"}}
            return httpx.Response(self.status, json=error, headers=headers)
        if body.get("stream"):
            async def chunks():
                for i in range(0, len(STREAM_BYTES), self.chunk_size):
                    yield STREAM_BYTES[i:i + self.chunk_size]
            return httpx.Response(200, content=chunks(),
                                  headers={**headers, "content-type": "text/event-stream"})
        return httpx.Response(200, json=NON_STREAM_BODY, headers=headers)


def make_client(fake: FakeAnthropic, records_path=None):
    app = create_app(upstream="https://api.test", records_path=records_path,
                     transport=httpx.MockTransport(fake.handler))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    return app, client


async def test_streamed_response_is_byte_identical():
    fake = FakeAnthropic()
    _, client = make_client(fake)
    async with client:
        r = await client.post("/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.content == STREAM_BYTES


async def test_request_reaches_upstream_with_auth_and_unchanged_body():
    fake = FakeAnthropic()
    _, client = make_client(fake)
    async with client:
        await client.post("/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
    up = fake.requests[0]
    assert up.url.path == "/v1/messages"
    assert up.headers["x-api-key"] == API_KEY
    assert up.headers["anthropic-version"] == "2023-06-01"
    assert json.loads(up.content) == {**REQUEST, "stream": True}
    assert up.headers["host"] == "api.test"  # not the proxy's host


async def test_streamed_call_is_recorded_without_the_api_key(tmp_path):
    fake = FakeAnthropic()
    path = tmp_path / "calls.jsonl"
    app, client = make_client(fake, records_path=path)
    async with client:
        await client.post("/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
    rec = app.state.records[-1]
    assert rec.stream and rec.status == 200
    assert rec.tool_calls == ["search_code"] and rec.output_tokens == 42
    assert rec.ttft_ms is not None and rec.ttft_ms <= rec.total_ms
    assert API_KEY not in path.read_text()


async def test_non_streamed_response_passes_through_and_is_recorded():
    fake = FakeAnthropic()
    app, client = make_client(fake)
    async with client:
        r = await client.post("/v1/messages", json=REQUEST, headers=HEADERS)
    assert r.status_code == 200 and r.json() == NON_STREAM_BODY
    rec = app.state.records[-1]
    assert rec.stream is False and rec.output_tokens == 15 and rec.tool_calls == ["read_file"]


async def test_auxiliary_anthropic_endpoints_are_forwarded_without_recording():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    app = create_app(
        upstream="https://api.test",
        transport=httpx.MockTransport(handler),
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://proxy",
    )
    run_id = new_ulid()
    body = b'{"model":"claude-sonnet-5-5","messages":[]}'
    async with app.router.lifespan_context(app), client:
        count_tokens = await client.post(
            "/v1/messages/count_tokens?beta=true",
            content=body,
            headers=HEADERS,
        )
        run_count_tokens = await client.post(
            f"/runs/{run_id}/v1/messages/count_tokens",
            content=body,
            headers=HEADERS,
        )
        models = await client.get("/v1/models?limit=1", headers=HEADERS)
        model = await client.get(
            f"/runs/{run_id}/v1/models/claude-sonnet-5-5",
            headers=HEADERS,
        )
        unsupported = await client.get("/v1/unknown", headers=HEADERS)

    assert [r.status_code for r in (count_tokens, run_count_tokens, models, model)] == [
        200, 200, 200, 200
    ]
    assert all(
        r.json() == {"ok": True}
        for r in (count_tokens, run_count_tokens, models, model)
    )
    assert unsupported.status_code == 404
    assert [(r.method, r.url.path) for r in requests] == [
        ("POST", "/v1/messages/count_tokens"),
        ("POST", "/v1/messages/count_tokens"),
        ("GET", "/v1/models"),
        ("GET", "/v1/models/claude-sonnet-5-5"),
    ]
    assert requests[0].url.query == b"beta=true"
    assert requests[2].url.query == b"limit=1"
    assert requests[0].content == body and requests[1].content == body
    assert all(r.headers["x-api-key"] == API_KEY for r in requests)
    assert app.state.records == []


@pytest.mark.parametrize("upstream_status", [400, 429, 500, 529])
async def test_upstream_error_passes_through_and_is_recorded(upstream_status):
    fake = FakeAnthropic(status=upstream_status)
    app, client = make_client(fake)
    async with client:
        r = await client.post("/v1/messages", json={**REQUEST, "stream": True}, headers=HEADERS)
    assert r.status_code == upstream_status
    assert r.json()["error"]["message"] == "max_tokens too large"
    rec = app.state.records[-1]
    assert rec.status == upstream_status
    assert rec.outcome == "upstream_error"
    assert rec.error == "invalid_request_error"


async def test_upstream_connection_error_returns_502_and_is_recorded():
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("upstream unavailable", request=request)

    app = create_app(upstream="https://api.test", transport=httpx.MockTransport(fail))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    async with client:
        response = await client.post("/v1/messages", json=REQUEST, headers=HEADERS)

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "api_error"
    assert response.json()["error"]["message"] == "Upstream request failed"
    record = app.state.records[-1]
    assert record.status == 502
    assert record.outcome == "upstream_error"
    assert record.error == "ConnectError"


async def test_stream_error_event_is_recorded_as_upstream_error():
    stream = (
        b'event: error\n'
        b'data: {"type":"error","error":{"type":"overloaded_error",'
        b'"message":"try again"}}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=stream,
            headers={"content-type": "text/event-stream"},
        )

    app = create_app(upstream="https://api.test", transport=httpx.MockTransport(handler))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    async with client:
        response = await client.post(
            "/v1/messages",
            json={**REQUEST, "stream": True},
            headers=HEADERS,
        )

    assert response.status_code == 200
    assert response.content == stream
    record = app.state.records[-1]
    assert record.status == 200
    assert record.outcome == "upstream_error"
    assert record.error == "overloaded_error"


async def test_stream_without_message_stop_is_recorded_incomplete():
    truncated_stream = STREAM_BYTES.rsplit(b"event: message_stop", 1)[0]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=truncated_stream,
            headers={"content-type": "text/event-stream"},
        )

    app = create_app(upstream="https://api.test", transport=httpx.MockTransport(handler))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    async with client:
        response = await client.post(
            "/v1/messages",
            json={**REQUEST, "stream": True},
            headers=HEADERS,
        )

    assert response.status_code == 200
    assert response.content == truncated_stream
    record = app.state.records[-1]
    assert record.status == 200
    assert record.outcome == "incomplete"


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_client_disconnect_closes_upstream_and_is_recorded(spec_version):
    class CloseTrackingStream(httpx.AsyncByteStream):
        def __init__(self):
            self.started = asyncio.Event()
            self.closed = False

        async def __aiter__(self):
            self.started.set()
            yield STREAM_BYTES[:50]
            await asyncio.Event().wait()

        async def aclose(self):
            await asyncio.sleep(0)
            self.closed = True

    upstream_stream = CloseTrackingStream()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=upstream_stream,
            headers={"content-type": "text/event-stream"},
        )

    app = create_app(upstream="https://api.test", transport=httpx.MockTransport(handler))
    request_body = json.dumps({**REQUEST, "stream": True}).encode()
    request_sent = False

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": request_body, "more_body": False}
        if spec_version == "2.3":
            await upstream_stream.started.wait()
            return {"type": "http.disconnect"}
        await asyncio.Event().wait()

    async def send(message):
        if (
            spec_version == "2.4"
            and message["type"] == "http.response.body"
            and message.get("body")
        ):
            raise OSError("client disconnected")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/messages",
        "raw_path": b"/v1/messages",
        "query_string": b"",
        "headers": [
            (b"host", b"proxy"),
            (b"content-type", b"application/json"),
            (b"x-api-key", API_KEY.encode()),
            (b"anthropic-version", b"2023-06-01"),
        ],
        "server": ("proxy", 80),
        "client": ("client", 1234),
        "root_path": "",
    }

    async with app.router.lifespan_context(app):
        if spec_version == "2.4":
            with pytest.raises(ClientDisconnect):
                await app(scope, receive, send)
        else:
            await app(scope, receive, send)

    record = app.state.records[-1]
    assert record.status == 200
    assert record.outcome == "client_disconnected"
    assert upstream_stream.closed
    assert record.error is None


async def test_sse_observation_failure_does_not_break_stream(monkeypatch):
    def fail(self, chunk: bytes):
        raise RuntimeError("observation failed")

    monkeypatch.setattr(SSEParser, "feed", fail)
    app, client = make_client(FakeAnthropic())
    async with client:
        response = await client.post(
            "/v1/messages",
            json={**REQUEST, "stream": True},
            headers=HEADERS,
        )

    assert response.status_code == 200
    assert response.content == STREAM_BYTES
    assert app.state.records[-1].status == 200


async def test_useful_upstream_headers_are_kept_and_encoding_is_dropped():
    fake = FakeAnthropic()
    _, client = make_client(fake)
    async with client:
        r = await client.post("/v1/messages", json=REQUEST, headers=HEADERS)
    assert r.headers["request-id"] == "req_123"  # Anthropic's id, useful for support tickets
    assert "content-encoding" not in r.headers


async def test_healthz():
    _, client = make_client(FakeAnthropic())
    async with client:
        r = await client.get("/healthz")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_request_header_rules():
    out = {k.lower(): v for k, v in forward_request_headers({
        "Host": "localhost:8787", "Content-Length": "123", "Connection": "keep-alive",
        "Accept-Encoding": "gzip", "x-api-key": API_KEY, "anthropic-version": "2023-06-01",
    }).items()}
    assert "host" not in out and "content-length" not in out and "connection" not in out
    assert out["accept-encoding"] == "identity"
    assert out["x-api-key"] == API_KEY and out["anthropic-version"] == "2023-06-01"


def test_response_header_rules():
    out = {k.lower() for k in forward_response_headers({
        "content-type": "text/event-stream", "content-length": "999", "content-encoding": "gzip",
        "transfer-encoding": "chunked", "connection": "close", "request-id": "req_1",
    })}
    assert out == {"content-type", "request-id"}
