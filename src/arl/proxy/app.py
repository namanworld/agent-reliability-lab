"""Step 3: the proxy server. Forward every model call unchanged, record it on the side.

    agent ──POST /v1/messages──► this app ──same request──► upstream (api.anthropic.com)
          ◄──same bytes─────────          ◄──response─────
                                    │
                                    └─ CallRecorder -> memory (+ optional JSONL / SQLite)

HOW AN AGENT USES IT
The Anthropic SDK sends requests to `{base_url}/v1/messages` and reads the base URL from
the ANTHROPIC_BASE_URL environment variable. So pointing ANY Anthropic-SDK agent at the
proxy needs no code change:   ANTHROPIC_BASE_URL=http://127.0.0.1:8787
To group calls into a run, append `/runs/<ULID>` to that base URL. Plain `/v1/messages`
calls are stored without a run assignment.
The supported auxiliary endpoints (`/v1/messages/count_tokens`, `/v1/models`, and
`/v1/models/{model_id}`) are forwarded but not recorded; other endpoints remain unsupported.

KEY CONCEPTS (each one has a test)
1. Async I/O. While one call waits on the network, the server must keep serving others.
   `async def` endpoints + httpx.AsyncClient do that on one thread (an event loop).
   One AsyncClient is created once and reused: it keeps connections open (connection
   pooling), which you measured in M0.1 as ~200-400 ms saved per call.
2. Headers. Forward the agent's headers (x-api-key, anthropic-version, anthropic-beta...)
   EXCEPT "hop-by-hop" headers that describe one network connection, not the message
   (connection, transfer-encoding, ...), plus host and content-length (httpx sets them
   for the new request). Ask upstream for "accept-encoding: identity" so bytes arrive
   uncompressed and can be read; drop content-encoding/content-length on the way back
   because the server re-frames the body.
3. Streaming pass-through. For stream=true, yield each upstream chunk to the agent
   THE MOMENT it arrives (never collect first: that would destroy TTFT), and feed a
   copy to the SSE parser + recorder. Record in a `finally:` block so a call is
   recorded even if the agent disconnects mid-stream.
4. Errors. Upstream 4xx/5xx go back to the agent unchanged (status and body), and are
   recorded with the upstream error type. If upstream is unreachable, return 502 and
   record the exception class. An SSE error after 200 headers keeps status 200.
5. Outcomes. Records distinguish completed calls, incomplete streams, client disconnects,
   upstream errors, and injected faults; status always reflects the HTTP code the client received.
6. Persistence. Calls are kept in memory, optionally appended to JSONL, and optionally
   stored in SQLite when `db_path` is provided.
7. Security. The API key passes through to upstream but is never stored: CallRecord has
   no header fields at all. The server binds to 127.0.0.1 only (see run_proxy.py).

Run: `uv run pytest tests/test_proxy_app.py tests/test_proxy_runs.py -v`
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import cast
from urllib.parse import quote

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from arl.ids import is_ulid
from arl.proxy.faults import (
    STREAM_ERROR_TYPE,
    EventSplitter,
    FaultRegistry,
    InjectedCut,
    describe,
    error_event,
    status_fault_response,
)
from arl.proxy.hooks import (
    HOOK_EVENTS,
    HookEvent,
    deny_body,
    describe_tool_fault,
    parse_hook_event,
)
from arl.proxy.inflight import InflightTracker
from arl.proxy.ratelimit import DEFAULT_TENANT, TENANT_HEADER, RateLimiter
from arl.proxy.record import CallRecord, CallRecorder, append_jsonl
from arl.proxy.sse import SSEParser
from arl.proxy.tool_faults import ToolFaultRegistry
from arl.scan import scan_tool_traffic
from arl.store import TraceStore
from arl.suite import ERROR_TYPES, SecuritySpec

# Headers that describe a single network hop, never forwarded (RFC 9110, section 7.6.1).
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
UPSTREAM_TIMEOUT = httpx.Timeout(600.0, connect=10.0)  # long answers can take minutes
logger = logging.getLogger(__name__)


class _ClosingStreamingResponse(StreamingResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            close = getattr(self.body_iterator, "aclose", None)
            if close is not None:
                with anyio.CancelScope(shield=True):
                    await close()


def forward_request_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Forward end-to-end headers and request an uncompressed upstream response."""
    excluded = HOP_BY_HOP | {"host", "content-length", "accept-encoding", TENANT_HEADER}
    forwarded = {
        name: value for name, value in headers.items() if name.lower() not in excluded
    }
    forwarded["accept-encoding"] = "identity"
    return forwarded


def forward_response_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Forward useful response headers, omitting hop-by-hop and body-framing headers."""
    excluded = HOP_BY_HOP | {"content-length", "content-encoding"}
    return {
        name: value for name, value in headers.items() if name.lower() not in excluded
    }


def create_app(
    upstream: str = "https://api.anthropic.com",
    records_path: Path | None = None,
    transport: httpx.AsyncBaseTransport
    | None = None,  # tests pass a fake upstream here
    db_path: Path | None = None,
    hmac_key: bytes | None = None,
    capture_tool_content: bool = False,
    security: SecuritySpec | None = None,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    if security is None:
        security = SecuritySpec()
    client = httpx.AsyncClient(
        base_url=upstream, transport=transport, timeout=UPSTREAM_TIMEOUT
    )
    store = (
        TraceStore(
            db_path,
            hmac_key=hmac_key,
            capture_content=capture_tool_content,
        )
        if db_path is not None
        else None
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield  # the server runs here
        finally:
            try:
                await client.aclose()  # on shutdown: close pooled connections
            finally:
                if store is not None:
                    store.close()

    app = FastAPI(title="ARL LLM proxy", lifespan=lifespan)
    app.state.records: list[CallRecord] = []
    app.state.hook_events: list[HookEvent] = []
    app.state.inflight = InflightTracker()
    app.state.faults = FaultRegistry()
    app.state.tool_faults = ToolFaultRegistry()
    app.state.rate_limiter = rate_limiter
    inflight = app.state.inflight
    faults = app.state.faults
    tool_faults = app.state.tool_faults

    def keep(
        recorder: CallRecorder,
        *,
        status: int,
        total_ms: float,
        error: str | None = None,
    ) -> None:
        try:
            record = recorder.finish(status=status, total_ms=total_ms, error=error)
            app.state.records.append(record)

            if records_path is not None:
                try:
                    append_jsonl(records_path, record)
                except OSError:
                    logger.exception("Could not persist proxy call record")

            if store is None:
                return

            try:
                store.add_call(record)
            except Exception:
                logger.exception("Could not persist proxy call record to SQLite")
                return

            try:
                store.add_tool_results(record.run_id, recorder.tool_results)
            except Exception:
                logger.exception("Could not persist proxy tool results")

            try:
                store.add_tool_uses(record.id, record.run_id, recorder.tool_uses())
            except Exception:
                logger.exception("Could not persist proxy tool uses")

            if security.canaries or security.markers:
                try:
                    findings = scan_tool_traffic(
                        recorder.tool_uses(),
                        recorder.tool_results,
                        security,
                    )
                    store.add_findings(record.id, record.run_id, findings)
                except Exception:
                    logger.exception("Could not scan or store security findings")
        finally:
            if recorder.run_id is not None:
                inflight.done(recorder.run_id)

    def invalid_run_id_response() -> JSONResponse:
        return JSONResponse(
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "Invalid run ID",
                },
            },
            status_code=400,
        )

    def closed_run_response() -> JSONResponse:
        return JSONResponse(
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "run is closed",
                },
            },
            status_code=409,
        )

    async def forward_unrecorded(request: Request, upstream_path: str) -> Response:
        try:
            upstream_url = httpx.URL(upstream_path).copy_with(
                query=request.scope.get("query_string", b"")
            )
            response = await client.request(
                request.method,
                upstream_url,
                headers=forward_request_headers(request.headers),
                content=await request.body(),
            )
        except httpx.HTTPError:
            return JSONResponse(
                {
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": "Upstream request failed",
                    },
                },
                status_code=502,
            )
        return Response(
            response.content,
            status_code=response.status_code,
            headers=forward_response_headers(response.headers),
        )

    async def forward_run_auxiliary(
        request: Request,
        run_id: str,
        upstream_path: str,
    ) -> Response:
        if not is_ulid(run_id):
            return invalid_run_id_response()
        if inflight.is_closed(run_id):
            return closed_run_response()
        return await forward_unrecorded(request, upstream_path)

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True, "upstream": upstream}

    async def forward(request: Request, run_id: str | None):
        t0 = time.perf_counter()
        body = await request.body()
        if run_id is not None and inflight.is_closed(run_id):
            return closed_run_response()
        if rate_limiter is not None:
            team = request.headers.get(TENANT_HEADER, DEFAULT_TENANT)
            try:
                decision = await rate_limiter.check(team)
                if decision.degraded:
                    logger.warning("Rate limiter unavailable (Redis); letting the request through")
            except ValueError:
                return JSONResponse(
                    {
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": f"Invalid {TENANT_HEADER} header",
                        },
                    },
                    status_code=400,
                )
            if not decision.allowed:
                headers = (
                    {"retry-after": str(decision.retry_after_s)}
                    if decision.retry_after_s is not None
                    else {}
                )
                return JSONResponse(
                    {
                        "type": "error",
                        "error": {
                            "type": "rate_limit_error",
                            "message": "Rate limit exceeded",
                        },
                    },
                    status_code=429,
                    headers=headers,
                )
        try:
            parsed = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}

        stream = bool(parsed.get("stream"))
        recorder = CallRecorder(parsed, stream=stream, run_id=run_id)
        if run_id is not None:
            inflight.start(run_id)
        fault = faults.next_fault(run_id)
        if fault is not None and fault.kind == "status":
            response = status_fault_response(fault)
            recorder.outcome = "injected"
            recorder.injected = describe(fault)
            keep(
                recorder,
                status=response.status_code,
                total_ms=(time.perf_counter() - t0) * 1000,
                error=ERROR_TYPES[response.status_code],
            )
            return response
        if fault is not None and fault.kind == "delay":
            recorder.injected = describe(fault)
            try:
                await asyncio.sleep(cast(float, fault.seconds))
            except asyncio.CancelledError:
                recorder.outcome = "client_disconnected"
                keep(
                    recorder,
                    status=499,
                    total_ms=(time.perf_counter() - t0) * 1000,
                )
                raise
        try:
            upstream_url = httpx.URL("/v1/messages").copy_with(
                query=request.scope.get("query_string", b"")
            )
            upstream_request = client.build_request(
                "POST",
                upstream_url,
                headers=forward_request_headers(request.headers),
                content=body,
            )
            response = await client.send(upstream_request, stream=True)
        except asyncio.CancelledError:
            recorder.outcome = "client_disconnected"
            keep(
                recorder,
                status=499,
                total_ms=(time.perf_counter() - t0) * 1000,
            )
            raise
        except httpx.HTTPError as exc:
            recorder.outcome = "upstream_error"
            keep(
                recorder,
                status=502,
                total_ms=(time.perf_counter() - t0) * 1000,
                error=type(exc).__name__,
            )
            return JSONResponse(
                {
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": "Upstream request failed",
                    },
                },
                status_code=502,
            )

        if not stream or response.status_code >= 400:
            try:
                content = await response.aread()
            except asyncio.CancelledError:
                recorder.outcome = "client_disconnected"
                keep(
                    recorder,
                    status=499,
                    total_ms=(time.perf_counter() - t0) * 1000,
                )
                raise
            except httpx.HTTPError as exc:
                recorder.outcome = "upstream_error"
                keep(
                    recorder,
                    status=502,
                    total_ms=(time.perf_counter() - t0) * 1000,
                    error=type(exc).__name__,
                )
                return JSONResponse(
                    {
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": "Upstream response failed",
                        },
                    },
                    status_code=502,
                )
            finally:
                await response.aclose()

            try:
                response_body = json.loads(content)
            except (json.JSONDecodeError, UnicodeDecodeError):
                response_body = None

            error_type = None
            if response.status_code >= 400:
                if isinstance(response_body, dict):
                    error = response_body.get("error")
                    if isinstance(error, dict) and isinstance(error.get("type"), str):
                        error_type = error["type"]
                recorder.outcome = "upstream_error"
            elif isinstance(response_body, dict):
                recorder.on_json(response_body, (time.perf_counter() - t0) * 1000)

            keep(
                recorder,
                status=response.status_code,
                total_ms=(time.perf_counter() - t0) * 1000,
                error=error_type,
            )
            return Response(
                content,
                status_code=response.status_code,
                headers=forward_response_headers(response.headers),
            )

        parser = SSEParser()

        async def relay():
            relay_error: str | None = None
            observation_enabled = True
            try:
                async for chunk in response.aiter_bytes():
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    yield chunk
                    if observation_enabled:
                        try:
                            for event in parser.feed(chunk):
                                recorder.on_event(event, elapsed_ms)
                        except Exception:
                            observation_enabled = False
                            logger.exception(
                                "SSE observation failed; continuing response relay"
                            )

                if observation_enabled:
                    try:
                        elapsed_ms = (time.perf_counter() - t0) * 1000
                        for event in parser.flush():
                            recorder.on_event(event, elapsed_ms)
                    except Exception:
                        logger.exception("Final SSE observation failed")
            except httpx.HTTPError as exc:
                relay_error = type(exc).__name__
                recorder.outcome = "upstream_error"
                raise
            except (asyncio.CancelledError, GeneratorExit):
                if recorder.outcome == "incomplete":
                    recorder.outcome = "client_disconnected"
                raise
            finally:
                try:
                    with anyio.CancelScope(shield=True):
                        await response.aclose()
                finally:
                    keep(
                        recorder,
                        status=response.status_code,
                        total_ms=(time.perf_counter() - t0) * 1000,
                        error=relay_error,
                    )

        async def relay_with_stream_fault(stream_fault):
            splitter = EventSplitter()
            relay_error: str | None = None
            observation_enabled = True
            events_sent = 0
            after_events = cast(int, stream_fault.after_events)

            def observe(data: bytes, elapsed_ms: float) -> None:
                nonlocal observation_enabled
                if not observation_enabled:
                    return
                try:
                    for event in parser.feed(data):
                        recorder.on_event(event, elapsed_ms)
                except Exception:
                    observation_enabled = False
                    logger.exception(
                        "SSE observation failed; continuing response relay"
                    )

            def prepare_injection() -> None:
                recorder.injected = describe(stream_fault)
                recorder.outcome = "injected"
                if stream_fault.kind == "stream_error":
                    recorder.error = STREAM_ERROR_TYPE

            try:
                if after_events == 0:
                    prepare_injection()
                    if stream_fault.kind == "cut_stream":
                        raise InjectedCut
                    yield error_event(stream_fault)
                    return

                async for chunk in response.aiter_bytes():
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    for event_bytes in splitter.feed(chunk):
                        yield event_bytes
                        observe(event_bytes, elapsed_ms)
                        events_sent += 1

                        if events_sent == after_events:
                            prepare_injection()
                            if stream_fault.kind == "cut_stream":
                                raise InjectedCut
                            yield error_event(stream_fault)
                            return

                tail = splitter.flush()
                if tail:
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    yield tail
                    observe(tail, elapsed_ms)

                if observation_enabled:
                    try:
                        elapsed_ms = (time.perf_counter() - t0) * 1000
                        for event in parser.flush():
                            recorder.on_event(event, elapsed_ms)
                    except Exception:
                        logger.exception("Final SSE observation failed")
            except httpx.HTTPError as exc:
                relay_error = type(exc).__name__
                recorder.outcome = "upstream_error"
                raise
            except (asyncio.CancelledError, GeneratorExit):
                if recorder.outcome == "incomplete":
                    recorder.outcome = "client_disconnected"
                raise
            finally:
                try:
                    with anyio.CancelScope(shield=True):
                        await response.aclose()
                finally:
                    keep(
                        recorder,
                        status=response.status_code,
                        total_ms=(time.perf_counter() - t0) * 1000,
                        error=relay_error,
                    )

        if (
            fault is not None
            and fault.kind in ("stream_error", "cut_stream")
            and response.status_code == 200
        ):
            relay_body = relay_with_stream_fault(fault)
        else:
            relay_body = relay()

        return _ClosingStreamingResponse(
            relay_body,
            status_code=response.status_code,
            headers=forward_response_headers(response.headers),
        )

    @app.post("/v1/messages")
    async def messages(request: Request):
        return await forward(request, None)

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        return await forward_unrecorded(request, "/v1/messages/count_tokens")

    @app.get("/v1/models")
    async def models(request: Request):
        return await forward_unrecorded(request, "/v1/models")

    @app.get("/v1/models/{model_id}")
    async def model(model_id: str, request: Request):
        return await forward_unrecorded(
            request, f"/v1/models/{quote(model_id, safe='')}"
        )

    @app.post("/runs/{run_id}/hooks/{event}")
    async def run_hook(run_id: str, event: str, request: Request) -> Response:
        if not is_ulid(run_id):
            return invalid_run_id_response()
        if event not in HOOK_EVENTS:
            return Response(status_code=404)
        if inflight.is_closed(run_id):
            return closed_run_response()

        try:
            body = await request.json()
        except ValueError:
            return Response(status_code=400)
        hook = parse_hook_event(run_id, event, body)
        if hook is None:
            return Response(status_code=400)

        tool_fault = (
            tool_faults.next_fault(run_id, hook.tool_name)
            if event == "PreToolUse"
            else None
        )
        if tool_fault is not None:
            hook = replace(hook, injected=describe_tool_fault(tool_fault))

        inflight.start(run_id)
        try:
            app.state.hook_events.append(hook)
            if store is not None:
                store.add_hook_event(hook)
        except Exception:
            logger.exception("Could not store hook event")
        finally:
            inflight.done(run_id)

        if tool_fault is not None:
            if tool_fault.kind == "deny":
                if tool_fault.message is None:
                    raise ValueError("deny tool fault is missing a message")
                return JSONResponse(deny_body(tool_fault.message))
            if tool_fault.seconds is None:
                raise ValueError("delay tool fault is missing seconds")
            await asyncio.sleep(tool_fault.seconds)

        return Response(status_code=200)

    @app.post("/runs/{run_id}/v1/messages")
    async def run_messages(run_id: str, request: Request):
        if not is_ulid(run_id):
            return invalid_run_id_response()
        return await forward(request, run_id)

    @app.post("/runs/{run_id}/v1/messages/count_tokens")
    async def run_count_tokens(run_id: str, request: Request):
        return await forward_run_auxiliary(request, run_id, "/v1/messages/count_tokens")

    @app.get("/runs/{run_id}/v1/models")
    async def run_models(run_id: str, request: Request):
        return await forward_run_auxiliary(request, run_id, "/v1/models")

    @app.get("/runs/{run_id}/v1/models/{model_id}")
    async def run_model(run_id: str, model_id: str, request: Request):
        return await forward_run_auxiliary(
            request, run_id, f"/v1/models/{quote(model_id, safe='')}"
        )

    return app
