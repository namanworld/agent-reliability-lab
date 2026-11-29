"""Step 3: the proxy server. Forward every model call unchanged, record it on the side.

    agent ──POST /v1/messages──► this app ──same request──► upstream (api.anthropic.com)
          ◄──same bytes─────────          ◄──response─────
                                    │
                                    └─ CallRecorder -> app.state.records (+ JSONL file)

HOW AN AGENT USES IT
The Anthropic SDK sends requests to `{base_url}/v1/messages` and reads the base URL from
the ANTHROPIC_BASE_URL environment variable. So pointing ANY Anthropic-SDK agent at the
proxy needs no code change:   ANTHROPIC_BASE_URL=http://127.0.0.1:8787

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
   and upstream errors; status always reflects the HTTP code the client received.
6. Security. The API key passes through to upstream but is never stored: CallRecord has
   no header fields at all. The server binds to 127.0.0.1 only (see run_proxy.py).

YOUR TASK
Implement the two header functions and the /v1/messages endpoint.
Run:  uv run pytest tests/test_proxy_app.py -v
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from arl.proxy.record import CallRecord, CallRecorder, append_jsonl
from arl.proxy.sse import SSEParser

# Headers that describe a single network hop, never forwarded (RFC 9110, section 7.6.1).
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade",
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
    excluded = HOP_BY_HOP | {"host", "content-length", "accept-encoding"}
    forwarded = {name: value for name, value in headers.items() if name.lower() not in excluded}
    forwarded["accept-encoding"] = "identity"
    return forwarded


def forward_response_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Forward useful response headers, omitting hop-by-hop and body-framing headers."""
    excluded = HOP_BY_HOP | {"content-length", "content-encoding"}
    return {name: value for name, value in headers.items() if name.lower() not in excluded}


def create_app(
    upstream: str = "https://api.anthropic.com",
    records_path: Path | None = None,
    transport: httpx.AsyncBaseTransport | None = None,  # tests pass a fake upstream here
) -> FastAPI:
    client = httpx.AsyncClient(base_url=upstream, transport=transport, timeout=UPSTREAM_TIMEOUT)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield  # the server runs here
        await client.aclose()  # on shutdown: close pooled connections

    app = FastAPI(title="ARL LLM proxy", lifespan=lifespan)
    app.state.records: list[CallRecord] = []

    def keep(record: CallRecord) -> None:
        """Store a finished record in memory (tests read it) and in the JSONL file if set."""
        app.state.records.append(record)
        if records_path is not None:
            try:
                append_jsonl(records_path, record)
            except OSError:
                logger.exception("Could not persist proxy call record")

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True, "upstream": upstream}

    @app.post("/v1/messages")
    async def messages(request: Request):
        t0 = time.perf_counter()
        body = await request.body()
        try:
            parsed = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}

        stream = bool(parsed.get("stream"))
        recorder = CallRecorder(parsed, stream=stream)
        try:
            upstream_request = client.build_request(
                "POST",
                "/v1/messages",
                headers=forward_request_headers(request.headers),
                content=body,
            )
            response = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            recorder.outcome = "upstream_error"
            keep(recorder.finish(
                status=502,
                total_ms=(time.perf_counter() - t0) * 1000,
                error=type(exc).__name__,
            ))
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
            except httpx.HTTPError as exc:
                recorder.outcome = "upstream_error"
                keep(recorder.finish(
                    status=502,
                    total_ms=(time.perf_counter() - t0) * 1000,
                    error=type(exc).__name__,
                ))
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

            keep(recorder.finish(
                status=response.status_code,
                total_ms=(time.perf_counter() - t0) * 1000,
                error=error_type,
            ))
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
                            logger.exception("SSE observation failed; continuing response relay")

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
                    keep(recorder.finish(
                        status=response.status_code,
                        total_ms=(time.perf_counter() - t0) * 1000,
                        error=relay_error,
                    ))

        return _ClosingStreamingResponse(
            relay(),
            status_code=response.status_code,
            headers=forward_response_headers(response.headers),
        )

    return app
