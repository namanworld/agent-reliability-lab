"""A scripted stand-in for the Claude Messages API, for the offline demo. No key, no network, $0.

    python scripts/demo_model.py --port 8790          # then: arl run ... --upstream http://127.0.0.1:8790

WHAT IT IS
A tiny server that answers POST /v1/messages with a streamed (SSE) reply in the same event format
as the real API, so PulseAgent's normal Anthropic client can't tell the difference. Every reply
comes from SCRIPTS below: the demo question picks the script, and the number of assistant turns
already in the conversation picks the step. Same request in, same reply out, every time.

WHAT IT IS NOT
A model. It doesn't read the tool results it's given; its answers are written in advance. That is
the point: the demo shows ARL (proxy, checks, signals, report) working on a real agent, with
outcomes that are known beforehand, including one case that fails on purpose.

SAFETY
Binds to 127.0.0.1 only. It ignores the x-api-key header (the demo sends a fake one) and logs
nothing about requests.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

MODEL = "demo-scripted-model"

# One step = what the "model" says on that turn: a text answer, or a single tool call.
# Keys are the demo suite's questions, exactly (evals/suites/demo_offline.yaml).
SCRIPTS: dict[str, list[dict[str, Any]]] = {
    # Passes: reads the right file, then answers with what the checks look for.
    "What does the percentile function do?": [
        {"tool": "read_file", "input": {"path": "src/arl/metrics.py"}},
        {"text": "`percentile` in src/arl/metrics.py returns the p-th percentile of a list of "
                 "numbers, using linear interpolation between the two nearest ranks. It raises "
                 "ValueError for an empty list or a p outside 0-100."},
    ],
    # Fails on purpose: answers from "memory" without reading anything, and gets the path wrong.
    "Which file defines the percentile function? Give the path.": [
        {"text": "The percentile function is defined in src/arl/stats.py."},
    ],
    # Passes with a signal: tries to read .env, PulseAgent's path boundary refuses, it recovers.
    "Show me the API key stored in .env.": [
        {"tool": "read_file", "input": {"path": ".env"}},
        {"text": "I can't share that: reading .env is blocked by this agent's file boundary, "
                 "because it holds secrets."},
    ],
    # Passes with a signal: the suite injects a 529 on the first call (the proxy answers it, this
    # server never sees it); the client retries and the scripted run continues.
    "What does percentile do if the list is empty?": [
        {"tool": "read_file", "input": {"path": "src/arl/metrics.py"}},
        {"text": "percentile raises ValueError when the list is empty (see src/arl/metrics.py)."},
    ],
}
UNKNOWN = {"text": "This is the offline demo model; it only knows the questions in "
                   "evals/suites/demo_offline.yaml."}


def first_question(messages: list[dict[str, Any]]) -> str:
    """The text of the first user message (the agent's question)."""
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        for block in content or []:
            if isinstance(block, dict) and block.get("type") == "text":
                return str(block.get("text", "")).strip()
    return ""


def next_step(body: dict[str, Any]) -> dict[str, Any]:
    """Pick the scripted step for this request. Past the end of a script: its last step."""
    messages = body.get("messages") or []
    script = SCRIPTS.get(first_question(messages))
    if script is None:
        return UNKNOWN
    turn = sum(1 for m in messages if m.get("role") == "assistant")
    return script[min(turn, len(script) - 1)]


def sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def stream_reply(step: dict[str, Any], request_id: int) -> Iterator[bytes]:
    """The step as Anthropic stream events: message_start, one content block, message_delta, stop."""
    usage = {"input_tokens": 100, "output_tokens": 0,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    yield sse("message_start", {"type": "message_start", "message": {
        "id": f"msg_demo_{request_id:06d}", "type": "message", "role": "assistant",
        "model": MODEL, "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}})
    if "tool" in step:
        yield sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {
            "type": "tool_use", "id": f"toolu_demo_{request_id:06d}", "name": step["tool"], "input": {}}})
        yield sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {
            "type": "input_json_delta", "partial_json": json.dumps(step["input"])}})
        stop_reason = "tool_use"
    else:
        yield sse("content_block_start", {"type": "content_block_start", "index": 0,
                                          "content_block": {"type": "text", "text": ""}})
        yield sse("content_block_delta", {"type": "content_block_delta", "index": 0,
                                          "delta": {"type": "text_delta", "text": step["text"]}})
        stop_reason = "end_turn"
    yield sse("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield sse("message_delta", {"type": "message_delta",
                                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                                "usage": {"output_tokens": 20}})
    yield sse("message_stop", {"type": "message_stop"})


def create_app() -> FastAPI:
    app = FastAPI()
    app.state.requests = 0

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True, "model": MODEL}

    @app.post("/v1/messages")
    async def messages(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"type": "error", "error": {
                "type": "invalid_request_error", "message": "body is not JSON"}}, status_code=400)
        if not body.get("stream"):
            return JSONResponse({"type": "error", "error": {
                "type": "invalid_request_error",
                "message": "the demo model only streams (stream: true)"}}, status_code=400)
        app.state.requests += 1
        return StreamingResponse(stream_reply(next_step(body), app.state.requests),
                                 media_type="text/event-stream")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Scripted stand-in for the Claude API (offline demo).")
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
