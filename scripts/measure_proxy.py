"""Step 5: measure how much latency the proxy itself adds.

    uv run python scripts/measure_proxy.py                     # 200 pairs, 1 chunk
    uv run python scripts/measure_proxy.py --chunks 200        # stream split into 200 chunks
    uv run python scripts/measure_proxy.py --pairs 500 --deltas 400 --chunks 400

WHAT RUNS (all on 127.0.0.1, no API key, no cost)
    fake upstream  :8790   streams fake_stream_bytes(--deltas) split into --chunks pieces
    proxy          :8791   create_app(upstream="http://127.0.0.1:8790", records_path=None)
    this script            one httpx.Client, times each request to :8790 ("direct") and
                           :8791 ("proxy") in the order run_order() gives

WHAT IT MEASURES, per request
    first_byte_ms  time until the first body byte arrives (the proxy's effect on TTFT)
    total_ms       time until the whole body has arrived (the effect on the full stream,
                   which is where per-chunk SSE parsing would show)

DESIGN DECISIONS (the "why" you should be able to defend)
- Warm-up: the first --warmup pairs are run and thrown away. They include one-time costs:
  opening TCP connections (client->proxy, proxy->fake), Python importing and caching code
  paths. Those are real, but they are a cold-start cost, not the per-call overhead.
- One httpx.Client reused for every request: keep-alive connections, like the SDK.
- 200 pairs by default: enough for a stable median and a rough P95. Not enough for P99
  (needs ~500+ samples), so we don't report it.
- By default, nothing is recorded. `--records` and `--db` opt into JSONL and SQLite writes;
  run them separately when measuring the extra cost of persistence.
"""

from __future__ import annotations

import argparse
import asyncio
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from arl.proxy.app import create_app
from arl.proxy.bench import fake_stream_bytes, run_order, split_chunks, summarize

FAKE_PORT = 8790
PROXY_PORT = 8791
REQUEST = {
    "model": "fake-model",
    "max_tokens": 1024,
    "stream": True,
    "messages": [{"role": "user", "content": "hello"}],
}


def serve_in_thread(app, port: int) -> uvicorn.Server:
    """Start a uvicorn server for `app` on 127.0.0.1:port in a background thread.

    Given to you (boilerplate, not the learning target). uvicorn.run() blocks forever, so we
    build a Server object and run it in a daemon thread; the thread dies with the script.
    `server.started` turns True once the socket is listening, so we wait for it.
    """
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError(f"server on port {port} did not start")
        time.sleep(0.01)
    return server


def fake_upstream_app(chunks: list[bytes], chunk_delay_ms: float) -> FastAPI:
    app = FastAPI()

    @app.post("/v1/messages")
    async def messages(request: Request):
        await request.body()

        async def generate():
            for i, chunk in enumerate(chunks):
                if i > 0 and chunk_delay_ms > 0:
                    await asyncio.sleep(chunk_delay_ms / 1000)
                yield chunk

        return StreamingResponse(generate(), media_type="text/event-stream")

    return app


def time_one(client: httpx.Client, url: str) -> tuple[float, float]:
    headers = {
        "anthropic-version": "2023-06-01",
        "x-api-key": "benchmark-dummy-key",
    }
    t0 = time.perf_counter()
    first_byte_ms: float | None = None

    with client.stream("POST", url, json=REQUEST, headers=headers) as response:
        if response.status_code != 200:
            raise RuntimeError(
                f"Benchmark request returned HTTP {response.status_code}"
            )

        for chunk in response.iter_raw():
            if chunk and first_byte_ms is None:
                first_byte_ms = (time.perf_counter() - t0) * 1000

        total_ms = (time.perf_counter() - t0) * 1000

    if first_byte_ms is None:
        raise RuntimeError("Benchmark response had no body bytes")

    return first_byte_ms, total_ms


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure the ARL proxy's own overhead."
    )
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--deltas", type=int, default=200, help="text deltas in the fake stream"
    )
    parser.add_argument(
        "--chunks", type=int, default=1, help="network chunks to split it into"
    )
    parser.add_argument("--chunk-delay-ms", type=float, default=0.0)
    parser.add_argument(
        "--records", type=Path, default=None, help="let the proxy write JSONL too"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--db",
        type=Path,
        nargs="?",
        const=Path("traces/arl.db"),
        default=None,
        help="also persist call records to SQLite (default path if specified without one)",
    )
    args = parser.parse_args()

    if args.pairs < 1:
        parser.error("--pairs must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.deltas < 1:
        parser.error("--deltas must be at least 1")
    if args.chunks < 1:
        parser.error("--chunks must be at least 1")
    if args.chunk_delay_ms < 0:
        parser.error("--chunk-delay-ms cannot be negative")

    chunks = split_chunks(fake_stream_bytes(args.deltas), args.chunks)
    servers: list[uvicorn.Server] = []

    try:
        fake_server = serve_in_thread(
            fake_upstream_app(chunks, args.chunk_delay_ms),
            FAKE_PORT,
        )
        servers.append(fake_server)

        proxy_app = create_app(
            upstream=f"http://127.0.0.1:{FAKE_PORT}",
            records_path=args.records,
            db_path=args.db,
        )
        proxy_server = serve_in_thread(proxy_app, PROXY_PORT)
        servers.append(proxy_server)

        direct_url = f"http://127.0.0.1:{FAKE_PORT}/v1/messages"
        proxy_url = f"http://127.0.0.1:{PROXY_PORT}/v1/messages"
        urls = {"direct": direct_url, "proxy": proxy_url}

        with httpx.Client(timeout=30.0) as client:
            for label in run_order(args.warmup, args.seed):
                time_one(client, urls[label])

            measurements = {
                "first_byte_ms": {"direct": [], "proxy": []},
                "total_ms": {"direct": [], "proxy": []},
            }

            for label in run_order(args.pairs, args.seed):
                first_byte_ms, total_ms = time_one(client, urls[label])
                measurements["first_byte_ms"][label].append(first_byte_ms)
                measurements["total_ms"][label].append(total_ms)

        print(
            f"pairs={args.pairs} warmup={args.warmup} deltas={args.deltas} "
            f"chunks={args.chunks} chunk_delay_ms={args.chunk_delay_ms}"
        )
        print(
            f"{'metric':<15}{'direct p50':>12}{'direct p95':>12}"
            f"{'proxy p50':>12}{'proxy p95':>12}{'overhead p50':>14}"
        )

        for metric, samples in measurements.items():
            summary = summarize(samples["direct"], samples["proxy"])
            print(
                f"{metric:<15}"
                f"{summary['direct_p50']:12.2f}"
                f"{summary['direct_p95']:12.2f}"
                f"{summary['proxy_p50']:12.2f}"
                f"{summary['proxy_p95']:12.2f}"
                f"{summary['overhead_p50']:14.2f}"
            )
    finally:
        for server in reversed(servers):
            server.should_exit = True


if __name__ == "__main__":
    main()
