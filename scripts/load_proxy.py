"""M3.5: load-test the proxy. Many streams at once, locally, for free.

    uv run python scripts/load_proxy.py                          # levels 1,10,50,100,200; 200 requests each
    uv run python scripts/load_proxy.py --chunks 50 --chunk-delay-ms 20   # the first runs' heavier stream
    uv run python scripts/load_proxy.py --levels 1,50,100,150,200,300 --requests 600

WHAT RUNS (all on 127.0.0.1; no API key, no cost, nothing leaves the machine)
    fake upstream  :8792   its own process; streams a fake Claude reply: --deltas text deltas in
                           --chunks network chunks, --chunk-delay-ms apart (default 10 x 100 ms ~ 0.9 s,
                           so streams stay open long enough to overlap, like real replies)
    proxy          :8793   its own process; the real ARL proxy, recording to a TEMPORARY SQLite file
    this script            the load generator: for each level N, sends --requests requests with N in
                           flight at a time, first straight to the fake upstream ("direct"), then
                           through the proxy, each to its own /runs/<ulid>/ URL

WHY SEPARATE PROCESSES
Python runs one thread of Python code at a time per process. With all three in one process (as
measure_proxy.py does for one request at a time), they'd compete for that and the numbers would
measure the contention, not the proxy.

WHAT IT REPORTS, per level and path
    ok/n, errors by kind, first byte p50/p95, full stream p50/p95, requests per second, and the
    proxy's added first-byte p50 (proxy minus direct at the same level).
Then the correctness check: every proxied run id must have exactly one row in `calls`, status 200,
with the token count the fake sent (arl.proxy.load.attribution_problems).

IS THE RIG ITSELF THE BOTTLENECK? (first runs, 2026-12-16)
With 50 chunks per stream, the "direct" baseline itself slowed down above ~100 streams (p95 up to
5 s, dropped connections), so "added" stopped measuring the proxy: it even went negative, because the
proxy's 100-connection cap protected the overloaded fake. Fewer, larger chunks (the new default) cut
the work per stream 5x. Each level now prints a SATURATED warning when direct's full-stream p50 is more
than 25% over the stream's own length: at those levels, read "added" as unreliable.

MISSING ROWS, SPLIT BY WHAT THE CLIENT SAW
A request that failed before reaching the proxy (ConnectError) has nothing to record. One whose client
got a full 200 response but has no row is a recording bug. The report says which is which.

KNOWN LIMITS TO WATCH FOR (hypotheses, not results)
- The proxy's httpx client keeps at most 100 connections to the upstream by default; above 100 open
  streams, extra requests wait for a free connection. Expect first-byte times to jump past that.
- SQLite writes run on the proxy's event loop: each blocks it briefly.
- The proxy keeps every call record in memory (app.state.records), so memory grows with the run.
- One process each: no use of a second CPU core by the proxy.
"""

from __future__ import annotations

import argparse
import asyncio
import multiprocessing
import resource
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from arl.ids import new_ulid
from arl.proxy.load import (
    DEFAULT_LEVELS,
    MAX_REQUESTS_PER_LEVEL,
    LevelResult,
    Sample,
    attribution_problems,
    check_local,
    parse_levels,
    summarize_level,
)

FAKE_PORT = 8792
PROXY_PORT = 8793
FAKE_URL = f"http://127.0.0.1:{FAKE_PORT}"
PROXY_URL = f"http://127.0.0.1:{PROXY_PORT}"
HEADERS = {"anthropic-version": "2023-06-01", "x-api-key": "load-test-dummy-key"}
REQUEST = {
    "model": "fake-model",
    "max_tokens": 1024,
    "stream": True,
    "messages": [{"role": "user", "content": "hello"}],
}


# ------------------------------------------------------------------ the two servers (child processes)


def run_fake_upstream(deltas: int, chunks: int, chunk_delay_ms: float) -> None:
    import uvicorn

    from arl.proxy.bench import fake_stream_bytes, split_chunks

    parts = split_chunks(fake_stream_bytes(deltas), chunks)
    app = FastAPI()

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True}

    @app.post("/v1/messages")
    async def messages(request: Request):
        await request.body()

        async def generate():
            for i, part in enumerate(parts):
                if i and chunk_delay_ms > 0:
                    await asyncio.sleep(chunk_delay_ms / 1000)
                yield part

        return StreamingResponse(generate(), media_type="text/event-stream")

    uvicorn.run(app, host="127.0.0.1", port=FAKE_PORT, log_level="warning", backlog=2048)


def run_proxy(db_path: str) -> None:
    import uvicorn

    from arl.proxy.app import create_app

    check_local(FAKE_URL)
    app = create_app(upstream=FAKE_URL, db_path=Path(db_path))
    uvicorn.run(app, host="127.0.0.1", port=PROXY_PORT, log_level="warning", backlog=2048)


def wait_until_up(url: str, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{url}/healthz", timeout=1.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"{url} did not start")


# ------------------------------------------------------------------ the load generator


async def one_request(client: httpx.AsyncClient, url: str) -> Sample:
    started = time.perf_counter()
    first_byte: float | None = None
    try:
        async with client.stream("POST", url, json=REQUEST, headers=HEADERS) as response:
            if response.status_code != 200:
                await response.aread()
                return Sample(False, error=f"HTTP {response.status_code}")
            async for chunk in response.aiter_raw():
                if chunk and first_byte is None:
                    first_byte = (time.perf_counter() - started) * 1000
        if first_byte is None:
            return Sample(False, error="no body")
        return Sample(True, first_byte, (time.perf_counter() - started) * 1000)
    except httpx.HTTPError as exc:
        return Sample(False, error=type(exc).__name__)
    except OSError as exc:  # e.g. "Too many open files"
        return Sample(False, error=f"OSError {exc.errno}")


SATURATION = 1.25  # direct full-stream p50 above stream length x this: the rig, not the proxy, is slow


async def run_level(
    level: int, requests: int, urls: list[str], timeout_s: float
) -> tuple[list[Sample], float]:
    limits = httpx.Limits(max_connections=level, max_keepalive_connections=level)
    gate = asyncio.Semaphore(level)

    async with httpx.AsyncClient(limits=limits, timeout=timeout_s) as client:

        async def bounded(url: str) -> Sample:
            async with gate:
                return await one_request(client, url)

        started = time.perf_counter()
        samples = await asyncio.gather(*(bounded(url) for url in urls[:requests]))
        return list(samples), time.perf_counter() - started


# ------------------------------------------------------------------ main


def raise_file_limit(wanted: int) -> int:
    """macOS starts shells at 256 open files. One stream here holds ~4 sockets across the three
    processes; children inherit this limit. Raise the soft limit as far as the hard limit allows."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    return resource.getrlimit(resource.RLIMIT_NOFILE)[0]


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def print_row(path: str, r: LevelResult, added: float | None) -> None:
    errors = ", ".join(f"{k} x{v}" for k, v in r.errors.items()) or "-"
    print(
        f"{r.concurrency:>6} {path:<7} {r.ok:>5}/{r.n:<5} {fmt(r.ttfb_p50):>9} {fmt(r.ttfb_p95):>9} "
        f"{fmt(r.total_p50):>9} {fmt(r.total_p95):>9} {r.throughput_rps:>8.1f} {fmt(added):>9}  {errors}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Load-test the ARL proxy against a local fake upstream.")
    parser.add_argument("--levels", default=",".join(map(str, DEFAULT_LEVELS)))
    parser.add_argument("--requests", type=int, default=200, help="requests per level and path")
    parser.add_argument("--deltas", type=int, default=50)
    parser.add_argument("--chunks", type=int, default=10)
    parser.add_argument("--chunk-delay-ms", type=float, default=100.0)
    parser.add_argument("--timeout-s", type=float, default=60.0)
    args = parser.parse_args()

    try:
        levels = parse_levels(args.levels)
    except ValueError as exc:
        parser.error(str(exc))
    if not max(levels) <= args.requests <= MAX_REQUESTS_PER_LEVEL:
        parser.error(f"--requests must be between the highest level ({max(levels)}) and {MAX_REQUESTS_PER_LEVEL}")
    if args.deltas < 1 or args.chunks < 1 or args.chunk_delay_ms < 0 or args.timeout_s <= 0:
        parser.error("--deltas/--chunks must be >= 1, --chunk-delay-ms >= 0, --timeout-s > 0")
    check_local(FAKE_URL)
    check_local(PROXY_URL)

    files = raise_file_limit(8 * max(levels) + 256)
    workdir = Path(tempfile.mkdtemp(prefix="arl-load-"))
    db_path = workdir / "load.db"
    ctx = multiprocessing.get_context("spawn")
    children = [
        ctx.Process(target=run_fake_upstream, args=(args.deltas, args.chunks, args.chunk_delay_ms), daemon=True),
        ctx.Process(target=run_proxy, args=(str(db_path),), daemon=True),
    ]
    expected: dict[str, int] = {}
    outcomes: dict[str, Sample] = {}  # proxied run id -> what the client saw
    stream_ms = (args.chunks - 1) * args.chunk_delay_ms
    saturated: list[int] = []
    try:
        for child in children:
            child.start()
        wait_until_up(FAKE_URL)
        wait_until_up(PROXY_URL)

        print(f"levels={levels} requests/level={args.requests} stream={args.deltas} deltas in "
              f"{args.chunks} chunks, {args.chunk_delay_ms:g} ms apart; open-file limit {files}")
        print(f"temporary database: {db_path}\n")
        print(f"{'level':>6} {'path':<7} {'ok/n':>11} {'ttfb p50':>9} {'ttfb p95':>9} "
              f"{'full p50':>9} {'full p95':>9} {'req/s':>8} {'added':>9}  errors")

        # Warm-up, thrown away: first connections, imports, the database file.
        asyncio.run(run_level(1, 5, [f"{FAKE_URL}/v1/messages"] * 5, args.timeout_s))
        warm = [new_ulid() for _ in range(5)]
        asyncio.run(run_level(1, 5, [f"{PROXY_URL}/runs/{r}/v1/messages" for r in warm], args.timeout_s))
        expected.update({r: args.deltas for r in warm})

        for level in levels:
            direct_urls = [f"{FAKE_URL}/v1/messages"] * args.requests
            direct, direct_wall = asyncio.run(run_level(level, args.requests, direct_urls, args.timeout_s))
            run_ids = [new_ulid() for _ in range(args.requests)]
            expected.update({r: args.deltas for r in run_ids})
            proxy_urls = [f"{PROXY_URL}/runs/{r}/v1/messages" for r in run_ids]
            proxied, proxy_wall = asyncio.run(run_level(level, args.requests, proxy_urls, args.timeout_s))
            outcomes.update(zip(run_ids, proxied, strict=True))

            d = summarize_level(level, direct, direct_wall)
            p = summarize_level(level, proxied, proxy_wall)
            added = None if d.ttfb_p50 is None or p.ttfb_p50 is None else p.ttfb_p50 - d.ttfb_p50
            print_row("direct", d, None)
            print_row("proxy", p, added)
            if stream_ms > 0 and d.total_p50 is not None and d.total_p50 > SATURATION * stream_ms:
                saturated.append(level)
                print(f"{'':>6} SATURATED: direct full p50 {d.total_p50:.0f} ms vs a {stream_ms:.0f} ms "
                      "stream; 'added' at this level is not the proxy's")
    finally:
        for child in children:
            child.terminate()
        for child in children:
            child.join(timeout=10)

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT run_id, status, output_tokens FROM calls").fetchall()
    finally:
        conn.close()
    problems = attribution_problems(expected, rows)
    print(f"\ncorrectness: {len(expected)} proxied calls sent, {len(rows)} rows in calls")
    if saturated:
        print(f"  note: the rig was saturated at levels {saturated}")
    if not problems:
        print("  every call recorded exactly once, under its own run, status 200, right token count")
        return 0

    missing = [p.removeprefix("missing: ") for p in problems if p.startswith("missing: ")]
    after_ok = [r for r in missing if outcomes.get(r, Sample(False)).ok]
    after_error = Counter(outcomes[r].error or "unknown" for r in missing if r in outcomes and not outcomes[r].ok)
    other = [p for p in problems if not p.startswith("missing: ")]
    print(f"  {len(problems)} problem(s):")
    if after_error:
        kinds = ", ".join(f"{k} x{v}" for k, v in sorted(after_error.items()))
        print(f"  missing after a client error ({kinds}): the proxy may never have seen these")
    if after_ok:
        print(f"  missing although the client got a full 200 response: {len(after_ok)}  <- recording bug")
    for problem in other[:20]:
        print(f"  {problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
