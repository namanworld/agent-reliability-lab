"""Step 5 helpers: small pure functions for measuring the proxy's own overhead.

WHY A SEPARATE MODULE
The measurement script (scripts/measure_proxy.py) starts servers and makes network calls,
which is hard to unit-test. The parts that decide whether the numbers are RIGHT (how the
fake stream is built, the order of runs, the statistics) are pure functions, so they live
here and have tests. Rule of thumb: keep I/O thin, keep logic testable.

THE EXPERIMENT (read this before implementing)
We want "how many ms does the proxy add?" Real API calls vary by +/-100-200 ms, so the
proxy's few ms would be invisible. Instead we remove the real network:

    client ──────────────────────────► fake upstream (localhost, streams instantly)   "direct"
    client ──► proxy (localhost) ────► fake upstream                                  "proxy"

The difference between the two paths is only what the proxy adds: one extra localhost hop,
reading and parsing the request JSON, and SSE parsing after each yield.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence

from arl.metrics import percentile


def fake_stream_bytes(n_deltas: int) -> bytes:
    if n_deltas < 1:
        raise ValueError("n_deltas must be at least 1")

    events: list[tuple[str, dict]] = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_fake",
                    "type": "message",
                    "role": "assistant",
                    "model": "fake-model",
                    "content": [],
                    "usage": {
                        "input_tokens": 10,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 1,
                    },
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
    ]

    for i in range(n_deltas):
        events.append(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": f"tok{i} "},
                },
            )
        )

    events.extend(
        [
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": n_deltas},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )

    text = "".join(
        f"event: {event}\ndata: {json.dumps(data)}\n\n"
        for event, data in events
    )
    return text.encode("utf-8")


def split_chunks(data: bytes, n: int) -> list[bytes]:
    if n < 1:
        raise ValueError("n must be at least 1")

    count = min(n, len(data))
    if count == 0:
        return []

    base_size, remainder = divmod(len(data), count)
    chunks = []
    offset = 0

    for i in range(count):
        size = base_size + int(i < remainder)
        chunks.append(data[offset : offset + size])
        offset += size

    return chunks


def run_order(n_pairs: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    order = []

    for _ in range(n_pairs):
        pair = ["direct", "proxy"]
        rng.shuffle(pair)
        order.extend(pair)

    return order


def summarize(
    direct_ms: Sequence[float],
    proxy_ms: Sequence[float],
) -> dict[str, int | float]:
    if len(direct_ms) != len(proxy_ms) or not direct_ms:
        raise ValueError("direct_ms and proxy_ms must have the same non-zero length")

    overheads = [
        proxy - direct
        for direct, proxy in zip(direct_ms, proxy_ms, strict=True)
    ]

    return {
        "n": len(direct_ms),
        "direct_p50": percentile(direct_ms, 50),
        "proxy_p50": percentile(proxy_ms, 50),
        "direct_p95": percentile(direct_ms, 95),
        "proxy_p95": percentile(proxy_ms, 95),
        "overhead_p50": percentile(overheads, 50),
    }