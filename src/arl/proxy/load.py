"""M3.5: how many calls can the proxy carry at once, and does it still record every one correctly?

WHY
Every ARL number so far came from one request at a time (measure_proxy.py: ~1.2 ms added to the
first byte). Agents run calls in parallel, and so would anyone running repeats side by side. Two
questions:
    speed        how much does the proxy add at 1, 10, 50, 100, 200 open streams?
    correctness  does every call still land in SQLite exactly once, under the right run, with the
                 right token count? A fast proxy that loses or mixes up rows is worse than a slow one.

SAFETY (cheap means free: nothing here may reach a real API)
- The upstream is a FAKE streaming server on this machine. check_local() refuses any other URL, so
  no key is used, nothing is billed and no rate limit is touched.
- Hard caps on concurrency (MAX_CONCURRENCY) and requests per level (MAX_REQUESTS_PER_LEVEL).
- The script writes to a temporary database, never traces/arl.db.

THE EXPERIMENT (scripts/load_proxy.py does the I/O; this module holds the logic, so it has tests)

    load generator ── N streams at once ──► proxy (:8793) ──► fake upstream (:8792, paced chunks)
                   ── N streams at once ──────────────────────► fake upstream            "direct"

At each level, the same N-at-once load runs against the fake upstream directly and through the proxy.
The difference is what the proxy adds UNDER LOAD. Each proxied request goes to its own /runs/<ulid>/
URL, so afterwards every run id must have exactly one row in `calls` (attribution_problems).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from arl.metrics import percentile

MAX_CONCURRENCY = 500
MAX_REQUESTS_PER_LEVEL = 5000
DEFAULT_LEVELS = (1, 10, 50, 100, 200)
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


@dataclass(frozen=True)
class Sample:
    """One request's outcome. Timings are None when the request failed."""

    ok: bool
    first_byte_ms: float | None = None
    total_ms: float | None = None
    error: str | None = None  # a short kind, e.g. "HTTP 502", "ReadTimeout", "no body"


@dataclass(frozen=True)
class LevelResult:
    concurrency: int
    n: int  # requests sent
    ok: int  # requests that finished with a full body
    errors: dict[str, int]  # error kind -> count
    ttfb_p50: float | None
    ttfb_p95: float | None
    total_p50: float | None
    total_p95: float | None
    throughput_rps: float  # ok requests per second of wall time


def parse_levels(text: str) -> tuple[int, ...]:
    """ "1,10,50" -> (1, 10, 50). Positive whole numbers, strictly increasing, each at most
    MAX_CONCURRENCY. Anything else raises ValueError whose message contains, by problem:
    an empty part ("", "1,,5") -> "comma"; not an int ("a", "1.5") -> "whole";
    below 1 -> "at least 1"; above the cap -> "at most 500"; not increasing -> "increasing"."""
    levels: list[int] = []
    for raw in text.split(","):
        part = raw.strip()
        if not part:
            raise ValueError("levels must be comma-separated integers with no empty parts")
        try:
            value = int(part)
        except ValueError:
            raise ValueError(f"level {part!r} must be a whole number") from None
        if value < 1:
            raise ValueError(f"level {value} must be at least 1")
        if value > MAX_CONCURRENCY:
            raise ValueError(f"level {value} must be at most {MAX_CONCURRENCY}")
        if levels and value <= levels[-1]:
            raise ValueError(f"levels must be strictly increasing (got {value} after {levels[-1]})")
        levels.append(value)
    return tuple(levels)


def check_local(url: str) -> None:
    """Refuse anything but plain http to this machine: the load test must never reach a real API.
    Raise ValueError("load tests only run against this machine (http://127.0.0.1), not <url>")
    unless the scheme is exactly "http" and the HOST (not just the start of the string) is one of
    LOCAL_HOSTS. urllib.parse.urlsplit(url).hostname gives the host; "http://127.0.0.1.evil.com"
    must be refused."""
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname not in LOCAL_HOSTS:
        raise ValueError(f"load tests only run against this machine (http://127.0.0.1), not {url}")


def summarize_level(concurrency: int, samples: Sequence[Sample], wall_s: float) -> LevelResult:
    """Percentiles over the OK samples only (a failed request has no meaningful timing); errors
    counted by kind (a missing kind counts as "unknown"), as a dict sorted by kind; throughput =
    ok requests / wall time. No OK samples -> percentiles None. wall_s <= 0 -> ValueError.
    Use arl.metrics.percentile, the same one every other ARL number uses."""
    if wall_s <= 0:
        raise ValueError(f"wall_s must be positive, got {wall_s}")

    ok_samples = [s for s in samples if s.ok]
    ttfbs = [s.first_byte_ms for s in ok_samples if s.first_byte_ms is not None]
    totals = [s.total_ms for s in ok_samples if s.total_ms is not None]

    error_counts = Counter((s.error or "unknown") for s in samples if not s.ok)
    errors = dict(sorted(error_counts.items()))

    return LevelResult(
        concurrency=concurrency,
        n=len(samples),
        ok=len(ok_samples),
        errors=errors,
        ttfb_p50=percentile(ttfbs, 50) if ttfbs else None,
        ttfb_p95=percentile(ttfbs, 95) if ttfbs else None,
        total_p50=percentile(totals, 50) if totals else None,
        total_p95=percentile(totals, 95) if totals else None,
        throughput_rps=len(ok_samples) / wall_s,
    )


def attribution_problems(
    expected: dict[str, int],
    rows: Sequence[tuple[str | None, int, int | None]],
) -> list[str]:
    """Compare what was sent with what SQLite recorded.

    expected  run_id -> output tokens the fake upstream reported for that run's one call
    rows      (run_id, http_status, output_tokens) for every row in `calls`

    One problem string per issue, sorted:
        "missing: <run_id>"                      sent, but no row
        "duplicate: <run_id> (<k> rows)"         more than one row
        "unexpected: <run_id>"                   a row for a run we never sent (None too)
        "status: <run_id> <status>"              a row whose status isn't 200
        "tokens: <run_id> <got> != <want>"       a row with the wrong output token count
    An empty list means every call landed exactly once, under the right run, intact."""
    problems: list[str] = []
    by_run: dict[str, list[tuple[int, int | None]]] = defaultdict(list)

    for run_id, status, output_tokens in rows:
        if run_id is None or run_id not in expected:
            problems.append(f"unexpected: {run_id}")
        else:
            by_run[run_id].append((status, output_tokens))

    for run_id, want_tokens in expected.items():
        run_rows = by_run.get(run_id, [])
        if not run_rows:
            problems.append(f"missing: {run_id}")
            continue
        if len(run_rows) > 1:
            problems.append(f"duplicate: {run_id} ({len(run_rows)} rows)")
        for status, got_tokens in run_rows:
            if status != 200:
                problems.append(f"status: {run_id} {status}")
            if got_tokens != want_tokens:
                problems.append(f"tokens: {run_id} {got_tokens} != {want_tokens}")

    return sorted(problems)
