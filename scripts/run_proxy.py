"""Step 4: run the ARL LLM proxy for real.

    uv run python scripts/run_proxy.py                       # 127.0.0.1:8787 -> api.anthropic.com
    uv run python scripts/run_proxy.py --records traces/calls.jsonl

Then, in another terminal, point PulseAgent at it with no code change:

    ANTHROPIC_BASE_URL=http://127.0.0.1:8787 uv run python scripts/ask.py "What does percentile do?"
    tail -n 3 traces/calls.jsonl

Keep 127.0.0.1 as the default. The proxy forwards each client’s x-api-key and does not hold your key, so exposing it does not directly spend your quota in the current design. However, devices on your network could relay their own calls through it, add traffic to your records, and access /healthz. A future server-side key would also make exposure a quota risk.
Why log_level="warning": uvicorn's access log is fine, but get used to checking that
nothing you log could contain a key or a prompt you don't want on disk.
Remote HTTP upstreams are rejected because the client's x-api-key would be sent
unencrypted. HTTP is allowed for localhost and loopback IPs, such as a local test server.

Per-team rate limits (optional; counters live in Redis, see src/arl/proxy/ratelimit.py):

    uv run python scripts/run_proxy.py --rate-limit acme=60/60 --rate-limit '*=600/60'

The Redis address comes from --redis-url, else $ARL_REDIS_URL, else redis://127.0.0.1:6379/0.
Prefer the environment variable when the URL has a password: command-line arguments are visible
to every user on the machine (`ps`). The URL is printed with any password hidden.
With no --rate-limit flag, Redis is never contacted.
"""


import argparse
import os
import sys
from pathlib import Path

import uvicorn
from redis.asyncio import Redis

from arl.proxy.app import create_app
from arl.proxy.ratelimit import RateLimiter, parse_rate_limits
from arl.proxy.tools import key_id, load_or_create_key
from arl.proxy.upstream import check_upstream, is_loopback_host


def warn_if_non_loopback(host: str) -> None:
    if not is_loopback_host(host):
        print(
            f"WARNING: proxy is binding to non-loopback host {host!r}; "
            "other devices may be able to reach it.",
            file=sys.stderr,
        )


DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"


def redact_url(url: str) -> str:
    """The URL with any user:password@ part replaced, for printing."""
    scheme, sep, rest = url.partition("://")
    if "@" not in rest:
        return url
    return f"{scheme}{sep}***@{rest.rsplit('@', 1)[1]}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ARL LLM proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--upstream", default="https://api.anthropic.com")
    parser.add_argument(
        "--records",
        type=Path,
        default=Path("traces/proxy_calls.jsonl"),
    )
    parser.add_argument("--db", type=Path, default=Path("traces/arl.db"))
    parser.add_argument(
        "--hmac-key-file",
        type=Path,
        default=Path("~/.config/arl/hmac.key"),
    )
    parser.add_argument(
        "--capture-tool-content",
        action="store_true",
    )
    parser.add_argument(
        "--rate-limit",
        action="append",
        default=[],
        metavar="TEAM=REQUESTS[/WINDOW_S]",
        help="per-team limit, repeatable; TEAM '*' = every team not listed (window default 60 s)",
    )
    parser.add_argument(
        "--redis-url",
        default=os.environ.get("ARL_REDIS_URL", DEFAULT_REDIS_URL),
        help="Redis for the rate-limit counters (default: $ARL_REDIS_URL or %(default)s)",
    )
    args = parser.parse_args()

    try:
        check_upstream(args.upstream)
    except ValueError as exc:
        parser.error(str(exc))

    warn_if_non_loopback(args.host)

    try:
        hmac_key = load_or_create_key(args.hmac_key_file.expanduser())
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot load HMAC key: {exc}")

    print(f"HMAC key id: {key_id(hmac_key)}")

    try:
        limits = parse_rate_limits(args.rate_limit)
    except ValueError as exc:
        parser.error(str(exc))

    rate_limiter = None
    if limits:
        # from_url doesn't connect yet; the first request does. If Redis is down then, the
        # limiter fails open (requests allowed, a warning logged), so start-up never blocks on it.
        rate_limiter = RateLimiter(Redis.from_url(args.redis_url), limits)
        shown = ", ".join(f"{t}={lim.requests}/{lim.window_s}s" for t, lim in limits.items())
        print(f"Rate limits: {shown} (Redis at {redact_url(args.redis_url)})")

    app = create_app(
        upstream=args.upstream,
        records_path=args.records,
        db_path=args.db,
        hmac_key=hmac_key,
        capture_tool_content=args.capture_tool_content,
        rate_limiter=rate_limiter,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
