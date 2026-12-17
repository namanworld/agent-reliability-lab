"""A small per-team rate limiter for the proxy, with its counters in Redis.

WHY REDIS
One proxy process could count in a dict. Two or more (more workers, more machines) must share the
count, or each would allow the full limit and together they'd allow N times too much. Redis is the
shared counter: INCR is atomic, so two proxies counting at the same moment never lose an increment.

THE ALGORITHM: a fixed window (the simplest correct one)
Time is cut into windows of `window_s` seconds. Each team has one counter per window:
    key   "arl:rl:<team>:<window number>"      window number = int(now // window_s)
    INCR  the key; on the window's first request also set it to expire, so old windows clean
          themselves up (EXPIRE window_s * 2: a little longer than the window, never forever)
    allow while the count is <= the limit; past it, answer 429 with retry-after = seconds until the
          next window starts (rounded up, at least 1)
Known weakness, kept on purpose for a first version: a team can send `limit` requests at the end of
one window and `limit` more at the start of the next, so up to 2x the limit in a short burst. A token
bucket (what Anthropic itself uses) fixes that, at the cost of a small Lua script in Redis.

WHAT HAPPENS WHEN REDIS IS DOWN: fail OPEN
If Redis can't be reached, the request is allowed and the decision says so (`degraded=True`). The
limiter protects a shared budget; it must not take the whole proxy down with it. (A proxy that
enforces a hard spending cap might choose fail-closed instead: that's a product decision.)

THE TEAM NAME comes from the `x-arl-tenant` request header ("default" when absent). It becomes part of
a Redis key, so only [A-Za-z0-9_-]{1,64} is accepted; anything else is a 400 from the proxy, never a
key. The header is not forwarded upstream.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from redis import RedisError

TENANT_HEADER = "x-arl-tenant"
DEFAULT_TENANT = "default"
TENANT_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
KEY_PREFIX = "arl:rl"


@dataclass(frozen=True)
class Limit:
    requests: int  # allowed per window
    window_s: int = 60


@dataclass(frozen=True)
class Decision:
    allowed: bool
    limit: int | None = None  # None: no limit applies to this team
    remaining: int | None = None
    retry_after_s: int | None = None  # set only when refused
    degraded: bool = False  # True: Redis was unavailable and the request was let through


def valid_tenant(name: str) -> bool:
    """True only for 1-64 of [A-Za-z0-9_-] (TENANT_NAME, the whole string)."""
    return TENANT_NAME.fullmatch(name) is not None


class RateLimiter:
    """`limits` maps a team name to its Limit; the key "*" is the limit for teams not listed.
    A team with no entry and no "*" is not limited. `redis` is a redis.asyncio client (or a fake)."""

    def __init__(
        self,
        redis: Any,
        limits: dict[str, Limit],
        *,
        clock: Callable[[], float] = time.time,
    ):
        """Check the configuration (ValueError for a team name that isn't valid, except "*", or
        a Limit with requests < 1 or window_s < 1), then keep redis, a copy of limits, clock."""
        for tenant, limit in limits.items():
            if tenant != "*" and not valid_tenant(tenant):
                raise ValueError(f"invalid tenant name: {tenant!r}")
            if limit.requests < 1 or limit.window_s < 1:
                raise ValueError(f"invalid limit for {tenant!r}: {limit}")
        self._redis = redis
        self._limits = dict(limits)
        self._clock = clock

    def limit_for(self, tenant: str) -> Limit | None:
        """The team's Limit, else the "*" Limit, else None (not limited)."""
        if tenant in self._limits:
            return self._limits[tenant]
        return self._limits.get("*")

    async def check(self, tenant: str) -> Decision:
        """Count one request for `tenant` and decide.

        1. A bad team name -> ValueError (it would become part of a Redis key).
        2. No limit for the team -> Decision(allowed=True) (no numbers).
        3. window = int(now // window_s); key = f"{KEY_PREFIX}:{tenant}:{window}".
        4. In ONE Redis transaction (pipeline(transaction=True)): INCR the key, and EXPIRE it for
           window_s * 2 seconds, but only if it has no expiry yet (expire(..., nx=True)).
        5. Any exception from Redis -> fail open: Decision(allowed=True, limit=..., degraded=True).
        6. count <= requests -> allowed, remaining = requests - count.
           Otherwise refused: remaining 0, retry_after_s = seconds until the next window starts,
           rounded UP (math.ceil), at least 1.
        """
        if not valid_tenant(tenant):
            raise ValueError(f"invalid tenant name: {tenant!r}")

        limit = self.limit_for(tenant)
        if limit is None:
            return Decision(allowed=True)

        now = self._clock()
        window = int(now // limit.window_s)
        key = f"{KEY_PREFIX}:{tenant}:{window}"

        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.incr(key)
                pipe.expire(key, limit.window_s * 2, nx=True)
                results = await pipe.execute()
            count = int(results[0])
        except (RedisError, OSError):
            return Decision(allowed=True, limit=limit.requests, degraded=True)

        if count <= limit.requests:
            return Decision(
                allowed=True,
                limit=limit.requests,
                remaining=limit.requests - count,
            )

        next_window_start = (window + 1) * limit.window_s
        retry_after_s = max(1, math.ceil(next_window_start - now))
        return Decision(
            allowed=False,
            limit=limit.requests,
            remaining=0,
            retry_after_s=retry_after_s,
        )

# --- Configuration: turning --rate-limit flags into `limits` (Phase 4) --------------------------
# Format: TEAM=REQUESTS[/WINDOW_S], e.g. "acme=60/60", "acme=60" (window 60 s), "*=600/60".
# Spec: tests/test_ratelimit_config.py.

DIGITS = re.compile(r"[0-9]+")  # plain ASCII digits only; int() alone accepts " 5", "+5", "1_000", "٥"
MAX_REQUESTS = 1_000_000
MAX_WINDOW_S = 86_400  # one day


def _parse_bound_int(text: str, upper: int, label: str, spec: str) -> int:
    if DIGITS.fullmatch(text) is None:
        raise ValueError(f"invalid {label} in {spec!r}: {text!r}")
    value = int(text)
    if not 1 <= value <= upper:
        raise ValueError(f"{label} out of range 1..{upper} in {spec!r}: {value}")
    return value


def parse_rate_limit(spec: str) -> tuple[str, Limit]:
    """Parse one flag, e.g. "acme=60/60" -> ("acme", Limit(60, 60)). ValueError for anything else,
    and every message includes `spec` (repr) so the user sees which flag was wrong."""
    team, sep, rest = spec.partition("=")
    if not sep:
        raise ValueError(f"invalid rate limit {spec!r}: expected TEAM=REQUESTS[/WINDOW_S]")
    if team != "*" and not valid_tenant(team):
        raise ValueError(f"invalid team name in {spec!r}: {team!r}")

    req_text, slash, win_text = rest.partition("/")
    requests = _parse_bound_int(req_text, MAX_REQUESTS, "requests", spec)
    window_s = _parse_bound_int(win_text, MAX_WINDOW_S, "window_s", spec) if slash else 60
    return team, Limit(requests, window_s)


def parse_rate_limits(specs: list[str]) -> dict[str, Limit]:
    """Many flags -> the dict RateLimiter takes. [] -> {}."""
    limits: dict[str, Limit] = {}
    for spec in specs:
        team, limit = parse_rate_limit(spec)
        if team in limits:
            raise ValueError(f"duplicate rate limit for team {team!r}")
        limits[team] = limit
    return limits
