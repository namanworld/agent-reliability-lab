"""Spec: a per-team fixed-window rate limiter with its counters in Redis (src/arl/proxy/ratelimit.py).

Redis is faked with `fakeredis` (a real Redis server isn't needed for the tests), and time with a
clock you control, so "a new window starts" is a line of code, not a sleep.
"""

import pytest
from fakeredis import FakeAsyncRedis

from arl.proxy.ratelimit import KEY_PREFIX, Decision, Limit, RateLimiter, valid_tenant


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Clock:
    def __init__(self, now=999_960.0):  # a multiple of 60: a window starts exactly here
        self.now = now

    def __call__(self):
        return self.now


def limiter(limits, clock=None, redis=None):
    return RateLimiter(redis or FakeAsyncRedis(), limits, clock=clock or Clock())


@pytest.mark.anyio
async def test_allows_up_to_the_limit_then_refuses():
    rl = limiter({"search": Limit(3, 60)})
    decisions = [await rl.check("search") for _ in range(4)]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert [d.remaining for d in decisions] == [2, 1, 0, 0]
    assert decisions[0] == Decision(allowed=True, limit=3, remaining=2)


@pytest.mark.anyio
async def test_retry_after_is_the_time_to_the_next_window_rounded_up():
    clock = Clock(999_960.0 + 44.2)  # 15.8 s left in this 60 s window
    rl = limiter({"search": Limit(1, 60)}, clock)
    await rl.check("search")
    refused = await rl.check("search")
    assert (refused.allowed, refused.retry_after_s, refused.remaining) == (False, 16, 0)


@pytest.mark.anyio
async def test_retry_after_is_at_least_one_second():
    clock = Clock(999_960.0 + 59.9999)
    rl = limiter({"t": Limit(1, 60)}, clock)
    await rl.check("t")
    assert (await rl.check("t")).retry_after_s == 1


@pytest.mark.anyio
async def test_a_new_window_starts_fresh():
    clock = Clock()
    rl = limiter({"t": Limit(2, 60)}, clock)
    assert [(await rl.check("t")).allowed for _ in range(3)] == [True, True, False]
    clock.now += 60
    assert (await rl.check("t")).allowed


@pytest.mark.anyio
async def test_teams_are_counted_separately():
    rl = limiter({"a": Limit(1, 60), "b": Limit(1, 60)})
    assert (await rl.check("a")).allowed and (await rl.check("b")).allowed
    assert not (await rl.check("a")).allowed


@pytest.mark.anyio
async def test_star_is_the_default_and_unlisted_teams_are_unlimited_without_it():
    rl = limiter({"*": Limit(1, 60)})
    assert (await rl.check("anyone")).allowed and not (await rl.check("anyone")).allowed
    free = limiter({"a": Limit(1, 60)})
    assert all([(await free.check("other")).allowed for _ in range(10)])
    assert (await free.check("other")) == Decision(allowed=True)  # no limit: no numbers either


@pytest.mark.anyio
async def test_two_limiters_sharing_one_redis_share_the_count():
    # Two proxy processes, one Redis: together they must not allow more than the limit.
    redis, clock = FakeAsyncRedis(), Clock()
    first = limiter({"t": Limit(3, 60)}, clock, redis)
    second = limiter({"t": Limit(3, 60)}, clock, redis)
    results = [(await first.check("t")).allowed, (await second.check("t")).allowed,
               (await first.check("t")).allowed, (await second.check("t")).allowed]
    assert results == [True, True, True, False]


@pytest.mark.anyio
async def test_keys_expire_so_old_windows_clean_themselves_up():
    redis, clock = FakeAsyncRedis(), Clock()
    rl = limiter({"t": Limit(5, 60)}, clock, redis)
    await rl.check("t")
    await rl.check("t")
    key = f"{KEY_PREFIX}:t:{int(clock.now // 60)}"
    assert await redis.get(key) == b"2"
    assert 60 < await redis.ttl(key) <= 120  # set once (on the first request), about 2 windows


class BrokenRedis:
    def pipeline(self, transaction=True):
        raise ConnectionError("redis is down")


@pytest.mark.anyio
async def test_redis_down_fails_open_and_says_so():
    rl = RateLimiter(BrokenRedis(), {"t": Limit(1, 60)}, clock=Clock())
    d = await rl.check("t")
    assert (d.allowed, d.degraded) == (True, True)


@pytest.mark.parametrize("name, ok", [("search", True), ("team_2-b", True), ("a" * 64, True),
                                      ("", False), ("a" * 65, False), ("a:b", False),
                                      ("x*", False), ("a b", False), ("ü", False)])
def test_team_names_that_can_become_redis_keys(name, ok):
    assert valid_tenant(name) is ok


@pytest.mark.anyio
async def test_a_bad_team_name_never_reaches_redis():
    with pytest.raises(ValueError):
        await limiter({"*": Limit(1, 60)}).check("a:b:*")


@pytest.mark.parametrize("limits", [{"bad name": Limit(1, 60)}, {"t": Limit(0, 60)}, {"t": Limit(1, 0)}])
def test_bad_configuration_is_refused(limits):
    with pytest.raises(ValueError):
        limiter(limits)
