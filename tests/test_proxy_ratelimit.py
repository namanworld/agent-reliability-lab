"""Spec: the proxy applies the rate limiter before a call reaches the upstream."""

import httpx
import pytest
from fakeredis import FakeAsyncRedis
from test_proxy_app import FakeAnthropic

from arl.ids import new_ulid
from arl.proxy.app import create_app
from arl.proxy.ratelimit import Limit, RateLimiter

REQUEST = {"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def proxy(limits, fake):
    limiter = RateLimiter(FakeAsyncRedis(), limits, clock=lambda: 999_960.0)
    app = create_app(upstream="https://api.test", transport=httpx.MockTransport(fake.handler),
                     rate_limiter=limiter)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test")


@pytest.mark.anyio
async def test_over_the_limit_is_a_429_that_never_reaches_the_upstream():
    fake = FakeAnthropic()
    async with proxy({"search": Limit(2, 60)}, fake) as client:
        headers = {"x-arl-tenant": "search"}
        statuses = [(await client.post(f"/runs/{new_ulid()}/v1/messages", json=REQUEST, headers=headers)).status_code
                    for _ in range(2)]
        refused = await client.post(f"/runs/{new_ulid()}/v1/messages", json=REQUEST, headers=headers)
    assert statuses == [200, 200]
    assert refused.status_code == 429
    assert refused.headers["retry-after"] == "60"
    assert refused.json()["error"]["type"] == "rate_limit_error"  # the same shape Anthropic uses
    assert len(fake.requests) == 2  # the refused call was never sent


@pytest.mark.anyio
async def test_the_team_header_is_not_forwarded_upstream():
    fake = FakeAnthropic()
    async with proxy({"*": Limit(5, 60)}, fake) as client:
        await client.post("/v1/messages", json=REQUEST, headers={"x-arl-tenant": "search"})
    assert "x-arl-tenant" not in fake.requests[0].headers


@pytest.mark.anyio
async def test_no_header_means_the_default_team():
    fake = FakeAnthropic()
    async with proxy({"default": Limit(1, 60)}, fake) as client:
        first = await client.post("/v1/messages", json=REQUEST)
        second = await client.post("/v1/messages", json=REQUEST)
    assert (first.status_code, second.status_code) == (200, 429)


@pytest.mark.anyio
async def test_a_bad_team_name_is_a_400():
    fake = FakeAnthropic()
    async with proxy({"*": Limit(5, 60)}, fake) as client:
        response = await client.post("/v1/messages", json=REQUEST, headers={"x-arl-tenant": "a:b"})
    assert response.status_code == 400 and fake.requests == []


@pytest.mark.anyio
async def test_no_limiter_changes_nothing():
    fake = FakeAnthropic()
    app = create_app(upstream="https://api.test", transport=httpx.MockTransport(fake.handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://p") as client:
        statuses = [(await client.post("/v1/messages", json=REQUEST)).status_code for _ in range(20)]
    assert set(statuses) == {200}
