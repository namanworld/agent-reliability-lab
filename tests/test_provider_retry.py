"""PulseAgent survives model API failures (M3.1: break, fix, measure).

WHAT faults_pulse.yaml FOUND (2026-12-05, 3/6): everything that worked was the Anthropic SDK working. The SDK
retries errors that happen BEFORE a stream starts (429/529, 2 retries by default) and nothing retries errors
DURING a stream. PulseAgent crashed on stream-error, cut-stream and overload-3x.

WHAT THE SDK ACTUALLY RAISES (anthropic 2.12.0, probed through ARL's proxy with each fault injected)
    stream_error  anthropic.APIStatusError, status_code 200 (!), body {"error": {"type": "overloaded_error"}}
    cut_stream    httpx2.RemoteProtocolError: the SDK's own HTTP library, NOT httpx, and not wrapped
    529 x3        anthropic.OverloadedError after 3 calls (its 2 retries)
    400           anthropic.BadRequestError after 1 call (not retried: correct)
So: classify by the error TYPE in the body, not the class or status; and catch httpx2's transport errors.

THE FIX: retry each kind of failure in exactly ONE layer
- Before the stream starts: the SDK's layer. Raise its limit: Anthropic(max_retries=SDK_MAX_RETRIES = 4).
  Don't wrap these in a second loop: 3 attempts x 3 SDK tries = 9 calls to an API that said it's overloaded.
- During the stream: _timed_stream wraps any exception raised while iterating in MidStreamError (the SDK error
  as __cause__). complete() retries the SAME request up to STREAM_RETRIES = 2 more times, waiting
  STREAM_BACKOFF_S * 2**attempt (1 s, then 2 s), but only if is_retryable_mid_stream(cause): a transport error
  (httpx2/httpx TransportError, anthropic.APIConnectionError), or an APIStatusError whose body error type is
  overloaded_error / api_error / rate_limit_error. Never invalid_request_error; never a bug in our own parsing.
- Out of retries, or not retryable: raise the ORIGINAL SDK error (not MidStreamError), so callers see what
  the SDK said.
- Safe to resend: complete() reads the whole stream before returning, so the agent never saw the broken half.
  The API can't resume a stream anyway. record_to only ever holds a complete, successful attempt.
- AnthropicProvider(model, record_to=None, *, client=None, sleep=time.sleep): client and sleep are injectable
  for tests; the default client is Anthropic(max_retries=SDK_MAX_RETRIES).
"""

import json
import sys

import anthropic
import anyio
import httpx
import httpx2
import pytest
from proxy_fixtures import EVENTS
from test_proxy_app import FakeAnthropic

from arl.harness import start_proxy, stop_proxy
from arl.ids import new_ulid
from arl.proxy.app import create_app
from arl.suite import Fault
from pulse.llm.anthropic_provider import (
    SDK_MAX_RETRIES,
    STREAM_BACKOFF_S,
    STREAM_RETRIES,
    AnthropicProvider,
    MidStreamError,
    is_retryable_mid_stream,
)

pytestmark = pytest.mark.anyio
MESSAGES = [{"role": "user", "content": "What does percentile do?"}]


@pytest.fixture
def anyio_backend():
    return "asyncio"


def status_error(error_type, status=200):
    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.test/v1/messages"))
    body = {"type": "error", "error": {"type": error_type, "message": "test"}}
    return anthropic.APIStatusError(json.dumps(body), response=response, body=body)


CUT = httpx2.RemoteProtocolError("peer closed connection without sending complete message body")


# --- the constants ------------------------------------------------------------------------------------------

def test_retry_budgets():
    assert (SDK_MAX_RETRIES, STREAM_RETRIES, STREAM_BACKOFF_S) == (4, 2, 1.0)


# --- which mid-stream errors are worth retrying ----------------------------------------------------------------

@pytest.mark.parametrize("exc", [
    CUT,
    httpx2.ReadTimeout("read timed out"),
    httpx.RemoteProtocolError("cut"),
    anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.test")),
    status_error("overloaded_error"),       # how the SDK reports a mid-stream `event: error`: status 200
    status_error("api_error"),
    status_error("rate_limit_error"),
])
def test_retryable(exc):
    assert is_retryable_mid_stream(exc)


@pytest.mark.parametrize("exc", [
    status_error("invalid_request_error"),
    status_error("authentication_error", status=401),
    ValueError("a bug in our own parsing"),
    KeyError("delta"),
])
def test_not_retryable(exc):
    assert not is_retryable_mid_stream(exc)


# --- the retry loop, with a fake SDK client --------------------------------------------------------------------

class Event(dict):
    def model_dump(self, **kwargs):
        return dict(self)


class FakeClient:
    """messages.create(stream=True, ...) returns the fixture's events; each attempt can break after N events."""

    def __init__(self, failures=(), raise_on_create=None):
        self.failures = list(failures)  # one entry per attempt: (events_before_failure, exception) or None
        self.raise_on_create = raise_on_create
        self.requests = []
        self.messages = self

    def create(self, stream, **request):
        assert stream is True
        self.requests.append(request)
        if self.raise_on_create is not None:
            raise self.raise_on_create
        failure = self.failures.pop(0) if self.failures else None
        return self._events(failure)

    @staticmethod
    def _events(failure):
        for i, (_, data) in enumerate(EVENTS):
            if failure is not None and i == failure[0]:
                raise failure[1]
            yield Event(data)


def provider(client, record_to=None):
    slept = []
    return AnthropicProvider("claude-haiku-5-5", record_to, client=client, sleep=slept.append), slept


def test_no_failure_no_retry():
    client = FakeClient()
    p, slept = provider(client)
    response = p.complete(MESSAGES)
    assert response.stop_reason == "tool_use" and response.tool_calls[0].name == "search_code"
    assert len(client.requests) == 1 and slept == []


@pytest.mark.parametrize("exc", [CUT, status_error("overloaded_error")])
def test_a_broken_stream_is_retried_with_the_same_request(exc):
    client = FakeClient(failures=[(3, exc)])
    p, slept = provider(client)
    response = p.complete(MESSAGES)
    assert response.tool_calls[0].name == "search_code"  # the full answer from the second attempt
    assert len(client.requests) == 2 and client.requests[0] == client.requests[1]
    assert slept == [STREAM_BACKOFF_S]


def test_backoff_doubles_and_then_it_gives_up_with_the_original_error():
    client = FakeClient(failures=[(3, CUT)] * (STREAM_RETRIES + 1))
    p, slept = provider(client)
    with pytest.raises(httpx2.RemoteProtocolError):  # the SDK's error, not MidStreamError
        p.complete(MESSAGES)
    assert len(client.requests) == STREAM_RETRIES + 1
    assert slept == [STREAM_BACKOFF_S * 2**i for i in range(STREAM_RETRIES)]  # 1 s, 2 s


def test_two_failures_then_success():
    client = FakeClient(failures=[(1, CUT), (5, status_error("overloaded_error")), None])
    p, slept = provider(client)
    assert p.complete(MESSAGES).tool_calls[0].name == "search_code"
    assert len(client.requests) == 3 and slept == [1.0, 2.0]


def test_a_non_retryable_mid_stream_error_is_raised_at_once():
    client = FakeClient(failures=[(3, status_error("invalid_request_error"))])
    p, slept = provider(client)
    with pytest.raises(anthropic.APIStatusError):
        p.complete(MESSAGES)
    assert len(client.requests) == 1 and slept == []


def test_errors_before_the_stream_are_left_to_the_sdk():
    """create() itself raising means the SDK already did its retries: no second layer on top."""
    client = FakeClient(raise_on_create=status_error("overloaded_error", status=529))
    p, slept = provider(client)
    with pytest.raises(anthropic.APIStatusError):
        p.complete(MESSAGES)
    assert len(client.requests) == 1 and slept == []


def test_mid_stream_error_wraps_the_sdk_error():
    p, _ = provider(FakeClient(failures=[(2, CUT)]))
    stream = p._timed_stream(model="m", max_tokens=1, messages=MESSAGES)
    with pytest.raises(MidStreamError) as info:
        list(stream)
    assert info.value.__cause__ is CUT


def test_only_the_successful_attempt_is_recorded(tmp_path):
    record = tmp_path / "rec.jsonl"
    p, _ = provider(FakeClient(failures=[(4, CUT)]), record_to=record)
    p.complete(MESSAGES)
    lines = record.read_text().splitlines()
    assert len(lines) == len(EVENTS)  # the full second attempt, none of the broken first one


def test_default_client_uses_the_raised_sdk_limit(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert AnthropicProvider("claude-haiku-5-5").client.max_retries == SDK_MAX_RETRIES


# --- the real SDK, through ARL's proxy, with ARL's faults (what faults_pulse.yaml does) --------------------------

async def through_arl(fault, max_retries=SDK_MAX_RETRIES):
    app = create_app(upstream="https://api.test", transport=httpx.MockTransport(FakeAnthropic().handler))
    run = new_ulid()
    app.state.faults.set(run, (fault,))
    server, task, url = await start_proxy(app)
    try:
        client = anthropic.Anthropic(api_key="sk-ant-test", base_url=f"{url}/runs/{run}", max_retries=max_retries)
        p = AnthropicProvider("claude-haiku-5-5", client=client, sleep=lambda s: None)
        outcome = await anyio.to_thread.run_sync(lambda: p.complete(MESSAGES))
    finally:
        await stop_proxy(server, task)
    return outcome, [(r.status, r.outcome) for r in app.state.records]


@pytest.mark.parametrize("fault", [
    Fault("stream_error", 1, after_events=3),
    Fault("cut_stream", 1, after_events=3),
])
async def test_real_sdk_recovers_from_mid_stream_faults(fault):
    response, calls = await through_arl(fault)
    assert response.tool_calls[0].name == "search_code"
    assert calls == [(200, "injected"), (200, "completed")]


async def test_real_sdk_survives_three_overloads_with_the_raised_limit():
    response, calls = await through_arl(Fault("status", 1, times=3, status=529))
    assert response.tool_calls[0].name == "search_code"
    assert [s for s, _ in calls] == [529, 529, 529, 200]  # the SDK's layer did it: one retry layer only


async def test_real_sdk_does_not_retry_a_400():
    with pytest.raises(anthropic.BadRequestError):
        await through_arl(Fault("status", 1, status=400))


def test_this_file_tests_the_installed_sdk():
    assert anthropic.__version__.startswith("2.") and "httpx2" in sys.modules
