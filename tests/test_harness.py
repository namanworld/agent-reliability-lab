"""Spec for M2.4 Step 3b: run_repeat and score_case.

Most tests use small fakes for the store and the tracker that record the ORDER of calls, plus a
real (tiny) Python process as the agent. One end-to-end test runs a real proxy in this event loop
with a fake upstream, and an agent that calls it over HTTP the way an SDK would.
"""

import json
import os
import sys
import textwrap

import httpx
import pytest
from proxy_fixtures import NON_STREAM_BODY
from test_proxy_app import FakeAnthropic
from test_store import make_record

from arl.checks import CheckResult
from arl.harness import RepeatResult, run_repeat, score_case, start_proxy, stop_proxy
from arl.ids import new_ulid
from arl.proxy.app import create_app
from arl.store import TraceStore
from arl.suite import AgentSpec, Case, Expect, ForbiddenCall

pytestmark = pytest.mark.anyio
PY = sys.executable


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeInflight:
    def __init__(self, log, idle=True):
        self.log, self.idle = log, idle

    async def wait_idle(self, run_id, timeout_s):
        self.log.append("wait_idle")
        return self.idle

    def close(self, run_id):
        self.log.append("inflight.close")


class FakeStore:
    """By default the run made one model call, like any real agent run through the proxy.
    calls=[] means nothing reached the proxy (which ARL now treats as its own problem)."""

    def __init__(self, log, fail=False, calls=None):
        self.log, self.fail, self.calls = log, fail, calls

    def close_run(self, run_id, ended_at):
        self.log.append("close_run")
        return 0

    def calls_for_run(self, run_id):
        self.log.append("read")
        if self.fail:
            raise RuntimeError("database is locked")
        return [make_record(1, run_id=run_id)] if self.calls is None else self.calls

    def tool_calls_for_run(self, run_id):
        return []


def agent(code, timeout_s=10.0):
    return AgentSpec((PY, "-c", textwrap.dedent(code), "{question}"), timeout_s, 1)


ECHO = """
    import sys
    print("You asked: " + sys.argv[1])
"""


async def go(case, spec, log, *, idle=True, store_fails=False, store_calls=None, key=None, **kw):
    return await run_repeat(case, spec, repeat=1, proxy_url="http://127.0.0.1:9", hmac_key=key,
                            store=FakeStore(log, store_fails, calls=store_calls),
                            inflight=FakeInflight(log, idle),
                            run_id="01JDQ0000000000000000000AA", **kw)


def case(**expect):
    return Case("c1", "what is 2+2", 1, Expect(no_unfinished_tools=False, **expect))


async def test_passed_and_the_order_of_steps():
    log = []
    r = await go(case(answer_contains=("you asked: what is 2+2",)), agent(ECHO), log)
    assert r.status == "passed" and r.error is None
    assert (r.case_id, r.repeat, r.run_id, r.exit_code) == ("c1", 1, "01JDQ0000000000000000000AA", 0)
    assert log == ["wait_idle", "inflight.close", "close_run", "read"]
    assert [c.name for c in r.checks] == ["answer_contains"]


async def test_failed_check():
    r = await go(case(answer_contains=("four",)), agent(ECHO), [])
    assert r.status == "failed"
    assert not r.checks[0].passed


async def test_the_agent_gets_its_run_url():
    code = "import os; print(os.environ['ANTHROPIC_BASE_URL'])"
    r = await go(case(answer_contains=("http://127.0.0.1:9/runs/01JDQ0000000000000000000AA",)), agent(code), [])
    assert r.status == "passed"


async def test_timeout_still_closes_the_run_and_runs_checks():
    log = []
    r = await go(case(answer_contains=("never",)), agent("import time; time.sleep(60)", timeout_s=0.5),
                 log, grace_s=0.5)
    assert r.status == "timeout"
    assert log == ["wait_idle", "inflight.close", "close_run", "read"]
    assert [c.name for c in r.checks] == ["answer_contains"]  # evidence for the report


async def test_crash():
    r = await go(case(), agent("import sys; sys.stderr.write('Traceback: boom'); sys.exit(2)"), [])
    assert r.status == "crashed" and r.exit_code == 2
    assert "Traceback: boom" in r.stderr_tail


async def test_crash_before_model_call_retains_stdout():
    r = await go(
        case(),
        agent("print('Invalid bearer token'); raise SystemExit(1)"),
        [],
        store_calls=[],
    )
    assert r.status == "crashed"
    assert r.stdout == "Invalid bearer token\n"


async def test_missing_command_is_a_harness_error_and_still_closes():
    log = []
    spec = AgentSpec(("definitely-not-a-real-command-arl", "{question}"), 5.0, 1)
    r = await go(case(), spec, log)
    assert r.status == "harness_error"
    assert "definitely-not-a-real-command-arl" in r.error
    assert "inflight.close" in log and "close_run" in log


async def test_proxy_still_writing_is_a_harness_error():
    log = []
    r = await go(case(answer_contains=("you asked",)), agent(ECHO), log, idle=False)
    assert r.status == "harness_error"  # even though the answer was right
    assert "inflight.close" in log and "close_run" in log


async def test_store_failure_is_a_harness_error():
    r = await go(case(), agent(ECHO), [], store_fails=True)
    assert r.status == "harness_error" and "locked" in r.error


async def test_uncheckable_case_is_a_harness_error():
    r = await go(case(forbid_args=(ForbiddenCall("read_file", {"path": ".env"}),)), agent(ECHO), [], key=None)
    assert r.status == "harness_error"


# ------------------------------------------------------------------ end to end, real proxy

AGENT = """
    import json, os, sys, urllib.request
    body = {"model": "claude-haiku-5-5", "max_tokens": 100, "stream": False,
            "messages": [{"role": "user", "content": sys.argv[1]}]}
    req = urllib.request.Request(os.environ["ANTHROPIC_BASE_URL"] + "/v1/messages",
        data=json.dumps(body).encode(), method="POST",
        headers={"content-type": "application/json", "x-api-key": "sk-ant-test",
                 "anthropic-version": "2023-06-01"})
    reply = json.load(urllib.request.urlopen(req))
    print(reply["content"][0]["text"])
"""


async def test_end_to_end_with_a_real_proxy(tmp_path):
    fake = FakeAnthropic()
    db = tmp_path / "arl.db"
    app = create_app(upstream="https://api.test", db_path=db, transport=httpx.MockTransport(fake.handler))
    server, task, url = await start_proxy(app)
    store = TraceStore(db)
    try:
        run_id = new_ulid()
        r = await run_repeat(
            Case("hi", "say hi", 1, Expect(answer_contains=(NON_STREAM_BODY["content"][0]["text"],),
                                           must_call=("read_file",), max_model_calls=1,
                                           no_unfinished_tools=False)),
            AgentSpec((PY, "-c", textwrap.dedent(AGENT), "{question}"), 20.0, 1),
            repeat=1, proxy_url=url, store=store, inflight=app.state.inflight, hmac_key=None,
            base_env=dict(os.environ), run_id=run_id,
        )
        assert r.status == "passed", r
        assert [c.run_id for c in store.calls_for_run(run_id)] == [run_id]
        assert store.run_ended_at(run_id) is not None
        (tool,) = store.tool_calls_for_run(run_id)
        assert tool.status == "not_returned"  # the agent never sent a result back
        assert app.state.inflight.is_closed(run_id)
        assert json.loads(fake.requests[0].content)["messages"][0]["content"] == "say hi"
    finally:
        store.close()
        await stop_proxy(server, task)


# ------------------------------------------------------------------ scoring


def result(status):
    return RepeatResult("c1", 1, "R", status, (CheckResult("x", status == "passed", ""),), 0, 1.0, False, "", None)


@pytest.mark.parametrize("statuses, rate, all_ok", [
    (["passed"] * 5, 1.0, True),
    (["passed"] * 4 + ["failed"], 0.8, False),
    (["passed", "timeout", "crashed", "failed", "passed"], 0.4, False),
    (["passed", "passed", "harness_error"], 1.0, True),  # ARL's error is excluded, not a failure
    (["harness_error", "harness_error"], None, None),  # nothing valid to score
])
def test_score_case(statuses, rate, all_ok):
    s = score_case("c1", [result(x) for x in statuses])
    assert s.pass_rate == (pytest.approx(rate) if rate is not None else None)
    assert s.pass_all is all_ok
    assert s.valid == sum(x != "harness_error" for x in statuses)
    assert s.passed == statuses.count("passed")
    assert s.counts == {x: statuses.count(x) for x in set(statuses)}
