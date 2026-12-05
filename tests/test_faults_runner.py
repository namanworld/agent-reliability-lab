"""M3.1 Step 3 spec: the runner gives each run its fault plan, and takes it back on every path.

    run_repeat(..., faults=app.state.faults)
        faults.set(run_id, case.faults)   BEFORE the agent starts (its first call must find the plan)
        ... the run, exactly as before ...
        faults.clear(run_id)              AFTER inflight.close, on EVERY path (crash, timeout, can't start,
                                          store failure, proxy still busy, Ctrl-C)

- Only cases with faults call set(). A case with faults but no registry is a harness_error (ARL can't
  run the test it was asked for, so it must not report the agent as having passed it).
- Injected calls count towards max_model_calls (the agent did send them). A budget that the faults alone
  use up can never pass, so the suite rejects it: faults on calls 1-3 need max_model_calls >= 4.
- run_suite passes app.state.faults.
"""

import asyncio
import os
import sys
import textwrap

import httpx
import pytest
from proxy_fixtures import NON_STREAM_BODY
from test_harness import FakeInflight, FakeStore
from test_proxy_app import FakeAnthropic

from arl.cli import run_suite
from arl.harness import run_repeat
from arl.proxy.faults import FaultRegistry
from arl.store import TraceStore
from arl.suite import AgentSpec, Case, Expect, Fault, Suite, SuiteError, load_suite

pytestmark = pytest.mark.anyio
PY = sys.executable
RUN = "01JDQ0000000000000000000EE"
OVERLOAD = Fault("status", 1, status=529)


@pytest.fixture
def anyio_backend():
    return "asyncio"


class LoggingRegistry(FaultRegistry):
    def __init__(self, log):
        super().__init__()
        self.log = log

    def set(self, run_id, faults):
        self.log.append("faults.set")
        super().set(run_id, faults)

    def clear(self, run_id):
        self.log.append("faults.clear")
        super().clear(run_id)


def agent(code, timeout_s=10.0):
    return AgentSpec((PY, "-c", textwrap.dedent(code), "{question}"), timeout_s, 1)


async def go(spec, faults=(OVERLOAD,), *, store=None, inflight=None, registry="logging", log=None):
    log = [] if log is None else log
    reg = LoggingRegistry(log) if registry == "logging" else registry
    result = await run_repeat(
        Case("c1", "q", 1, Expect(no_unfinished_tools=False), faults), spec, repeat=1,
        proxy_url="http://127.0.0.1:9", store=store or FakeStore(log), inflight=inflight or FakeInflight(log),
        hmac_key=None, base_env=dict(os.environ), run_id=RUN, grace_s=0.5, faults=reg)
    return result, log, reg


# --- set before, clear after, on every path ------------------------------------------------------------

async def test_plan_is_set_before_the_agent_and_cleared_after_the_run_is_closed():
    result, log, reg = await go(agent("print('ok')"))
    assert result.status == "passed"
    assert log[0] == "faults.set"
    assert log.index("faults.clear") > log.index("inflight.close")
    assert log.count("faults.set") == log.count("faults.clear") == 1
    assert reg.next_fault(RUN) is None  # nothing left behind


@pytest.mark.parametrize("label, code, kwargs", [
    ("crash", "import sys; sys.exit(1)", {}),
    ("timeout", "import time; time.sleep(30)", {"timeout_s": 0.5}),
])
async def test_cleared_when_the_agent_fails(label, code, kwargs):
    result, log, reg = await go(agent(code, **kwargs))
    assert result.status in ("crashed", "timeout"), label
    assert log[-1] == "faults.clear" and reg.next_fault(RUN) is None


async def test_cleared_when_the_agent_cannot_start():
    spec = AgentSpec(("definitely-not-a-command-arl", "{question}"), 10.0, 1)
    result, log, reg = await go(spec)
    assert result.status == "harness_error" and "faults.clear" in log and reg.next_fault(RUN) is None


async def test_cleared_when_the_proxy_never_goes_idle():
    log = []
    result, log, _reg = await go(agent("print('ok')"), inflight=FakeInflight(log, idle=False), log=log)
    assert result.status == "harness_error" and log[-1] == "faults.clear"


async def test_cleared_when_the_store_fails():
    log = []
    result, log, _reg = await go(agent("print('ok')"), store=FakeStore(log, fail=True), log=log)
    assert result.status == "harness_error" and log[-1] == "faults.clear"


async def test_cleared_when_the_run_is_cancelled():
    log = []
    task = asyncio.create_task(go(agent("import time; time.sleep(30)", timeout_s=60), log=log))
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert log[0] == "faults.set" and log[-1] == "faults.clear"


async def test_cases_without_faults_never_set_a_plan():
    result, log, _ = await go(agent("print('ok')"), faults=())
    assert result.status == "passed" and "faults.set" not in log


async def test_faults_without_a_registry_is_a_harness_error():
    result, _log, _ = await go(agent("print('ok')"), registry=None)
    assert result.status == "harness_error" and "fault" in result.error


# --- the suite rejects budgets the faults alone use up ---------------------------------------------------

def suite_text(expect, faults):
    return ('agent: {command: ["a", "{question}"]}\n'
            f"cases: [{{id: c, question: q, expect: {expect}, faults: {faults}}}]")


@pytest.mark.parametrize("budget, faults", [
    (3, "[{on_call: 1, times: 3, kind: status, status: 529}]"),
    (1, "[{on_call: 1, kind: status, status: 529}]"),
    (5, "[{on_call: 1, kind: delay, seconds: 1}, {on_call: 5, kind: status, status: 500}]"),
])
def test_budget_used_up_by_faults_is_rejected(budget, faults):
    with pytest.raises(SuiteError) as info:
        load_suite(suite_text(f"{{max_model_calls: {budget}}}", faults))
    assert str(info.value).startswith("cases[0].expect.max_model_calls"), str(info.value)


@pytest.mark.parametrize("expect", ["{max_model_calls: 4}", "{}"])
def test_budget_with_room_after_the_faults_is_fine(expect):
    case = load_suite(suite_text(expect, "[{on_call: 1, times: 3, kind: status, status: 529}]")).cases[0]
    assert len(case.faults) == 1


# --- end to end: run_suite, a real proxy, an agent that retries and one that doesn't -----------------------

RETRYING_AGENT = """
    import json, os, sys, time, urllib.error, urllib.request
    body = {"model": "claude-haiku-5-5", "max_tokens": 100, "stream": False,
            "messages": [{"role": "user", "content": sys.argv[1]}]}
    for attempt in range(3):
        req = urllib.request.Request(os.environ["ANTHROPIC_BASE_URL"] + "/v1/messages",
            data=json.dumps(body).encode(), method="POST",
            headers={"content-type": "application/json", "x-api-key": "sk-ant-test",
                     "anthropic-version": "2023-06-01"})
        try:
            reply = json.load(urllib.request.urlopen(req))
            print(reply["content"][0]["text"])
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 529):
                raise
            time.sleep(0.05)
    else:
        sys.exit("gave up")
"""
GIVES_UP = RETRYING_AGENT.replace("range(3)", "range(1)")


async def run_fault_suite(tmp_path, code):
    answer = NON_STREAM_BODY["content"][0]["text"]
    case = Case("survives-529", "say hi", 2, Expect(answer_contains=(answer,), max_model_calls=3,
                                                     no_unfinished_tools=False), (OVERLOAD,))
    suite = Suite(AgentSpec((PY, "-c", textwrap.dedent(code), "{question}"), 20.0, 2), (case,))
    db = tmp_path / "arl.db"
    _, results = await run_suite(suite, db_path=db, hmac_key=None, upstream="https://api.test",
                                 transport=httpx.MockTransport(FakeAnthropic().handler),
                                 base_env=dict(os.environ), out=lambda line: None)
    store = TraceStore(db)
    try:
        calls = [[(c.outcome, c.injected) for c in store.calls_for_run(r.run_id)] for r in results]
    finally:
        store.close()
    return results, calls


async def test_an_agent_that_retries_recovers_in_every_repeat(tmp_path):
    results, calls = await run_fault_suite(tmp_path, RETRYING_AGENT)
    assert [r.status for r in results] == ["passed", "passed"]
    # every repeat is a new run: each one gets the fault on ITS first call
    assert calls == [[("injected", "status 529"), ("completed", None)]] * 2


async def test_an_agent_that_gives_up_is_a_crash_not_a_harness_error(tmp_path):
    results, calls = await run_fault_suite(tmp_path, GIVES_UP)
    assert [r.status for r in results] == ["crashed", "crashed"]  # the agent's failure, ARL caused the fault
    assert calls == [[("injected", "status 529")]] * 2
