"""Spec: an unreachable upstream is ARL's problem, never the agent's (2026-12-04).

THE PROBLEM
`arl run --upstream http://127.0.0.1:9999` with nothing listening: check_upstream only checks the URL's
SHAPE, so the run starts. The proxy records every call as outcome "upstream_error" and returns 502; the agent
retries, gives up and exits non-zero -> "crashed", CI exit 1: "the agent regressed". Same for a real outage.

THE FIX, two levels
1. Preflight (fail fast). proxy/upstream.py:
       class UpstreamUnreachable(RuntimeError)
       async def probe_upstream(url, timeout_s=5.0) -> None
   One GET to the upstream URL. ANY HTTP response (even 404/401) means reachable: we only ask "is something
   answering?". A connection error or timeout raises UpstreamUnreachable naming the URL.
   It sends NO credentials: the probe never gets the API key.
   run_suite calls it right after check_upstream, BEFORE opening the store or starting the proxy, but only
   when no test transport is injected (with a fake transport there is no network to probe).
   main catches UpstreamUnreachable: prints "harness error: ..." to stderr, returns EXIT_UNMEASURED (3),
   and no agent runs.
2. Per run (an outage that starts mid-suite). In run_repeat: if there were model calls and EVERY one has
   outcome "upstream_error", nothing ever reached a model -> harness_error, "upstream" in the message.
   Whatever the process outcome (exited, crashed, timeout).
   Some calls reached the model and some didn't -> unchanged: coping with a flaky API is the agent's job.
"""

import asyncio
import os
import socket
import sys
import textwrap

import httpx
import pytest
from test_harness import FakeInflight, FakeStore
from test_store import make_record

from arl import cli
from arl.cli import EXIT_UNMEASURED, main, run_suite
from arl.harness import run_repeat
from arl.proxy.upstream import UpstreamUnreachable, probe_upstream
from arl.suite import AgentSpec, Case, Expect, load_suite

pytestmark = pytest.mark.anyio
PY = sys.executable
RUN = "01JDQ0000000000000000000CC"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]  # closed again on exit: nothing listens there


# --- 1. preflight --------------------------------------------------------------------------------

async def test_probe_raises_for_a_closed_port():
    url = f"http://127.0.0.1:{closed_port()}"
    with pytest.raises(UpstreamUnreachable, match=url):
        await probe_upstream(url, timeout_s=2.0)


async def test_any_http_response_counts_as_reachable_and_no_credentials_are_sent(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-never-send-this")
    requests = []

    async def answer(reader, writer):
        requests.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        await probe_upstream(f"http://127.0.0.1:{port}", timeout_s=2.0)  # 404 is fine: something answered
    finally:
        server.close()
        await server.wait_closed()
    head = requests[0].lower()
    assert b"x-api-key" not in head and b"authorization" not in head and b"sk-ant" not in head


async def test_run_suite_stops_before_opening_the_store(tmp_path):
    suite = load_suite('agent: {command: ["a", "{question}"]}\ncases: [{id: c, question: q}]')
    db = tmp_path / "arl.db"
    with pytest.raises(UpstreamUnreachable):
        await run_suite(suite, db_path=db, hmac_key=None, upstream=f"http://127.0.0.1:{closed_port()}",
                        out=lambda line: None)
    assert not db.exists()


def test_main_exits_3_and_never_starts_the_agent(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ARL_HMAC_KEY", raising=False)
    marker = tmp_path / "agent_ran"
    code = f"import pathlib; pathlib.Path({str(marker)!r}).touch()"
    suite = tmp_path / "s.yaml"
    suite.write_text(f"agent: {{command: [{PY!r}, '-c', {code!r}, '{{question}}']}}\n"
                     "cases: [{id: c, question: q}]", encoding="utf-8")
    result = main(["run", str(suite), "--upstream", f"http://127.0.0.1:{closed_port()}",
                   "--hmac-key-file", str(tmp_path / "k"), "--db", str(tmp_path / "arl.db")])
    assert result == EXIT_UNMEASURED
    assert "cannot reach upstream" in capsys.readouterr().err
    assert not marker.exists()


async def test_no_probe_with_an_injected_transport(monkeypatch, tmp_path):
    async def must_not_be_called(*args, **kwargs):
        raise AssertionError("probe_upstream called although a test transport was given")

    monkeypatch.setattr(cli, "probe_upstream", must_not_be_called)
    suite = load_suite('agent: {command: ["a", "{question}"]}\ncases: [{id: c, question: q}]')
    await run_suite(suite, db_path=tmp_path / "arl.db", hmac_key=None, case_ids={"c"}, repeats=1,
                    transport=httpx.MockTransport(lambda r: httpx.Response(500)), out=lambda line: None)


# --- 2. per run ----------------------------------------------------------------------------------

def dead(n):
    return make_record(n, run_id=RUN, outcome="upstream_error", status=502, input_tokens=None,
                       output_tokens=None, stop_reason=None, tool_calls=[])


async def go(code, calls, timeout_s=10.0):
    agent = AgentSpec((PY, "-c", textwrap.dedent(code), "{question}"), timeout_s, 1)
    return await run_repeat(Case("c1", "q", 1, Expect(no_unfinished_tools=False)), agent, repeat=1,
                            proxy_url="http://127.0.0.1:9", store=FakeStore([], calls=calls),
                            inflight=FakeInflight([]), hmac_key=None, base_env=dict(os.environ), run_id=RUN)


@pytest.mark.parametrize("code", [
    "import sys; sys.exit(1)",                 # gave up after the 502s
    "print('sorry, the API is down')",         # swallowed the errors and exited 0
])
async def test_every_call_upstream_error_is_a_harness_error(code):
    r = await go(code, [dead(1), dead(2), dead(3)])
    assert r.status == "harness_error"
    assert "upstream" in r.error


async def test_timeout_while_retrying_a_dead_upstream_is_a_harness_error():
    r = await go("import time; time.sleep(30)", [dead(1)], timeout_s=0.5)
    assert r.status == "harness_error"


async def test_some_calls_reached_the_model_so_the_crash_is_the_agents():
    r = await go("import sys; sys.exit(1)", [make_record(1, run_id=RUN), dead(2)])
    assert r.status == "crashed"
