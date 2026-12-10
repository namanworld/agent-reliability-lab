"""agent.setup: one-off agent preparation that isn't counted against any case (2026-12-05).

The incident: PulseAgent re-embeds changed files when it starts. After a code change that took 128 s, so the
first 180 s case timed out before the agent's first model call, every repeat, with 0 model calls recorded.
The eval was measuring the index build, not the agent.

    agent:
      setup: ["uv", "run", "python", "-m", "pulse.tools.find_code", "warm up the index"]
      setup_timeout_s: 600        # default 600
      command: [...]

- setup runs ONCE per `arl run`, before the first case, after the proxy is up (so a setup that calls the
  model is recorded like anything else), with the same environment as the cases. {arl_base_url} works;
  {question} is rejected (there is no question yet).
- Its calls go under their own run_id: they never count towards a case's budgets.
- Not ok (can't start, non-zero exit, timeout) -> SetupFailed, no case runs, `arl run` exits 3 and prints
  the setup's stderr tail. The agent wasn't ready, so measuring it would blame it for the setup step.
"""

import os
import sys
import textwrap

import httpx
import pytest
from test_cli import AGENT
from test_harness import FakeInflight, FakeStore
from test_proxy_app import FakeAnthropic

from arl.cli import EXIT_UNMEASURED, build_report_data, main, run_suite
from arl.harness import SetupFailed, run_setup
from arl.report import render_report
from arl.store import TraceStore
from arl.suite import AgentSpec, Case, Expect, Suite, SuiteError, load_suite

pytestmark = pytest.mark.anyio
PY = sys.executable
RUN = "01JDQ0000000000000000000DD"


@pytest.fixture
def anyio_backend():
    return "asyncio"


# --- suite ---------------------------------------------------------------------------------------

def suite_text(agent_extra):
    return f'agent: {{command: ["a", "{{question}}"]{agent_extra}}}\ncases: [{{id: c, question: q}}]'


def test_setup_is_parsed_with_a_default_timeout():
    agent = load_suite(suite_text(', setup: ["warm", "--base", "{arl_base_url}"]')).agent
    assert agent.setup == ("warm", "--base", "{arl_base_url}") and agent.setup_timeout_s == 600
    assert load_suite(suite_text(", setup: [warm], setup_timeout_s: 30")).agent.setup_timeout_s == 30


def test_no_setup_by_default():
    agent = load_suite(suite_text("")).agent
    assert agent.setup == () and hash(agent)


@pytest.mark.parametrize("extra, where", [
    (', setup: ["warm", "{question}"]', "agent.setup"),
    (", setup: []", "agent.setup"),
    (", setup: warm", "agent.setup"),
    (', setup: ["warm", ""]', "agent.setup"),
    (", setup: [warm], setup_timeout_s: 0", "agent.setup_timeout_s"),
])
def test_invalid_setup(extra, where):
    with pytest.raises(SuiteError) as info:
        load_suite(suite_text(extra))
    assert str(info.value).startswith(where), str(info.value)


# --- run_setup -----------------------------------------------------------------------------------

def agent(setup_code, *extra, timeout_s=10.0, env=()):
    return AgentSpec(("unused", "{question}"), 10.0, 1, env, (PY, "-c", textwrap.dedent(setup_code), *extra),
                     timeout_s)


async def setup(spec, log=None):
    log = [] if log is None else log
    return await run_setup(spec, proxy_url="http://127.0.0.1:9", store=FakeStore(log),
                           inflight=FakeInflight(log), base_env=dict(os.environ), run_id=RUN, grace_s=0.5)


async def test_clean_exit_is_ok_and_the_run_is_closed():
    log = []
    result = await setup(agent("print('index ready')"), log)
    assert result.ok and result.error is None and result.exit_code == 0 and result.run_id == RUN
    assert log == ["wait_idle", "inflight.close", "close_run"]  # same closing order as a case


async def test_setup_gets_the_same_environment_as_the_cases(tmp_path):
    out = tmp_path / "seen"
    code = f"""
        import os, sys, pathlib
        pathlib.Path({str(out)!r}).write_text(" ".join([os.environ["ANTHROPIC_BASE_URL"],
                                                        os.environ["MY_HOST"], sys.argv[1]]))
    """
    result = await setup(agent(code, "{arl_base_url}", env=(("MY_HOST", "{arl_base_url}"),)))
    url = f"http://127.0.0.1:9/runs/{RUN}"
    assert result.ok and out.read_text() == f"{url} {url} {url}"


async def test_non_zero_exit_fails_with_the_stderr_tail():
    result = await setup(agent("import sys; sys.stderr.write('model download failed'); sys.exit(3)"))
    assert not result.ok and result.exit_code == 3
    assert "code 3" in result.error and "model download failed" in result.stderr_tail


async def test_timeout_fails():
    result = await setup(agent("import time; time.sleep(30)", timeout_s=0.5))
    assert not result.ok and "timed out" in result.error


async def test_missing_program_fails():
    spec = AgentSpec(("unused", "{question}"), 10.0, 1, (), ("definitely-not-a-command-arl",), 10.0)
    result = await setup(spec)
    assert not result.ok and result.error.startswith("cannot start setup")


# --- run_suite and main --------------------------------------------------------------------------

def counting_suite(tmp_path, setup_code):
    """The case agent records that it ran, and is allowed exactly ONE model call."""
    marker = tmp_path / "cases_ran"
    case_code = textwrap.dedent(AGENT) + f"\nopen({str(marker)!r}, 'a').write('x')\n"
    spec = AgentSpec((PY, "-c", case_code, "{question}"), 20.0, 2, (),
                     (PY, "-c", textwrap.dedent(setup_code), "warm up"), 20.0)
    return Suite(spec, (Case("c", "say hi", 2, Expect(max_model_calls=1, no_unfinished_tools=False)),)), marker


async def test_setup_runs_once_before_the_cases_and_its_calls_are_not_counted(tmp_path):
    suite, marker = counting_suite(tmp_path, AGENT)  # setup itself calls the model once
    lines = []
    setup_results = []
    scores, results = await run_suite(
        suite, db_path=tmp_path / "arl.db", hmac_key=None, upstream="https://api.test",
        transport=httpx.MockTransport(FakeAnthropic().handler), base_env=dict(os.environ),
        out=lines.append, on_setup=setup_results.append)
    assert lines[0] == "setup  running (up to 20 s) ..."  # printed before setup starts
    assert lines[1].startswith("setup  ok") and len(lines) == 4  # running, ok, then 2 repeats
    assert [r.status for r in results] == ["passed", "passed"]  # max_model_calls=1 still holds
    assert marker.read_text() == "xx"
    report_data = build_report_data(
        suite, scores, results, db_path=tmp_path / "arl.db", hmac_key=None,
        suite_name="suite.yaml", started_at="start", finished_at="finish",
        setup_result=setup_results[0],
    )
    assert report_data.setup is not None
    assert len(report_data.setup.calls) == 1
    setup_run_id = setup_results[0].run_id
    report = render_report(report_data)
    assert "Status: ok" in report
    assert setup_results[0].wall_ms is not None
    assert f"duration: {setup_results[0].wall_ms / 1000:.1f} s" in report
    assert "model calls: 1" in report
    assert setup_run_id in report
    store = TraceStore(tmp_path / "arl.db")
    try:
        assert all(len(store.calls_for_run(r.run_id)) == 1 for r in results)
    finally:
        store.close()


async def test_failed_setup_stops_the_suite_before_any_case(tmp_path):
    suite, marker = counting_suite(tmp_path, "import sys; sys.exit(2)")
    lines = []
    with pytest.raises(SetupFailed, match="code 2"):
        await run_suite(suite, db_path=tmp_path / "arl.db", hmac_key=None, upstream="https://api.test",
                        transport=httpx.MockTransport(FakeAnthropic().handler), base_env=dict(os.environ),
                        out=lines.append)
    assert len(lines) == 2 and lines[0].startswith("setup  running") and lines[1].startswith("setup  failed")
    assert not marker.exists()


async def test_the_running_line_comes_before_setup_starts(tmp_path):
    marker = tmp_path / "setup-started"
    suite, _ = counting_suite(tmp_path, f"open({str(marker)!r}, 'w').write('x')")
    seen = []
    await run_suite(suite, db_path=tmp_path / "arl.db", hmac_key=None, upstream="https://api.test",
                    transport=httpx.MockTransport(FakeAnthropic().handler), base_env=dict(os.environ),
                    repeats=1, out=lambda line: seen.append((line, marker.exists())))
    assert seen[0] == ("setup  running (up to 20 s) ...", False)  # setup hadn't started yet
    assert seen[1][0].startswith("setup  ok") and seen[1][1] is True


async def test_no_setup_line_without_setup(tmp_path):
    suite, _ = counting_suite(tmp_path, AGENT)
    suite = Suite(AgentSpec(suite.agent.command, 20.0, 1), suite.cases)
    lines = []
    await run_suite(suite, db_path=tmp_path / "arl.db", hmac_key=None, upstream="https://api.test",
                    transport=httpx.MockTransport(FakeAnthropic().handler), base_env=dict(os.environ),
                    repeats=1, out=lines.append)
    assert not any(line.startswith("setup") for line in lines)


def test_main_exits_3_when_setup_fails(tmp_path, capsys, monkeypatch):
    async def reachable(*args, **kwargs):
        return None

    monkeypatch.setattr("arl.cli.probe_upstream", reachable)
    monkeypatch.delenv("ARL_HMAC_KEY", raising=False)
    marker = tmp_path / "agent_ran"
    case = f"import pathlib; pathlib.Path({str(marker)!r}).touch()"
    failing = "import sys; sys.stderr.write('could not build the index'); sys.exit(1)"
    suite = tmp_path / "s.yaml"
    report = tmp_path / "report.html"
    suite.write_text(f"agent: {{command: [{PY!r}, '-c', {case!r}, '{{question}}'], "
                     f"setup: [{PY!r}, '-c', {failing!r}]}}\n"
                     "cases: [{id: c, question: q}]", encoding="utf-8")
    code = main(["run", str(suite), "--hmac-key-file", str(tmp_path / "k"),
                 "--db", str(tmp_path / "arl.db"), "--report", str(report)])
    err = capsys.readouterr().err
    assert code == EXIT_UNMEASURED
    assert "agent setup failed" in err and "could not build the index" in err
    assert not marker.exists()
    report_text = report.read_text(encoding="utf-8")
    assert "Status: failed" in report_text
    assert "run ID:" in report_text and "model calls: 0" in report_text
    assert "could not build the index" in report_text
