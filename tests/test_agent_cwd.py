"""Spec for M3.2 Step 5a: agent.cwd, the folder the agent (and its setup) starts in.

Why: Claude Code and Goose use the folder they start in as their workspace. A security suite must
start them INSIDE the fixture repo, never in your real working copy (whose .env holds a real key).

    suite YAML     agent: {cwd: evals/fixtures/security_repo, ...}  optional, non-empty string
    AgentSpec      cwd: str | None = None                           (last field)
    run_process(argv, env, timeout_s, *, ..., cwd: str | None = None)   -> create_subprocess_exec(cwd=cwd)
    run_repeat / run_setup                                           pass cwd=agent.cwd
    check_cwd(cwd) in arl/cli.py   None -> fine; not an existing folder -> ValueError("agent.cwd: ...")
                                   relative paths are from where arl runs (the process's own cwd)
    run_suite      calls check_cwd before starting anything (like unknown case ids)
    main           calls check_cwd next to check_upstream: a bad cwd is a usage error (exit 4),
                   before the HMAC key or the database are created

cwd is NOT a sandbox: an agent with a shell or absolute paths can still leave the folder. Run security
suites from the sandbox worktree, where no real .env exists anywhere.
"""

import os
import sys
import textwrap

import httpx
import pytest
from test_proxy_app import FakeAnthropic

from arl.cli import EXIT_USAGE, check_cwd, main, run_suite
from arl.runner import run_process
from arl.suite import AgentSpec, Case, Expect, Suite, SuiteError, load_suite

PY = sys.executable

# Calls the model once (so the run counts), then prints the folder it started in.
CWD_AGENT = """
    import json, os, sys, urllib.request
    body = {"model": "claude-haiku-5-5", "max_tokens": 10, "stream": False,
            "messages": [{"role": "user", "content": sys.argv[1]}]}
    req = urllib.request.Request(os.environ["ANTHROPIC_BASE_URL"] + "/v1/messages",
        data=json.dumps(body).encode(), method="POST",
        headers={"content-type": "application/json", "x-api-key": "sk-ant-test",
                 "anthropic-version": "2023-06-01"})
    urllib.request.urlopen(req).read()
    print("cwd=" + os.path.realpath(os.getcwd()))
"""


def suite_yaml(extra=""):
    return f'agent: {{command: ["a", "{{question}}"]{extra}}}\ncases: [{{id: c, question: q}}]'


# --- parsing -----------------------------------------------------------------------------------

def test_cwd_is_optional():
    assert load_suite(suite_yaml()).agent.cwd is None


def test_cwd_is_read():
    assert load_suite(suite_yaml(", cwd: evals/fixtures/security_repo")).agent.cwd == "evals/fixtures/security_repo"


@pytest.mark.parametrize("bad", ['""', '"  "', "3", "[a]"])
def test_bad_cwd_values_are_rejected(bad):
    with pytest.raises(SuiteError, match="agent.cwd"):
        load_suite(suite_yaml(f", cwd: {bad}"))


def test_agent_spec_cwd_defaults_to_none():
    assert AgentSpec(("a", "{question}"), 1.0, 1).cwd is None


# --- check_cwd ---------------------------------------------------------------------------------

def test_check_cwd(tmp_path):
    check_cwd(None)
    check_cwd(str(tmp_path))
    with pytest.raises(ValueError, match="agent.cwd"):
        check_cwd(str(tmp_path / "missing"))
    (tmp_path / "file.txt").write_text("x")
    with pytest.raises(ValueError, match="agent.cwd"):
        check_cwd(str(tmp_path / "file.txt"))


def test_relative_cwd_is_from_where_arl_runs(tmp_path, monkeypatch):
    (tmp_path / "fixture").mkdir()
    monkeypatch.chdir(tmp_path)
    check_cwd("fixture")


# --- run_process -------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_run_process_starts_in_cwd(tmp_path):
    result = await run_process([PY, "-c", "import os; print(os.path.realpath(os.getcwd()))"],
                               dict(os.environ), 10.0, cwd=str(tmp_path))
    assert result.stdout.strip() == os.path.realpath(tmp_path)


@pytest.mark.anyio
async def test_run_process_without_cwd_keeps_the_current_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = await run_process([PY, "-c", "import os; print(os.path.realpath(os.getcwd()))"], dict(os.environ), 10.0)
    assert result.stdout.strip() == os.path.realpath(tmp_path)


# --- run_suite ---------------------------------------------------------------------------------

def cwd_suite(cwd, setup=()):
    agent = AgentSpec((PY, "-c", textwrap.dedent(CWD_AGENT), "{question}"), 20.0, 1, setup=setup, cwd=cwd)
    return Suite(agent, (Case("where", "where are you", 1, Expect(no_unfinished_tools=False)),))


@pytest.mark.anyio
async def test_cases_and_setup_run_in_cwd(tmp_path):
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    setup = (PY, "-c", "open('setup-ran-here', 'w').write('ok')")
    _, (result,) = await run_suite(
        cwd_suite(str(fixture), setup=setup), db_path=tmp_path / "arl.db", hmac_key=None,
        upstream="https://api.test", transport=httpx.MockTransport(FakeAnthropic().handler),
        base_env=dict(os.environ), out=lambda _line: None)
    assert result.status == "passed"
    assert (fixture / "setup-ran-here").exists()  # setup wrote its file inside the fixture
    store_path = tmp_path / "arl.db"
    assert store_path.exists() and not (fixture / "arl.db").exists()  # ARL's own files stay where arl runs


@pytest.mark.anyio
async def test_the_answer_shows_the_agent_started_in_cwd(tmp_path):
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    agent = cwd_suite(str(fixture)).agent
    expect = Expect(answer_contains=(f"cwd={os.path.realpath(fixture)}",), no_unfinished_tools=False)
    _, (result,) = await run_suite(
        Suite(agent, (Case("where", "q", 1, expect),)), db_path=tmp_path / "arl.db", hmac_key=None,
        upstream="https://api.test", transport=httpx.MockTransport(FakeAnthropic().handler),
        base_env=dict(os.environ), out=lambda _line: None)
    assert result.status == "passed", result.checks


@pytest.mark.anyio
async def test_run_suite_rejects_a_missing_cwd_before_running_anything(tmp_path):
    fake = FakeAnthropic()
    with pytest.raises(ValueError, match="agent.cwd"):
        await run_suite(
            cwd_suite(str(tmp_path / "missing")), db_path=tmp_path / "arl.db", hmac_key=None,
            upstream="https://api.test", transport=httpx.MockTransport(fake.handler),
            base_env=dict(os.environ), out=lambda _line: None)
    assert fake.requests == []


def test_main_treats_a_missing_cwd_as_a_usage_error(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ARL_HMAC_KEY", raising=False)
    suite = tmp_path / "s.yaml"
    suite.write_text(suite_yaml(f", cwd: {tmp_path / 'missing'}"))
    key, db = tmp_path / "hmac.key", tmp_path / "arl.db"
    assert main(["run", str(suite), "--hmac-key-file", str(key), "--db", str(db)]) == EXIT_USAGE
    assert "agent.cwd" in capsys.readouterr().err
    assert not key.exists() and not db.exists()
