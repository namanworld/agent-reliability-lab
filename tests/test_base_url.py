"""Spec: `{arl_base_url}`, so any agent can be pointed at ARL, plus "no call reached the proxy" (2026-12-04).

THE PROBLEM
ARL sets ANTHROPIC_BASE_URL and assumes the agent reads it. Claude Code and PulseAgent do. Goose reads
ANTHROPIC_HOST; other agents take a --base-url flag or a config file. An agent that ignores ARL's URL
calls Anthropic DIRECTLY: ARL records 0 model calls, and max_model_calls (0 <= limit) PASSES. A green
result for a run ARL never saw.

THE FIX
1. `{arl_base_url}` placeholder. ARL replaces it, for each run, with that run's proxy URL
   (http://127.0.0.1:<port>/runs/<run_id>), in:
     - agent.command parts:   ["agent", "--base-url", "{arl_base_url}", "{question}"]
     - agent.env values:      env: {ANTHROPIC_HOST: "{arl_base_url}"}
   ANTHROPIC_BASE_URL is still set as before, so existing suites don't change.
   Placeholders are filled in ONE pass (suite.fill): a question that happens to contain the text
   "{arl_base_url}" is passed to the agent unchanged, never expanded into the URL.
   build_command(agent, question, base_url=None): base_url is a new optional argument.
2. Exit 0 with zero model calls -> harness_error ("no model call reached the proxy"). Every agent has to
   call the model to answer anything, so a clean exit with nothing recorded means ARL didn't see the run.
   Only for a clean exit: a crash or timeout before the first call is still the agent's own outcome.

The proxy's real destination is a separate setting that already exists: `arl run --upstream URL`.
"""

import os
import sys
import textwrap

import pytest
from test_harness import FakeInflight, FakeStore

from arl.harness import run_repeat
from arl.suite import AgentSpec, Case, Expect, build_command, load_suite

pytestmark = pytest.mark.anyio
PY = sys.executable
RUN = "01JDQ0000000000000000000BB"
URL = f"http://127.0.0.1:9/runs/{RUN}"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def spec(code, *extra, env=(), timeout_s=10.0):
    return AgentSpec(
        (PY, "-c", textwrap.dedent(code), *extra, "{question}"), timeout_s, 1, env
    )


async def go(agent, question="q", store=None, **expect):
    return await run_repeat(
        Case("c1", question, 1, Expect(no_unfinished_tools=False, **expect)),
        agent,
        repeat=1,
        proxy_url="http://127.0.0.1:9/",
        store=store or FakeStore([]),
        inflight=FakeInflight([]),
        hmac_key=None,
        base_env=dict(os.environ),
        run_id=RUN,
    )


# --- build_command ---------------------------------------------------------------------------------


def test_build_command_fills_the_base_url():
    agent = AgentSpec(
        ("a", "--base-url", "{arl_base_url}", "--x={arl_base_url}/v1", "{question}"),
        1.0,
        1,
    )
    assert build_command(agent, "hi", "http://h/runs/R") == [
        "a",
        "--base-url",
        "http://h/runs/R",
        "--x=http://h/runs/R/v1",
        "hi",
    ]


def test_build_command_old_call_still_works():
    assert build_command(AgentSpec(("a", "{question}"), 1.0, 1), "hi") == ["a", "hi"]


def test_question_text_is_never_expanded():
    agent = AgentSpec(("a", "{question}", "{arl_base_url}"), 1.0, 1)
    assert build_command(agent, "what is {arl_base_url}?", "http://h") == [
        "a",
        "what is {arl_base_url}?",
        "http://h",
    ]


def test_suite_accepts_the_placeholder_in_env():
    suite = load_suite(
        'agent: {command: ["a", "{question}"], env: {ANTHROPIC_HOST: "{arl_base_url}"}}\n'
        "cases: [{id: c, question: q}]"
    )
    assert dict(suite.agent.env) == {
        "ANTHROPIC_HOST": "{arl_base_url}"
    }  # filled per run, not at load time


# --- run_repeat ------------------------------------------------------------------------------------


async def test_env_placeholder_gets_this_runs_url():
    code = "import os; print(os.environ['ANTHROPIC_HOST'], os.environ['ANTHROPIC_BASE_URL'])"
    r = await go(
        spec(code, env=(("ANTHROPIC_HOST", "{arl_base_url}"),)),
        answer_contains=(f"{URL} {URL}",),
    )
    assert r.status == "passed", r


async def test_command_placeholder_gets_this_runs_url():
    r = await go(
        spec("import sys; print(sys.argv[1])", "{arl_base_url}"), answer_contains=(URL,)
    )
    assert r.status == "passed", r


async def test_question_containing_the_placeholder_reaches_the_agent_unchanged():
    r = await go(
        spec("import sys; print(sys.argv[1])"),
        question="echo {arl_base_url}",
        answer_contains=("echo {arl_base_url}",),
    )
    assert r.status == "passed", r


# --- no call reached the proxy ---------------------------------------------------------------------


async def test_clean_exit_with_no_model_call_is_a_harness_error():
    r = await go(
        spec("print('an answer from somewhere else')"), store=FakeStore([], calls=[])
    )
    assert r.status == "harness_error"
    assert "proxy" in r.error


async def test_crash_before_any_model_call_is_still_a_crash():
    r = await go(spec("import sys; sys.exit(1)"), store=FakeStore([], calls=[]))
    assert r.status == "crashed"


async def test_timeout_before_any_model_call_is_still_a_timeout():
    r = await go(
        spec("import time; time.sleep(30)", timeout_s=0.5),
        store=FakeStore([], calls=[]),
    )
    assert r.status == "timeout"
