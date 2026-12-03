"""Spec: `agent.env` in suites, and "command not found" is ARL's problem, not the agent's (2026-12-03).

THE INCIDENT
The first live Claude Code run reported 4/4 repeats as `crashed`, with stderr
"env: claude: No such file or directory". Claude Code wasn't installed (or not on PATH). That is a setup
problem, so it should have been a harness_error (exit code 3), not an agent crash (exit code 1, "the agent
regressed"). Two causes:
1. The suite started the agent through `env VAR=1 claude ...` to set an environment variable. ARL only
   recognises "can't start the agent" when the FIRST program is missing (FileNotFoundError). Here `env`
   started fine and then failed to find `claude`, exiting with 127.
2. ARL had no other way to set environment variables for the agent.

THE FIX
- `agent.env` in the suite: a mapping of extra environment variables (names like a shell variable, values
  must be strings: quote numbers). ANTHROPIC_BASE_URL is refused: ARL owns it. Stored in AgentSpec.env as a
  tuple of (name, value) pairs so AgentSpec stays hashable and frozen.
- run_repeat merges them over the base environment, then applies ARL's run URL last (ARL always wins).
- Shell convention: exit 127 = command not found, 126 = found but not executable. If the process exits with
  126/127 AND the proxy saw no model call for the run, the agent never really ran: harness_error, with the
  exit code in the message. If it made model calls first, it's a real crash.
"""

import os
import sys
import textwrap

import pytest
from test_harness import FakeInflight, FakeStore
from test_store import make_record

from arl.harness import run_repeat
from arl.suite import AgentSpec, Case, Expect, SuiteError, load_suite

pytestmark = pytest.mark.anyio
PY = sys.executable
RUN = "01JDQ0000000000000000000AA"


@pytest.fixture
def anyio_backend():
    return "asyncio"


SUITE = """
agent:
  command: ["a", "{question}"]
  env: {CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1", MY_FLAG: "on"}
cases: [{id: c, question: q}]
"""


def test_suite_env_is_parsed():
    agent = load_suite(SUITE).agent
    assert dict(agent.env) == {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "MY_FLAG": "on"}
    assert hash(agent)  # still frozen and hashable


def test_env_defaults_to_empty():
    assert load_suite('agent: {command: ["a", "{question}"]}\ncases: [{id: c, question: q}]').agent.env == ()


@pytest.mark.parametrize("env", [
    "[A, B]",  # not a mapping
    "{FLAG: 1}",  # number: must be quoted
    "{FLAG: true}",  # bool
    '{"1BAD": "x"}',  # not a valid variable name
    '{"WITH SPACE": "x"}',
    '{PATH: "/custom/path"}',  # the agent inherits the host PATH
    '{ANTHROPIC_BASE_URL: "http://elsewhere"}',  # ARL owns this one
])
def test_invalid_env(env):
    text = f'agent: {{command: ["a", "{{question}}"], env: {env}}}\ncases: [{{id: c, question: q}}]'
    with pytest.raises(SuiteError) as info:
        load_suite(text)
    assert str(info.value).startswith("agent.env"), str(info.value)


def spec(code, env=()):
    return AgentSpec((PY, "-c", textwrap.dedent(code), "{question}"), 10.0, 1, env)


async def go(agent, store=None, **expect):
    return await run_repeat(Case("c1", "q", 1, Expect(no_unfinished_tools=False, **expect)), agent, repeat=1,
                            proxy_url="http://127.0.0.1:9", store=store or FakeStore([]),
                            inflight=FakeInflight([]), hmac_key=None, base_env=dict(os.environ), run_id=RUN)


async def test_agent_env_reaches_the_agent_and_arl_url_wins():
    code = "import os; print(os.environ['MY_FLAG'], os.environ['ANTHROPIC_BASE_URL'])"
    # Built in code (not from YAML), so the suite validation doesn't stop the override attempt here.
    agent = spec(code, env=(("MY_FLAG", "on"), ("ANTHROPIC_BASE_URL", "http://elsewhere")))
    r = await go(agent, answer_contains=(f"on http://127.0.0.1:9/runs/{RUN}",))
    assert r.status == "passed", r


async def test_suite_env_overrides_base_environment():
    agent = spec("import os; print(os.environ['MY_FLAG'])", env=(("MY_FLAG", "suite"),))
    r = await run_repeat(
        Case("c1", "q", 1, Expect(answer_contains=("suite",), no_unfinished_tools=False)),
        agent,
        repeat=1,
        proxy_url="http://127.0.0.1:9",
        store=FakeStore([]),
        inflight=FakeInflight([]),
        hmac_key=None,
        base_env={"MY_FLAG": "shell"},
        run_id=RUN,
    )
    assert r.status == "passed", r


async def test_missing_command_behind_a_wrapper_is_a_harness_error():
    # Exactly the incident: `env` exists, the program it should start doesn't.
    agent = AgentSpec(("env", "definitely-not-a-command-arl", "{question}"), 10.0, 1)
    r = await go(agent)
    assert r.status == "harness_error"
    assert "127" in r.error


async def test_not_executable_is_a_harness_error():
    r = await go(spec("import sys; sys.exit(126)"))
    assert r.status == "harness_error" and "126" in r.error


class StoreWithCalls(FakeStore):
    def calls_for_run(self, run_id):
        super().calls_for_run(run_id)
        return [make_record(1, run_id=run_id)]


async def test_exit_127_after_model_calls_is_a_real_crash():
    r = await go(spec("import sys; sys.exit(127)"), store=StoreWithCalls([]))
    assert r.status == "crashed"
