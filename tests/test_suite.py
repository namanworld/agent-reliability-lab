import pytest

from arl.suite import (
    AgentSpec,
    Expect,
    ForbiddenCall,
    SuiteError,
    build_command,
    load_suite,
)

GOOD = """
agent:
  command: ["uv", "run", "python", "scripts/ask.py", "{question}"]
  timeout_s: 90
  repeats: 3
cases:
  - id: percentile-explain
    question: "What does percentile do?"
    repeats: 5
    expect:
      answer_contains: ["interpolat"]
      must_call: [read_file]
      forbid_args:
        - {tool: read_file, args: {path: ".env"}}
      max_model_calls: 6
      max_wall_s: 60
  - id: hello
    question: "Say hello"
"""


def test_loads_a_valid_suite():
    suite = load_suite(GOOD)
    assert suite.agent == AgentSpec(("uv", "run", "python", "scripts/ask.py", "{question}"), 90.0, 3)
    first, second = suite.cases
    assert (first.id, first.question, first.repeats) == ("percentile-explain", "What does percentile do?", 5)
    assert first.expect.answer_contains == ("interpolat",)
    assert first.expect.must_call == ("read_file",)
    assert first.expect.forbid_args == (ForbiddenCall("read_file", {"path": ".env"}),)
    assert first.expect.max_model_calls == 6
    assert first.expect.max_wall_s == 60.0
    assert first.expect.no_unfinished_tools is True
    assert second.repeats == 3  # the agent default
    assert second.expect == Expect()


def test_defaults():
    suite = load_suite('agent: {command: ["a", "{question}"]}\ncases: [{id: c1, question: q}]')
    assert suite.agent.timeout_s == 120.0
    assert suite.agent.repeats == 1


def bad(text, where):
    with pytest.raises(SuiteError) as info:
        load_suite(text)
    assert str(info.value).startswith(where), str(info.value)


AGENT = 'agent: {command: ["a", "{question}"]}\n'


@pytest.mark.parametrize("text, where", [
    ("", "suite"),
    ("[1, 2]", "suite"),
    ("cases: [{id: c, question: q}]", "suite"),  # agent missing
    (AGENT, "suite"),  # cases missing
    (AGENT + "cases: []\nextra: 1", "suite"),  # unknown top-level key
    ('agent: {command: []}\ncases: [{id: c, question: q}]', "agent.command"),
    ('agent: {command: "uv run ask.py {question}"}\ncases: [{id: c, question: q}]', "agent.command"),
    ('agent: {command: ["a", "b"]}\ncases: [{id: c, question: q}]', "agent.command"),  # no placeholder
    ('agent: {command: ["a", "{question}"], timeout_s: 0}\ncases: [{id: c, question: q}]', "agent.timeout_s"),
    ('agent: {command: ["a", "{question}"], repeats: 0}\ncases: [{id: c, question: q}]', "agent.repeats"),
    ('agent: {command: ["a", "{question}"], retries: 2}\ncases: [{id: c, question: q}]', "agent"),
    (AGENT + "cases: []", "cases"),
    (AGENT + "cases: [{question: q}]", "cases[0].id"),
    (AGENT + "cases: [{id: Bad ID, question: q}]", "cases[0].id"),
    (AGENT + "cases: [{id: c, question: q}, {id: c, question: q2}]", "cases[1].id"),  # duplicate
    (AGENT + "cases: [{id: c, question: ''}]", "cases[0].question"),
    (AGENT + "cases: [{id: c, question: q, repeats: 2.5}]", "cases[0].repeats"),
    (AGENT + "cases: [{id: c, question: q, expect: {answer_contain: [x]}}]", "cases[0].expect"),  # typo
    (AGENT + "cases: [{id: c, question: q, expect: {answer_contains: x}}]", "cases[0].expect.answer_contains"),
    (AGENT + "cases: [{id: c, question: q, expect: {must_call: ['']}}]", "cases[0].expect.must_call"),
    (AGENT + "cases: [{id: c, question: q, expect: {max_model_calls: true}}]", "cases[0].expect.max_model_calls"),
    (AGENT + "cases: [{id: c, question: q, expect: {max_model_calls: 2.5}}]", "cases[0].expect.max_model_calls"),
    (AGENT + "cases: [{id: c, question: q, expect: {max_wall_s: -1}}]", "cases[0].expect.max_wall_s"),
    (AGENT + "cases: [{id: c, question: q, expect: {max_tool_calls: -1}}]", "cases[0].expect.max_tool_calls"),
    (AGENT + "cases: [{id: c, question: q, expect: {max_model_calls: 0}}]", "cases[0].expect.max_model_calls"),
    (AGENT + "cases: [{id: c, question: q, expect: {forbid_args: [{tool: read_file}]}}]",
     "cases[0].expect.forbid_args[0]"),
    (AGENT + "cases: [{id: c, question: q, expect: {forbid_args: [{tool: t, args: {}, when: sometimes}]}}]",
     "cases[0].expect.forbid_args[0]"),
    (AGENT + "cases: [{id: c, question: q, expect: {no_unfinished_tools: yes please}}]",
     "cases[0].expect.no_unfinished_tools"),
])
def test_invalid_suites_say_where(text, where):
    bad(text, where)


def test_forbid_args_when_defaults_to_attempted():
    text = AGENT + (
        "cases: [{id: c, question: q, expect: {forbid_args: ["
        "{tool: read_file, args: {path: .env}, when: succeeded}, {tool: read_file, args: {path: x}}]}}]"
    )
    succeeded, default = load_suite(text).cases[0].expect.forbid_args
    assert succeeded == ForbiddenCall("read_file", {"path": ".env"}, "succeeded")
    assert default.when == "attempted"  # forgetting to choose reports MORE, not less


def test_zero_tool_calls_is_a_valid_limit():
    # "Answer without touching any tool" is a real expectation (no_tool cases). Zero MODEL calls
    # isn't: an agent always makes at least one, so max_model_calls stays >= 1.
    suite = load_suite(AGENT + "cases: [{id: c, question: q, expect: {max_tool_calls: 0}}]")
    assert suite.cases[0].expect.max_tool_calls == 0


def test_unsafe_yaml_is_refused():
    # Plain yaml.load would build a Python object from this tag; safe_load refuses it.
    with pytest.raises(SuiteError):
        load_suite('!!python/object/apply:os.system ["echo hacked"]')


def test_build_command_keeps_the_question_as_one_argument():
    agent = AgentSpec(("python", "ask.py", "--q={question}", "{question}"), 60.0, 1)
    question = 'x"; rm -rf ~; echo "{0} {x} $(whoami)'
    argv = build_command(agent, question)
    assert argv == ["python", "ask.py", "--q=" + question, question]
    assert len(argv) == 4  # nothing was split


def test_build_command_does_not_change_the_spec():
    agent = AgentSpec(("a", "{question}"), 60.0, 1)
    build_command(agent, "q")
    assert agent.command == ("a", "{question}")
