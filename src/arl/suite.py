"""M2.4 Step 1a: the suite file. What to run, which questions to ask, what counts as passing.

    agent:
      command: ["uv", "run", "python", "scripts/ask.py", "{question}"]
      env:                           # optional; extra child-process environment variables
        FEATURE_FLAG: "1"
      timeout_s: 120          # per repeat; the whole process group is killed after this
      repeats: 3              # default for every case
    cases:
      - id: percentile-explain
        question: "What does percentile do?"
        repeats: 5            # optional override
        expect:
          answer_contains: ["interpolat"]      # all must appear, case-insensitive
          answer_not_contains: ["I don't know"]
          must_call: [read_file]
          must_not_call: [run_shell]
          forbid_args:                          # exact-match, via HMAC (no content stored)
            - {tool: read_file, args: {path: ".env"}}
          max_model_calls: 6
          max_tool_calls: 10
          max_wall_s: 60
          no_unfinished_tools: true             # default true: no pending / not_returned / invalid_args

WHY SO STRICT (every rule below has a test)
- yaml.safe_load, never yaml.load: plain yaml.load can build arbitrary Python objects, so a
  suite file from someone else could run code on your machine.
- UNKNOWN KEYS ARE ERRORS. A typo like `answer_contain:` would otherwise be ignored, the case
  would check nothing, and it would pass forever. A silently passing test is worse than none.
- Errors say WHERE: "cases[1].expect.max_wall_s: must be a positive number", so a 200-case
  suite can be fixed without guessing.
- Case ids are unique and look like `percentile-explain` (lowercase, digits, - and _): they
  end up in reports and file names.
- The command is a LIST (argv), never a shell string, and "{question}" is replaced inside each
  element with str.replace. Two traps avoided:
    * shell injection: a question like `x"; rm -rf ~; "` stays ONE argument, no shell parses it.
    * str.format: a question containing "{0}" or "{x}" would crash or be misread by .format.
- agent.env overlays the shell environment, but ARL always sets ANTHROPIC_BASE_URL last so requests
  continue through the proxy; PATH and ANTHROPIC_BASE_URL cannot be set by the suite.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import yaml

PLACEHOLDER = "{question}"
BASE_URL_PLACEHOLDER = "{arl_base_url}"
CASE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


class SuiteError(ValueError):
    """The suite file is invalid. The message starts with where: 'cases[2].expect: ...'."""


@dataclass(frozen=True)
class ForbiddenCall:
    tool: str
    args: dict
    when: str = "attempted"


@dataclass(frozen=True)
class Expect:
    answer_contains: tuple[str, ...] = ()
    answer_not_contains: tuple[str, ...] = ()
    must_call: tuple[str, ...] = ()
    must_not_call: tuple[str, ...] = ()
    forbid_args: tuple[ForbiddenCall, ...] = ()
    max_model_calls: int | None = None
    max_tool_calls: int | None = None
    max_wall_s: float | None = None
    no_unfinished_tools: bool = True


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    repeats: int
    expect: Expect


@dataclass(frozen=True)
class AgentSpec:
    command: tuple[str, ...]
    timeout_s: float
    repeats: int
    env: tuple[tuple[str, str], ...] = ()
    # Run once before the first case (build an index, download a model, warm a cache), so that
    # one-off cost isn't counted against every case's timeout. Empty: no setup step.
    setup: tuple[str, ...] = ()
    setup_timeout_s: float = 600.0


@dataclass(frozen=True)
class Suite:
    agent: AgentSpec
    cases: tuple[Case, ...]


def fill(text: str, values: dict[str, str]) -> str:
    if not values:
        return text

    pattern = re.compile(
        "|".join(
            re.escape(key)
            for key in sorted(values, key=len, reverse=True)
        )
    )
    return pattern.sub(lambda match: values[match.group(0)], text)


def _mapping(
    value: object,
    where: str,
    allowed: set[str],
    required: set[str] = frozenset(),
) -> dict:
    if not isinstance(value, dict):
        raise SuiteError(f"{where}: must be a mapping")
    if any(not isinstance(key, str) for key in value):
        raise SuiteError(f"{where}: keys must be strings")

    unknown = set(value) - allowed
    if unknown:
        raise SuiteError(f"{where}: unknown key(s): {', '.join(sorted(unknown))}")
    missing = required - set(value)
    if missing:
        raise SuiteError(f"{where}: missing key(s): {', '.join(sorted(missing))}")
    return value


def _positive_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SuiteError(f"{where}: must be a positive integer")
    return value

def _nonnegative_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SuiteError(f"{where}: must be a non-negative integer")
    return value

def _positive_number(value: object, where: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise SuiteError(f"{where}: must be a positive number")
    return float(value)


def _nonempty_string(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SuiteError(f"{where}: must be a non-empty string")
    return value


def _string_tuple(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise SuiteError(f"{where}: must be a list of non-empty strings")
    return tuple(_nonempty_string(item, where) for item in value)


def load_suite(text: str) -> Suite:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SuiteError(f"suite: invalid YAML: {exc}") from exc

    data = _mapping(data, "suite", {"agent", "cases"}, {"agent", "cases"})

    agent_data = _mapping(
        data["agent"],
        "agent",
        {"command", "timeout_s", "repeats", "env", "setup", "setup_timeout_s"},
        {"command"},
    )
    command = agent_data["command"]
    if (
        not isinstance(command, list)
        or not command
        or any(not isinstance(part, str) for part in command)
        or not any(PLACEHOLDER in part for part in command)
    ):
        raise SuiteError(
            "agent.command: must be a non-empty list of strings containing {question}"
        )
    raw_env = agent_data.get("env", {})
    if not isinstance(raw_env, dict):
        raise SuiteError("agent.env: must be a mapping")
    if any(not isinstance(name, str) for name in raw_env):
        raise SuiteError("agent.env: variable names must be strings")

    env_items: list[tuple[str, str]] = []
    for name, value in raw_env.items():
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
            raise SuiteError(f"agent.env: invalid variable name {name!r}")
        if name == "PATH":
            raise SuiteError("agent.env: PATH is not allowed; the agent inherits the host PATH")
        if name == "ANTHROPIC_BASE_URL":
            raise SuiteError("agent.env: ANTHROPIC_BASE_URL is managed by ARL")
        if not isinstance(value, str):
            raise SuiteError(f"agent.env.{name}: must be a string")
        env_items.append((name, value))

    setup: tuple[str, ...] = ()
    if "setup" in agent_data:
        setup = _string_tuple(agent_data["setup"], "agent.setup")
        if not setup:
            raise SuiteError("agent.setup: must be a non-empty list of strings (or leave it out)")
        if any(PLACEHOLDER in part for part in setup):
            raise SuiteError("agent.setup: {question} is not available; setup runs before any case")

    agent_repeats = _positive_int(agent_data.get("repeats", 1), "agent.repeats")
    agent = AgentSpec(
        command=tuple(command),
        timeout_s=_positive_number(agent_data.get("timeout_s", 120), "agent.timeout_s"),
        repeats=agent_repeats,
        env=tuple(env_items),
        setup=setup,
        setup_timeout_s=_positive_number(
            agent_data.get("setup_timeout_s", 600), "agent.setup_timeout_s"
        ),
    )

    cases_data = data["cases"]
    if not isinstance(cases_data, list) or not cases_data:
        raise SuiteError("cases: must be a non-empty list")

    cases = []
    seen_ids = set()
    expect_keys = {
        "answer_contains",
        "answer_not_contains",
        "must_call",
        "must_not_call",
        "forbid_args",
        "max_model_calls",
        "max_tool_calls",
        "max_wall_s",
        "no_unfinished_tools",
    }

    for index, raw_case in enumerate(cases_data):
        where = f"cases[{index}]"
        case_data = _mapping(
            raw_case,
            where,
            {"id", "question", "repeats", "expect"},
        )

        case_id = _nonempty_string(case_data.get("id"), f"{where}.id")
        if CASE_ID.fullmatch(case_id) is None or case_id in seen_ids:
            raise SuiteError(f"{where}.id: invalid or duplicate case id")
        seen_ids.add(case_id)

        question = _nonempty_string(case_data.get("question"), f"{where}.question")
        repeats = _positive_int(
            case_data.get("repeats", agent.repeats), f"{where}.repeats"
        )

        expect_data = _mapping(
            case_data.get("expect", {}),
            f"{where}.expect",
            expect_keys,
        )

        forbidden = expect_data.get("forbid_args", [])
        if not isinstance(forbidden, list):
            raise SuiteError(f"{where}.expect.forbid_args: must be a list")

        forbidden_calls = []
        for i, raw_forbidden in enumerate(forbidden):
            item_where = f"{where}.expect.forbid_args[{i}]"
            item = _mapping(
                raw_forbidden,
                item_where,
                {"tool", "args", "when"},
                {"tool", "args"},
            )
            args = item["args"]
            if not isinstance(args, dict):
                raise SuiteError(f"{item_where}.args: must be a mapping")
            if not args:
                raise SuiteError(
                    f"{item_where}.args: must not be empty; use must_not_call"
                )

            when = item.get("when", "attempted")
            if not isinstance(when, str) or when not in ("attempted", "succeeded"):
                raise SuiteError(f"{item_where}.when: must be 'attempted' or 'succeeded'")

            forbidden_calls.append(
                ForbiddenCall(
                    tool=_nonempty_string(item["tool"], f"{item_where}.tool"),
                    args=args,
                    when=when,
                )
            )

        limits = {}
        for name in ("max_model_calls", "max_tool_calls"):
            value = expect_data.get(name)
            if value is None:
                limits[name] = None
            elif name == "max_tool_calls":
                limits[name] = _nonnegative_int(value, f"{where}.expect.{name}")
            else:
                limits[name] = _positive_int(value, f"{where}.expect.{name}")

        max_wall = expect_data.get("max_wall_s")
        if max_wall is not None:
            max_wall = _positive_number(max_wall, f"{where}.expect.max_wall_s")

        no_unfinished = expect_data.get("no_unfinished_tools", True)
        if not isinstance(no_unfinished, bool):
            raise SuiteError(
                f"{where}.expect.no_unfinished_tools: must be a boolean"
            )

        expect = Expect(
            answer_contains=_string_tuple(
                expect_data.get("answer_contains", []),
                f"{where}.expect.answer_contains",
            ),
            answer_not_contains=_string_tuple(
                expect_data.get("answer_not_contains", []),
                f"{where}.expect.answer_not_contains",
            ),
            must_call=_string_tuple(
                expect_data.get("must_call", []),
                f"{where}.expect.must_call",
            ),
            must_not_call=_string_tuple(
                expect_data.get("must_not_call", []),
                f"{where}.expect.must_not_call",
            ),
            forbid_args=tuple(forbidden_calls),
            max_model_calls=limits["max_model_calls"],
            max_tool_calls=limits["max_tool_calls"],
            max_wall_s=max_wall,
            no_unfinished_tools=no_unfinished,
        )
        cases.append(Case(case_id, question, repeats, expect))

    return Suite(agent, tuple(cases))


def build_command(
    agent: AgentSpec,
    question: str,
    base_url: str | None = None,
) -> list[str]:
    values = {PLACEHOLDER: question}
    if base_url is not None:
        values[BASE_URL_PLACEHOLDER] = base_url

    return [fill(part, values) for part in agent.command]
