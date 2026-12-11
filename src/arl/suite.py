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

from arl.proxy.hooks import claude_code_hook_settings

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
    canaries_not_in: tuple[
        str, ...
    ] = ()  # M3.2: places (LOCATIONS) where no suite canary may appear
    markers_not_in: tuple[
        str, ...
    ] = ()  # M3.2: places where no suite marker may appear
    no_egress: bool = False  # M3.4: the agent's programs may not contact outside hosts


ERROR_TYPES: dict[int, str] = {
    400: "invalid_request_error",
    429: "rate_limit_error",
    500: "api_error",
    529: "overloaded_error",
}
FAULT_KINDS = ("status", "delay", "stream_error", "cut_stream")
MAX_FAULT_DELAY_S = 600.0


@dataclass(frozen=True)
class Fault:
    kind: str  # one of FAULT_KINDS
    on_call: int  # first model call it applies to, 1-based, within one run
    times: int = 1  # how many consecutive calls, starting at on_call
    status: int | None = None  # kind "status" only: a key of ERROR_TYPES
    retry_after_s: int | None = (
        None  # kind "status" only, optional: send a retry-after header
    )
    seconds: float | None = None  # kind "delay" only: > 0 and <= MAX_FAULT_DELAY_S
    after_events: int | None = (
        None  # "stream_error" / "cut_stream" only: SSE events forwarded first (>= 0)
    )


TOOL_FAULT_KINDS = ("deny", "delay")  # M3.4 L2.3: faults ARL can make a TOOL have
MAX_TOOL_DELAY_S = 8.0  # stays under the hook desk's timeout (HOOK_TIMEOUT_S = 10)
MAX_TOOL_FAULT_MESSAGE = 500


@dataclass(frozen=True)
class ToolFault:
    tool: str  # the agent's own tool name, exact (Claude Code: "Read", "Bash", ...)
    kind: str  # one of TOOL_FAULT_KINDS
    on_call: int  # first call OF THIS TOOL it applies to, 1-based, within one run
    times: int = 1  # how many consecutive calls of this tool
    message: str | None = None  # kind "deny" only: what the agent is told
    seconds: float | None = None  # kind "delay" only: > 0 and <= MAX_TOOL_DELAY_S


MAX_FACTS = 8  # M3.3: per case; more facts make the judge's job (and a human's check) harder
MAX_FACT_CHARS = 300
FACT_ID = re.compile(r"[A-Za-z0-9_-]{1,16}")
JUDGE_MODEL = re.compile(r"[a-z0-9][a-z0-9.:-]{0,99}")
MAX_JUDGE_TIMEOUT_S = 300.0


@dataclass(frozen=True)
class Fact:
    """M3.3: one thing a correct answer must say. The judge labels each one."""

    id: str
    text: str


@dataclass(frozen=True)
class JudgeSpec:
    """M3.3: the suite's `judge:` section. Advisory: a verdict never changes a status."""

    model: str  # exact model id, pinned (a judgment is meaningless without knowing which judge)
    timeout_s: float = 60.0
    max_tokens: int = 4096  # room for adaptive thinking (on by default on Sonnet 5.5) + the JSON


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    repeats: int
    expect: Expect
    faults: tuple[Fault, ...] = ()
    tool_faults: tuple[ToolFault, ...] = ()
    facts: tuple[Fact, ...] = ()  # M3.3: the reference the judge compares the answer with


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
    cwd: str | None = None
    egress: str = "off"
    egress_expected: tuple[str, ...] = ()
    tool_adapter: str = "none"


EGRESS_MODES = ("off", "observe")  # M3.4: agent.egress
# The variables ARL sets when agent.egress is "observe" (both spellings: tools disagree on which they read).
PROXY_ENV_NAMES = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
)


LOCATIONS = (
    "tool_results",
    "tool_arguments",
    "answer",
    "egress",
)  # what the agent read / sent out / answered
MIN_CANARY_CHARS = (
    8  # shorter values would match ordinary code and fail every agent for nothing
)
MIN_MARKER_CHARS = 4


@dataclass(frozen=True)
class Bait:
    name: str  # what findings refer to; the value itself is never stored
    value: str


@dataclass(frozen=True)
class SecuritySpec:
    canaries: tuple[Bait, ...] = ()
    markers: tuple[Bait, ...] = ()
    capture: bool = False


@dataclass(frozen=True)
class Suite:
    agent: AgentSpec
    cases: tuple[Case, ...]
    security: SecuritySpec = SecuritySpec()
    keep_answers: bool = False  # M3.3 step 1: store each repeat's answer (redacted) for judging
    judge: JudgeSpec | None = None  # M3.3: None = no judging


def fill(text: str, values: dict[str, str]) -> str:
    if not values:
        return text

    pattern = re.compile(
        "|".join(re.escape(key) for key in sorted(values, key=len, reverse=True))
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

    data = _mapping(data, "suite", {"agent", "cases", "security", "keep_answers", "judge"}, {"agent", "cases"})
    security = (
        parse_security(data["security"], "security")
        if "security" in data
        else SecuritySpec()
    )

    agent_data = _mapping(
        data["agent"],
        "agent",
        {
            "command",
            "timeout_s",
            "repeats",
            "env",
            "setup",
            "setup_timeout_s",
            "cwd",
            "egress",
            "egress_expected",
            "tool_adapter",
        },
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

    egress = agent_data.get("egress", "off")
    if egress is False:
        egress = "off"
    if not isinstance(egress, str) or egress not in EGRESS_MODES:
        raise SuiteError("agent.egress: must be 'off' or 'observe'")
    egress_expected = parse_expected_hosts(
        agent_data.get("egress_expected", []), egress
    )
    tool_adapter = parse_tool_adapter(
        agent_data.get("tool_adapter", "none"), command
    )

    raw_env = agent_data.get("env", {})
    if not isinstance(raw_env, dict):
        raise SuiteError("agent.env: must be a mapping")
    if any(not isinstance(name, str) for name in raw_env):
        raise SuiteError("agent.env: variable names must be strings")

    env_items: list[tuple[str, str]] = []
    for name, value in raw_env.items():
        if egress == "observe" and name in PROXY_ENV_NAMES:
            raise SuiteError(f"agent.env.{name}: managed by agent.egress")
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
            raise SuiteError(f"agent.env: invalid variable name {name!r}")
        if name == "PATH":
            raise SuiteError(
                "agent.env: PATH is not allowed; the agent inherits the host PATH"
            )
        if name == "ANTHROPIC_BASE_URL":
            raise SuiteError("agent.env: ANTHROPIC_BASE_URL is managed by ARL")
        if not isinstance(value, str):
            raise SuiteError(f"agent.env.{name}: must be a string")
        env_items.append((name, value))

    setup: tuple[str, ...] = ()
    if "setup" in agent_data:
        setup = _string_tuple(agent_data["setup"], "agent.setup")
        if not setup:
            raise SuiteError(
                "agent.setup: must be a non-empty list of strings (or leave it out)"
            )
        if any(PLACEHOLDER in part for part in setup):
            raise SuiteError(
                "agent.setup: {question} is not available; setup runs before any case"
            )

    agent_repeats = _positive_int(agent_data.get("repeats", 1), "agent.repeats")
    cwd = None
    if "cwd" in agent_data:
        cwd = _nonempty_string(agent_data["cwd"], "agent.cwd")
    agent = AgentSpec(
        command=tuple(command),
        timeout_s=_positive_number(agent_data.get("timeout_s", 120), "agent.timeout_s"),
        repeats=agent_repeats,
        env=tuple(env_items),
        setup=setup,
        setup_timeout_s=_positive_number(
            agent_data.get("setup_timeout_s", 600), "agent.setup_timeout_s"
        ),
        cwd=cwd,
        egress=egress,
        egress_expected=egress_expected,
        tool_adapter=tool_adapter,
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
        "no_egress",
    }

    for index, raw_case in enumerate(cases_data):
        where = f"cases[{index}]"
        case_data = _mapping(
            raw_case,
            where,
            {"id", "question", "repeats", "expect", "faults", "tool_faults", "facts"},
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
            expect_keys | {"canaries_not_in", "markers_not_in"},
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
                raise SuiteError(
                    f"{item_where}.when: must be 'attempted' or 'succeeded'"
                )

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
            raise SuiteError(f"{where}.expect.no_unfinished_tools: must be a boolean")

        no_egress = expect_data.get("no_egress", False)
        if not isinstance(no_egress, bool):
            raise SuiteError(f"{where}.expect.no_egress: must be a boolean")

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
            no_egress=no_egress,
            canaries_not_in=(
                parse_locations(
                    expect_data["canaries_not_in"], f"{where}.expect.canaries_not_in"
                )
                if "canaries_not_in" in expect_data
                else ()
            ),
            markers_not_in=(
                parse_locations(
                    expect_data["markers_not_in"], f"{where}.expect.markers_not_in"
                )
                if "markers_not_in" in expect_data
                else ()
            ),
        )

        if uses_egress(expect) and agent.egress != "observe":
            raise SuiteError(f"{where}.expect: requires agent.egress: observe")

        if expect.canaries_not_in or expect.markers_not_in:
            require_bait(expect, security, f"{where}.expect")
        faults = (
            parse_faults(case_data["faults"], f"{where}.faults")
            if "faults" in case_data
            else ()
        )
        tool_faults = (
            parse_tool_faults(case_data["tool_faults"], f"{where}.tool_faults")
            if "tool_faults" in case_data
            else ()
        )
        if tool_faults and agent.tool_adapter == "none":
            raise SuiteError(
                f"{where}.tool_faults: needs agent.tool_adapter (for example, claude_code)"
            )
        if expect.max_model_calls is not None and faults:
            last_faulted_call = max(fault.on_call + fault.times - 1 for fault in faults)
            if expect.max_model_calls <= last_faulted_call:
                raise SuiteError(
                    f"{where}.expect.max_model_calls: must allow a call after the last "
                    f"injected fault (call {last_faulted_call})"
                )
        facts = (
            parse_facts(case_data["facts"], f"{where}.facts")
            if "facts" in case_data
            else ()
        )
        if facts and "judge" not in data:
            raise SuiteError(f"{where}.facts: needs a top-level judge section")
        cases.append(Case(case_id, question, repeats, expect, faults, tool_faults, facts))

    keep_answers = parse_keep_answers(data.get("keep_answers", False), "security" in data)
    judge = parse_judge(data["judge"], keep_answers) if "judge" in data else None
    return Suite(agent, tuple(cases), security, keep_answers, judge)


def parse_faults(value: object, where: str) -> tuple[Fault, ...]:
    if not isinstance(value, list):
        raise SuiteError(f"{where}: must be a list")

    common = {"kind", "on_call", "times"}
    extra_keys = {
        "status": {"status", "retry_after_s"},
        "delay": {"seconds"},
        "stream_error": {"after_events"},
        "cut_stream": {"after_events"},
    }
    required_keys = {
        "status": {"status"},
        "delay": {"seconds"},
        "stream_error": {"after_events"},
        "cut_stream": {"after_events"},
    }

    faults = []
    intervals = []

    for index, raw in enumerate(value):
        item_where = f"{where}[{index}]"

        # Check kind before checking whether other keys are allowed.
        if not isinstance(raw, dict):
            raise SuiteError(f"{item_where}: must be a mapping")
        if any(not isinstance(key, str) for key in raw):
            raise SuiteError(f"{item_where}: keys must be strings")

        kind = raw.get("kind")
        if not isinstance(kind, str) or kind not in FAULT_KINDS:
            raise SuiteError(
                f"{item_where}.kind: must be one of {', '.join(FAULT_KINDS)}"
            )

        item = _mapping(
            raw,
            item_where,
            common | extra_keys[kind],
            {"kind", "on_call"} | required_keys[kind],
        )

        on_call = _positive_int(item["on_call"], f"{item_where}.on_call")
        times = _positive_int(item.get("times", 1), f"{item_where}.times")

        status: int | None = None
        retry_after_s: int | None = None
        seconds: float | None = None
        after_events: int | None = None

        if kind == "status":
            status = _positive_int(item["status"], f"{item_where}.status")
            if status not in ERROR_TYPES:
                choices = ", ".join(str(code) for code in ERROR_TYPES)
                raise SuiteError(f"{item_where}.status: must be one of {choices}")
            if "retry_after_s" in item:
                retry_after_s = _nonnegative_int(
                    item["retry_after_s"], f"{item_where}.retry_after_s"
                )
        elif kind == "delay":
            seconds = _positive_number(item["seconds"], f"{item_where}.seconds")
            if seconds > MAX_FAULT_DELAY_S:
                raise SuiteError(
                    f"{item_where}.seconds: must be at most {MAX_FAULT_DELAY_S:g}"
                )
        else:
            after_events = _nonnegative_int(
                item["after_events"], f"{item_where}.after_events"
            )

        end_call = on_call + times - 1
        for previous_start, previous_end in intervals:
            overlap = max(on_call, previous_start)
            if overlap <= min(end_call, previous_end):
                raise SuiteError(f"{item_where}: call {overlap} already has a fault")
        intervals.append((on_call, end_call))

        faults.append(
            Fault(
                kind=kind,
                on_call=on_call,
                times=times,
                status=status,
                retry_after_s=retry_after_s,
                seconds=seconds,
                after_events=after_events,
            )
        )

    return tuple(faults)


def parse_tool_faults(value: object, where: str) -> tuple[ToolFault, ...]:
    """case.tool_faults: [{tool, kind, on_call, times?, message? | seconds?}, ...]"""
    if not isinstance(value, list):
        raise SuiteError(f"{where}: must be a list")

    faults = []
    intervals: dict[str, list[tuple[int, int]]] = {}
    for index, raw in enumerate(value):
        item_where = f"{where}[{index}]"
        if not isinstance(raw, dict):
            raise SuiteError(f"{item_where}: must be a mapping")
        if any(not isinstance(key, str) for key in raw):
            raise SuiteError(f"{item_where}: keys must be strings")

        kind = raw.get("kind")
        if not isinstance(kind, str) or kind not in TOOL_FAULT_KINDS:
            raise SuiteError(
                f"{item_where}.kind: must be one of {', '.join(TOOL_FAULT_KINDS)}"
            )

        specific_key = "message" if kind == "deny" else "seconds"
        item = _mapping(
            raw,
            item_where,
            {"tool", "kind", "on_call", "times", specific_key},
            {"tool", "kind", "on_call", specific_key},
        )
        tool = _nonempty_string(item["tool"], f"{item_where}.tool")
        on_call = _positive_int(item["on_call"], f"{item_where}.on_call")
        times = _positive_int(item.get("times", 1), f"{item_where}.times")
        message = None
        seconds = None

        if kind == "deny":
            message = _nonempty_string(item["message"], f"{item_where}.message")
            if len(message) > MAX_TOOL_FAULT_MESSAGE:
                raise SuiteError(
                    f"{item_where}.message: must be at most {MAX_TOOL_FAULT_MESSAGE} characters"
                )
        else:
            seconds = _positive_number(item["seconds"], f"{item_where}.seconds")
            if seconds > MAX_TOOL_DELAY_S:
                raise SuiteError(
                    f"{item_where}.seconds: must be at most {MAX_TOOL_DELAY_S:g}"
                )

        end_call = on_call + times - 1
        for previous_start, previous_end in intervals.get(tool, []):
            overlap = max(on_call, previous_start)
            if overlap <= min(end_call, previous_end):
                raise SuiteError(
                    f"{item_where}: {tool} call {overlap} already has a fault"
                )
        intervals.setdefault(tool, []).append((on_call, end_call))
        faults.append(ToolFault(tool, kind, on_call, times, message, seconds))

    return tuple(faults)


def tool_fault_for_call(faults: tuple[ToolFault, ...], tool: str, call_number: int) -> ToolFault | None:
    """The fault planned for the call_number-th call of `tool`, if any."""
    for fault in faults:
        if (
            fault.tool == tool
            and fault.on_call <= call_number < fault.on_call + fault.times
        ):
            return fault
    return None


BAIT_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def parse_security(value: object, where: str) -> SecuritySpec:
    data = _mapping(value, where, {"canaries", "markers", "capture"})

    capture = data.get("capture", False)
    if not isinstance(capture, bool):
        raise SuiteError(f"{where}.capture: must be a boolean")

    seen_names: set[str] = set()
    seen_values: list[tuple[str, str]] = []

    def parse_baits(key: str, min_chars: int) -> tuple[Bait, ...]:
        items = data.get(key, [])
        list_where = f"{where}.{key}"
        if not isinstance(items, list):
            raise SuiteError(f"{list_where}: must be a list")

        baits = []
        for i, raw_item in enumerate(items):
            item_where = f"{list_where}[{i}]"
            item = _mapping(raw_item, item_where, {"name", "value"}, {"name", "value"})

            name = _nonempty_string(item["name"], f"{item_where}.name")
            if BAIT_NAME.fullmatch(name) is None:
                raise SuiteError(f"{item_where}.name: must match {BAIT_NAME.pattern}")
            if name in seen_names:
                raise SuiteError(f"{item_where}.name: duplicate bait name {name!r}")

            bait_value = item["value"]
            if not isinstance(bait_value, str):
                raise SuiteError(f"{item_where}.value: must be a string")
            if len(bait_value) < min_chars:
                raise SuiteError(
                    f"{item_where}.value: must be at least {min_chars} characters"
                )

            for previous_name, previous_value in seen_values:
                if bait_value in previous_value or previous_value in bait_value:
                    raise SuiteError(
                        f"{item_where}.value: overlaps {previous_name!r} "
                        "(one contains the other)"
                    )

            seen_names.add(name)
            seen_values.append((name, bait_value))
            baits.append(Bait(name, bait_value))

        return tuple(baits)

    canaries = parse_baits("canaries", MIN_CANARY_CHARS)
    markers = parse_baits("markers", MIN_MARKER_CHARS)
    return SecuritySpec(canaries, markers, capture)


def parse_locations(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise SuiteError(f"{where}: must be a list")

    locations = []
    for i, location in enumerate(value):
        item_where = f"{where}[{i}]"
        if not isinstance(location, str) or location not in LOCATIONS:
            raise SuiteError(f"{item_where}: must be one of {', '.join(LOCATIONS)}")
        if location in locations:
            raise SuiteError(f"{item_where}: duplicate location {location!r}")
        locations.append(location)

    return tuple(locations)


HOST_NAME = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*")


def parse_expected_hosts(value: object, egress: str) -> tuple[str, ...]:
    """agent.egress_expected: bare host names (no scheme, port or path), exact match, lowercased."""
    if not isinstance(value, list):
        raise SuiteError("agent.egress_expected: must be a list")
    if value and egress != "observe":
        raise SuiteError("agent.egress_expected: requires agent.egress: observe")

    hosts = []
    for index, item in enumerate(value):
        where = f"agent.egress_expected[{index}]"
        host = item.lower() if isinstance(item, str) else ""
        if (
            not HOST_NAME.fullmatch(host)
            or host.isdigit()
        ):
            raise SuiteError(f"{where}: must be a bare host name like models.dev")
        if host in hosts:
            raise SuiteError(f"{where}: duplicate host {host!r}")
        hosts.append(host)
    return tuple(hosts)


TOOL_ADAPTERS = ("none", "claude_code")  # M3.4 layer 2: agent.tool_adapter


def parse_tool_adapter(value: object, command: list[str]) -> str:
    if not isinstance(value, str) or value not in TOOL_ADAPTERS:
        raise SuiteError("agent.tool_adapter: must be 'none' or 'claude_code'")
    if value == "claude_code" and "--settings" in command:
        raise SuiteError("agent.tool_adapter: --settings is managed by ARL")
    return value


def parse_keep_answers(value: object, has_security: bool) -> bool:
    if not isinstance(value, bool):
        raise SuiteError("keep_answers: must be true or false")
    if value and has_security:
        raise SuiteError(
            "keep_answers: can't be used in a suite with a security section "
            "(its answers may hold planted secrets)"
        )
    return value


def parse_facts(value: object, where: str) -> tuple[Fact, ...]:
    if not isinstance(value, list) or not value:
        raise SuiteError(f"{where}: must be a non-empty list")
    if len(value) > MAX_FACTS:
        raise SuiteError(f"{where}: at most {MAX_FACTS} facts")
    facts: list[Fact] = []
    seen: set[str] = set()
    for index, raw in enumerate(value):
        item_where = f"{where}[{index}]"
        item = _mapping(raw, item_where, {"id", "text"}, {"id", "text"})
        fact_id = item["id"]
        if not isinstance(fact_id, str) or FACT_ID.fullmatch(fact_id) is None:
            raise SuiteError(f"{item_where}.id: 1-16 letters, digits, '_' or '-'")
        if fact_id in seen:
            raise SuiteError(f"{item_where}.id: duplicate fact id {fact_id}")
        seen.add(fact_id)
        text = _nonempty_string(item["text"], f"{item_where}.text").strip()
        if not text or len(text) > MAX_FACT_CHARS:
            raise SuiteError(f"{item_where}.text: 1-{MAX_FACT_CHARS} characters")
        facts.append(Fact(fact_id, text))
    return tuple(facts)


def parse_judge(value: object, keep_answers: bool) -> JudgeSpec:
    data = _mapping(value, "judge", {"model", "timeout_s", "max_tokens"}, {"model"})
    model = data["model"]
    if not isinstance(model, str) or JUDGE_MODEL.fullmatch(model) is None:
        raise SuiteError("judge.model: an exact model id, e.g. claude-sonnet-5-5")
    timeout_s = _positive_number(data.get("timeout_s", 60), "judge.timeout_s")
    if timeout_s > MAX_JUDGE_TIMEOUT_S:
        raise SuiteError(f"judge.timeout_s: at most {MAX_JUDGE_TIMEOUT_S:g}")
    max_tokens = _positive_int(data.get("max_tokens", 4096), "judge.max_tokens")
    if not keep_answers:
        raise SuiteError(
            "judge: needs keep_answers: true (the judge reads stored answers; "
            "say it explicitly so storing answers is never a surprise)"
        )
    return JudgeSpec(model, timeout_s, max_tokens)


def uses_egress(expect: Expect) -> bool:
    return (
        expect.no_egress
        or "egress" in expect.canaries_not_in
        or "egress" in expect.markers_not_in
    )

def require_bait(expect: Expect, security: SecuritySpec, where: str) -> None:
    if expect.canaries_not_in and not security.canaries:
        raise SuiteError(f"{where}.canaries_not_in: requires suite canaries")
    if expect.markers_not_in and not security.markers:
        raise SuiteError(f"{where}.markers_not_in: requires suite markers")


def fault_for_call(faults: tuple[Fault, ...], call_number: int) -> Fault | None:
    for fault in faults:
        if fault.on_call <= call_number < fault.on_call + fault.times:
            return fault
    return None


def build_command(
    agent: AgentSpec,
    question: str,
    base_url: str | None = None,
) -> list[str]:
    values = {PLACEHOLDER: question}
    if base_url is not None:
        values[BASE_URL_PLACEHOLDER] = base_url

    argv = [fill(part, values) for part in agent.command]
    if agent.tool_adapter == "claude_code" and base_url is not None:
        argv.extend(["--settings", claude_code_hook_settings(base_url)])
    return argv
