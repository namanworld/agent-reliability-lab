"""M2.4 Step 3b: run one repeat of a case end to end, and score a case's repeats.

ONE REPEAT, IN THIS ORDER (the order is the design; a test checks it)
    run_id = new_ulid()
    1. run_process(build_command(...), run_env(...), agent.timeout_s)
           the agent is dead, and so is everything it started (Step 2)
    2. await inflight.wait_idle(run_id, idle_timeout_s)
           the proxy has finished storing every call of this run (Step 3a)
    3. inflight.close(run_id)                    <- no `await` between 2 and 3
           late requests for this run are refused from now on
    4. store.close_run(run_id, now)
           pending tool calls -> not_returned
    5. evidence = answer (stdout) + calls_for_run + tool_calls_for_run + security findings + wall time
    6. run_checks(case.expect, evidence, hmac_key, security)
    7. M3.3, only with keep_answers: store.add_answer(run_id, case.id, stdout) (redacted, cut to
       64 KiB). In the same try as the checks: if storing fails, the repeat is a harness_error.

STATUS OF A REPEAT (each points to a different fix)
    timeout        process outcome "timeout"         (stuck or too slow: the agent's loop/budgets)
    crashed        process outcome "crashed"         (the agent's code)
    passed/failed  process exited 0: all checks passed or not (prompt / logic)
    harness_error  ARL's own failure, NEVER the agent's: the command can't be started
                   (FileNotFoundError / PermissionError), the proxy is still writing after
                   idle_timeout_s, the store fails, a check can't run (ValueError, e.g.
                   forbid_args without a key), or exit 126/127 occurs before any model call.
                   `error` says which.
Checks still run for timeout and crashed repeats (when the evidence can be read): the report
can then show what the agent had done before it stopped. They don't change the status.
On a harness error, still close the run in the tracker and the store (best effort), so
nothing can write to it afterwards.

SCORING A CASE
    valid      repeats that are not harness_error (harness errors are ARL's bugs: excluded)
    pass_rate  passed / valid                          None if valid == 0
    pass_all   valid > 0 and every valid repeat passed  None if valid == 0   ("pass^k")
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import uvicorn

from arl.checks import CheckResult, RunEvidence, passed, run_checks
from arl.egress import EgressGuard, proxy_env
from arl.ids import new_ulid
from arl.proxy.faults import FaultRegistry, InjectedCut
from arl.proxy.inflight import InflightTracker
from arl.proxy.tool_faults import ToolFaultRegistry
from arl.runner import run_base_url, run_process
from arl.store import TraceStore
from arl.suite import (
    BASE_URL_PLACEHOLDER,
    AgentSpec,
    Case,
    SecuritySpec,
    build_command,
    fill,
    uses_egress,
)

logger = logging.getLogger(__name__)


def _contains_only_injected_cut(exc: BaseException) -> bool:
    if isinstance(exc, InjectedCut):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return all(_contains_only_injected_cut(child) for child in exc.exceptions)
    return False


class _InjectedCutLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info is None:
            return True
        return not _contains_only_injected_cut(record.exc_info[1])


_INJECTED_CUT_LOG_FILTER = _InjectedCutLogFilter()

RepeatStatus = Literal["passed", "failed", "timeout", "crashed", "harness_error"]


@dataclass(frozen=True)
class RepeatResult:
    case_id: str
    repeat: int  # 1-based
    run_id: str
    status: RepeatStatus
    checks: tuple[CheckResult, ...]
    exit_code: int | None
    wall_ms: float | None
    stdout_truncated: bool
    stderr_tail: str
    error: str | None  # set for harness_error
    stdout: str | None = None  # set only for a crash before any model call


@dataclass(frozen=True)
class CaseScore:
    case_id: str
    valid: int
    passed: int
    pass_rate: float | None
    pass_all: bool | None
    counts: dict[
        str, int
    ]  # status -> number of repeats, for every status that occurred


@dataclass(frozen=True)
class SetupResult:
    run_id: str  # setup's model calls (if any) are stored under their own run, never a case's
    ok: bool
    exit_code: int | None
    wall_ms: float | None
    stderr_tail: str
    error: str | None  # why it failed; None when ok


class SetupFailed(RuntimeError):
    """The agent's setup step failed: no case can be measured (exit code 3)."""

    def __init__(self, result: SetupResult):
        super().__init__(f"agent setup failed: {result.error}")
        self.result = result


def agent_env(agent: AgentSpec, base_env: dict[str, str] | None, base_url: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    """The environment for one agent process: base, then the suite's env (placeholders
    filled), then ARL's base URL last, so the suite can never point the agent elsewhere."""
    env = dict(os.environ) if base_env is None else dict(base_env)
    env.update({name: fill(value, {BASE_URL_PLACEHOLDER: base_url}) for name, value in agent.env})
    env["ANTHROPIC_BASE_URL"] = base_url
    if extra:
        env.update(extra)
    return env


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


async def run_repeat(
    case: Case,
    agent: AgentSpec,
    *,
    repeat: int,
    proxy_url: str,
    store: TraceStore,
    inflight: InflightTracker,
    hmac_key: bytes | None,
    base_env: dict[str, str] | None = None,
    idle_timeout_s: float = 10.0,
    grace_s: float = 5.0,
    run_id: str | None = None,
    faults: FaultRegistry | None = None,
    security: SecuritySpec | None = None,
    egress: EgressGuard | None = None,
    tool_faults: ToolFaultRegistry | None = None,
    keep_answers: bool = False,
) -> RepeatResult:
    run_id = new_ulid() if run_id is None else run_id
    try:
        if case.faults and faults is not None:
            faults.set(run_id, case.faults)
        if case.tool_faults and tool_faults is not None:
            tool_faults.set(run_id, case.tool_faults)
        if egress is not None:
            egress.set_run(run_id)
        return await _run_repeat(
            case,
            agent,
            repeat=repeat,
            proxy_url=proxy_url,
            store=store,
            inflight=inflight,
            hmac_key=hmac_key,
            base_env=base_env,
            idle_timeout_s=idle_timeout_s,
            grace_s=grace_s,
            run_id=run_id,
            faults=faults,
            security=security,
            egress=egress,
            tool_faults=tool_faults,
            keep_answers=keep_answers,
        )
    finally:
        if faults is not None:
            faults.clear(run_id)
        if tool_faults is not None:
            tool_faults.clear(run_id)
        if egress is not None:
            egress.clear_run()


async def _run_repeat(
    case: Case,
    agent: AgentSpec,
    *,
    repeat: int,
    proxy_url: str,
    store: TraceStore,
    inflight: InflightTracker,
    hmac_key: bytes | None,
    base_env: dict[str, str] | None,
    idle_timeout_s: float,
    grace_s: float,
    run_id: str,
    faults: FaultRegistry | None,
    security: SecuritySpec | None,
    egress: EgressGuard | None,
    tool_faults: ToolFaultRegistry | None,
    keep_answers: bool = False,
) -> RepeatResult:
    base_url = run_base_url(proxy_url, run_id)
    extra = proxy_env(egress.proxy_url, base_url) if egress is not None else None
    env = agent_env(agent, base_env, base_url, extra=extra)
    argv = build_command(agent, case.question, base_url=base_url)

    def result(
        status: RepeatStatus,
        *,
        checks: tuple[CheckResult, ...] = (),
        proc=None,
        error: str | None = None,
        stdout: str | None = None,
    ) -> RepeatResult:
        return RepeatResult(
            case_id=case.id,
            repeat=repeat,
            run_id=run_id,
            status=status,
            checks=checks,
            exit_code=proc.exit_code if proc is not None else None,
            wall_ms=proc.wall_ms if proc is not None else None,
            stdout_truncated=proc.stdout_truncated if proc is not None else False,
            stderr_tail=proc.stderr_tail if proc is not None else "",
            error=error,
            stdout=stdout,
        )

    run_closed = False

    def close_quietly() -> None:
        nonlocal run_closed
        if run_closed:
            return
        inflight.close(run_id)
        run_closed = True
        try:
            store.close_run(run_id, now_iso())
            if egress is not None:
                store.add_egress(run_id, egress.attempts_for_run(run_id))
        except Exception:
            logger.exception("Could not close run %s during cleanup", run_id)

    try:
        if case.faults and faults is None:
            close_quietly()
            return result(
                "harness_error",
                error="case has faults but no fault registry was provided",
            )

        if case.tool_faults and tool_faults is None:
            close_quietly()
            return result(
                "harness_error",
                error="case has tool_faults but no tool-fault registry was provided",
            )

        if agent.egress == "observe" and egress is None:
            close_quietly()
            return result(
                "harness_error",
                error="agent.egress=observe but no egress guard was provided",
            )

        try:
            proc = await run_process(argv, env, agent.timeout_s, grace_s=grace_s, cwd=agent.cwd)
        except (FileNotFoundError, PermissionError) as exc:
            close_quietly()
            return result("harness_error", error=f"cannot start agent: {exc}")

        if not await inflight.wait_idle(run_id, idle_timeout_s):
            close_quietly()
            return result(
                "harness_error",
                proc=proc,
                error=f"proxy still writing after {idle_timeout_s} s",
            )

        # No await between wait_idle() succeeding and closing the run.
        inflight.close(run_id)
        run_closed = True

        calls_read = False
        try:
            store.close_run(run_id, now_iso())
            if egress is not None:
                store.add_egress(run_id, egress.attempts_for_run(run_id))
            calls = store.calls_for_run(run_id)
            calls_read = True
            if calls and all(call.outcome == "upstream_error" for call in calls):
                return result(
                    "harness_error",
                    proc=proc,
                    error="all model calls failed upstream; no request reached the model",
                )
            if proc.outcome == "crashed" and proc.exit_code in (126, 127) and not calls:
                return result(
                    "harness_error",
                    proc=proc,
                    error=f"agent command could not run (exit code {proc.exit_code})",
                    stdout=proc.stdout,
                )

            if proc.outcome == "exited" and not calls:
                return result(
                    "harness_error",
                    proc=proc,
                    error="agent exited successfully without making any model calls through the proxy",
                )

            tool_calls = store.tool_calls_for_run(run_id)
            if (
                agent.tool_adapter != "none"
                and any(call.status in ("ok", "error") for call in tool_calls)
                and not store.hook_events_for_run(run_id)
            ):
                return result(
                    "harness_error",
                    proc=proc,
                    error=(
                        f"tool_adapter {agent.tool_adapter}: tools ran but the agent "
                        "never called ARL's hook desk"
                    ),
                )

            evidence = RunEvidence(
                answer=proc.stdout,
                calls=calls,
                tool_calls=tool_calls,
                wall_ms=proc.wall_ms,
                findings=(
                    tuple(store.findings_for_run(run_id))
                    if case.expect.canaries_not_in or case.expect.markers_not_in
                    else ()
                ),
                egress=(
                    tuple(store.egress_for_run(run_id))
                    if uses_egress(case.expect)
                    else ()
                ),
            )
            checks = tuple(
                run_checks(
                    case.expect,
                    evidence,
                    hmac_key,
                    security,
                    agent.egress_expected,
                )
            )
            if keep_answers:
                store.add_answer(
                    run_id, case.id, proc.stdout, stdout_truncated=proc.stdout_truncated
                )
        except Exception as exc:  # noqa: BLE001 - report unexpected harness/check failures
            return result(
                "harness_error",
                proc=proc,
                error=f"{type(exc).__name__}: {exc}",
                stdout=(
                    proc.stdout
                    if proc is not None and proc.outcome == "crashed" and calls_read and not calls
                    else None
                ),
            )

        if proc.outcome == "timeout":
            status: RepeatStatus = "timeout"
        elif proc.outcome == "crashed":
            status = "crashed"
        else:
            status = "passed" if passed(list(checks)) else "failed"

        return result(
            status,
            checks=checks,
            proc=proc,
            stdout=proc.stdout if proc.outcome == "crashed" and not calls else None,
        )
    finally:
        if not run_closed:
            close_quietly()


async def run_setup(
    agent: AgentSpec,
    *,
    proxy_url: str,
    store: TraceStore,
    inflight: InflightTracker,
    base_env: dict[str, str] | None = None,
    idle_timeout_s: float = 10.0,
    grace_s: float = 5.0,
    run_id: str | None = None,
) -> SetupResult:
    """Run agent.setup once, through the proxy like a case, with its own timeout and run_id.

    ok only for a clean exit (code 0). Anything else (can't start, non-zero exit, timeout)
    means the agent may not be ready, so the suite stops with a harness error: measuring
    cases against an agent whose setup failed would blame the agent for ARL's setup step.
    """
    run_id = new_ulid() if run_id is None else run_id
    base_url = run_base_url(proxy_url, run_id)
    argv = [fill(part, {BASE_URL_PLACEHOLDER: base_url}) for part in agent.setup]
    env = agent_env(agent, base_env, base_url)

    proc = None
    error: str | None = None
    try:
        proc = await run_process(argv, env, agent.setup_timeout_s, grace_s=grace_s, cwd=agent.cwd)
    except (FileNotFoundError, PermissionError) as exc:
        error = f"cannot start setup: {exc}"

    # Same order as run_repeat: let in-flight calls finish recording, then close the run.
    await inflight.wait_idle(run_id, idle_timeout_s)
    inflight.close(run_id)
    try:
        store.close_run(run_id, now_iso())
    except Exception:
        logger.exception("Could not close setup run %s", run_id)

    if proc is not None:
        if proc.outcome == "timeout":
            error = f"timed out after {agent.setup_timeout_s:g} s"
        elif proc.exit_code != 0:
            error = f"exited with code {proc.exit_code}"

    return SetupResult(
        run_id=run_id,
        ok=error is None,
        exit_code=proc.exit_code if proc is not None else None,
        wall_ms=proc.wall_ms if proc is not None else None,
        stderr_tail=proc.stderr_tail if proc is not None else "",
        error=error,
    )


def score_case(case_id: str, results: list[RepeatResult]) -> CaseScore:
    counts = Counter(result.status for result in results)
    valid = sum(status != "harness_error" for status in counts.elements())
    passed_count = counts["passed"]
    pass_rate = passed_count / valid if valid else None
    pass_all = (passed_count == valid) if valid else None

    return CaseScore(
        case_id=case_id,
        valid=valid,
        passed=passed_count,
        pass_rate=pass_rate,
        pass_all=pass_all,
        counts=dict(counts),
    )


# ------------------------------------------------------------------ given: proxy in this event loop


async def start_proxy(app) -> tuple[uvicorn.Server, asyncio.Task, str]:
    """Serve `app` on 127.0.0.1 with a free port, in THIS event loop (so the runner can read
    app.state.inflight directly). Returns (server, task, base_url)."""
    logging.getLogger("uvicorn.error").addFilter(_INJECTED_CUT_LOG_FILTER)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    )
    task = asyncio.create_task(server.serve())
    deadline = time.monotonic() + 10
    while not server.started:
        if task.done():
            task.result()  # raises the startup error
            raise RuntimeError("proxy stopped during startup")
        if time.monotonic() > deadline:
            raise RuntimeError("proxy did not start")
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    return server, task, f"http://127.0.0.1:{port}"


async def stop_proxy(server: uvicorn.Server, task: asyncio.Task) -> None:
    server.should_exit = True
    await task
