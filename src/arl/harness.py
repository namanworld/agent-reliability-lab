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
    5. evidence = answer (stdout) + calls_for_run + tool_calls_for_run + process wall time
    6. run_checks(case.expect, evidence, hmac_key)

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
from arl.ids import new_ulid
from arl.proxy.inflight import InflightTracker
from arl.runner import run_base_url, run_process
from arl.store import TraceStore
from arl.suite import BASE_URL_PLACEHOLDER, AgentSpec, Case, build_command, fill

logger = logging.getLogger(__name__)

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
) -> RepeatResult:
    run_id = new_ulid() if run_id is None else run_id
    base_url = run_base_url(proxy_url, run_id)
    values = {BASE_URL_PLACEHOLDER: base_url}

    agent_env = dict(os.environ) if base_env is None else dict(base_env)
    agent_env.update({name: fill(value, values) for name, value in agent.env})
    agent_env["ANTHROPIC_BASE_URL"] = base_url
    env = agent_env
    argv = build_command(agent, case.question, base_url=base_url)

    def result(
        status: RepeatStatus,
        *,
        checks: tuple[CheckResult, ...] = (),
        proc=None,
        error: str | None = None,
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
        )

    def close_quietly() -> None:
        inflight.close(run_id)
        try:
            store.close_run(run_id, now_iso())
        except Exception:
            logger.exception("Could not close run %s during cleanup", run_id)

    try:
        proc = await run_process(argv, env, agent.timeout_s, grace_s=grace_s)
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

    try:
        store.close_run(run_id, now_iso())
        calls = store.calls_for_run(run_id)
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
            )

        if proc.outcome == "exited" and not calls:
            return result(
                "harness_error",
                proc=proc,
                error="agent exited successfully without making any model calls through the proxy",
            )

        evidence = RunEvidence(
            answer=proc.stdout,
            calls=calls,
            tool_calls=store.tool_calls_for_run(run_id),
            wall_ms=proc.wall_ms,
        )
        checks = tuple(run_checks(case.expect, evidence, hmac_key))
    except Exception as exc:  # noqa: BLE001 - report unexpected harness/check failures
        return result(
            "harness_error",
            proc=proc,
            error=f"{type(exc).__name__}: {exc}",
        )

    if proc.outcome == "timeout":
        status: RepeatStatus = "timeout"
    elif proc.outcome == "crashed":
        status = "crashed"
    else:
        status = "passed" if passed(list(checks)) else "failed"

    return result(status, checks=checks, proc=proc)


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
