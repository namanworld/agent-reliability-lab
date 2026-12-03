"""M2.4 Step 2: start one agent process, wait for it, and clean up everything it started.

THE THREE THINGS THAT GO WRONG WITH SUBPROCESSES (each has a test)
1. Orphans. Killing only the agent leaves its children (a shell, a test run, a sub-agent)
   running, possibly still calling the model API. Fix: start the agent in its OWN process
   group (start_new_session=True), and always signal the whole group with os.killpg.
   - on timeout: SIGTERM the group (polite: lets it flush and clean up), wait grace_s,
     then SIGKILL the group (can't be ignored).
   - after a NORMAL exit too: SIGKILL whatever is left in the group. When the agent has
     exited, the run is over; a background child that outlives it is an orphan.
   os.killpg raises ProcessLookupError when the group is already empty: that's fine, ignore it.
2. A full pipe. The OS pipe between you and the child holds only ~64 KB. If you stop reading
   (because you already have 1 MB), the child blocks forever on its next print, and you'd
   report a TIMEOUT for an agent that was just talkative. So keep READING to the end, but
   only KEEP the first max_output_bytes of stdout (and the LAST stderr_tail_bytes of stderr:
   the end of stderr is where a traceback is).
3. Bytes, not text. Output can be invalid UTF-8; decode with errors="replace" so one bad byte
   can't crash the runner.
4. asyncio's proc.wait() waits for the process to exit AND for its pipes to close. A child the
   agent left running inherited those pipes and keeps them open, so wait() hangs even though
   the agent has exited, and you'd report a timeout. (Found while testing the reference
   implementation: test_leftover_children_are_killed_after_a_normal_exit.) Detect the exit with
   proc.returncode instead: it's set as soon as the agent exits. Poll it (e.g. every 20 ms) until
   it's not None or the deadline passes; THEN kill the group, and only then await proc.wait().

macOS and Linux only (process groups work differently on Windows).

YOUR TASK
Implement run_process (and the small helpers you want). Run:
    uv run pytest tests/test_runner_process.py -v
HINTS
- asyncio.create_subprocess_exec(*argv, stdin=DEVNULL, stdout=PIPE, stderr=PIPE, env=env,
  start_new_session=True). With start_new_session the group id equals proc.pid.
- Read both pipes concurrently (two tasks), each reading chunks with `await stream.read(65536)`
  until b"" (end of file).
- Don't use asyncio.wait_for(proc.wait(), ...) to detect the exit (trap 4).
- After killing, still await proc.wait() and the two reader tasks, so nothing is left running.
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
from dataclasses import dataclass
from typing import Literal

ProcessOutcome = Literal["exited", "crashed", "timeout"]


@dataclass(frozen=True)
class ProcessResult:
    outcome: ProcessOutcome  # exited: code 0; crashed: other code or killed by a signal; timeout
    exit_code: (
        int | None
    )  # as asyncio reports it: negative = killed by that signal number
    stdout: str  # first max_output_bytes, decoded with errors="replace"
    stdout_truncated: bool  # True if more stdout was produced than kept
    stderr_tail: str  # last stderr_tail_bytes, decoded with errors="replace"
    wall_ms: float  # start to exit (including any kill and grace time)


async def wait_exit(proc: asyncio.subprocess.Process, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while proc.returncode is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(0.02, remaining))
    return proc.returncode is not None


async def _read_stdout(stream: asyncio.StreamReader, limit: int) -> tuple[bytes, bool]:
    kept = bytearray()
    truncated = False

    while chunk := await stream.read(65536):
        remaining = limit - len(kept)
        if remaining > 0:
            kept.extend(chunk[:remaining])
        if len(chunk) > remaining:
            truncated = True

    return bytes(kept), truncated


async def _read_stderr_tail(stream: asyncio.StreamReader, limit: int) -> bytes:
    tail = bytearray()

    while chunk := await stream.read(65536):
        if limit == 0:
            tail.clear()
            continue
        tail.extend(chunk)
        if len(tail) > limit:
            del tail[:-limit]

    return bytes(tail)


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def run_base_url(proxy_url: str, run_id: str) -> str:
    return f"{proxy_url.rstrip('/')}/runs/{run_id}"


def run_env(base: dict[str, str], proxy_url: str, run_id: str) -> dict[str, str]:
    env = dict(base)
    env["ANTHROPIC_BASE_URL"] = run_base_url(proxy_url, run_id)
    return env


async def run_process(
    argv: list[str],
    env: dict[str, str],
    timeout_s: float,
    *,
    grace_s: float = 5.0,
    max_output_bytes: int = 1_000_000,
    stderr_tail_bytes: int = 4_096,
) -> ProcessResult:
    if timeout_s < 0 or grace_s < 0:
        raise ValueError("timeout_s and grace_s must be non-negative")
    if max_output_bytes < 0 or stderr_tail_bytes < 0:
        raise ValueError("output byte limits must be non-negative")

    started = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None

    stdout_task = asyncio.create_task(_read_stdout(proc.stdout, max_output_bytes))
    stderr_task = asyncio.create_task(_read_stderr_tail(proc.stderr, stderr_tail_bytes))

    try:
        timed_out = not await wait_exit(proc, timeout_s)
        if timed_out:
            _signal_group(proc.pid, signal.SIGTERM)
            await wait_exit(proc, grace_s)

        _signal_group(proc.pid, signal.SIGKILL)
        await proc.wait()
        finished = time.monotonic()

        stdout_bytes, stdout_truncated = await stdout_task
        stderr_bytes = await stderr_task

        exit_code = proc.returncode
        if timed_out:
            outcome: ProcessOutcome = "timeout"
        elif exit_code == 0:
            outcome = "exited"
        else:
            outcome = "crashed"

        return ProcessResult(
            outcome=outcome,
            exit_code=exit_code,
            stdout=stdout_bytes.decode("utf-8", errors="replace"),
            stdout_truncated=stdout_truncated,
            stderr_tail=stderr_bytes.decode("utf-8", errors="replace"),
            wall_ms=(finished - started) * 1000,
        )
    finally:

        async def cleanup() -> None:
            _signal_group(proc.pid, signal.SIGKILL)
            await proc.wait()

            stdout_task.cancel()
            stderr_task.cancel()
            await asyncio.gather(
                stdout_task,
                stderr_task,
                return_exceptions=True,
            )

        cleanup_task = asyncio.create_task(cleanup())
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            await asyncio.shield(cleanup_task)
            raise
