"""Spec for M2.4 Step 2: run_process. Each test starts a tiny Python child process."""

import os
import sys
import textwrap
import time

import pytest

from arl.runner import run_env, run_process

pytestmark = pytest.mark.anyio
PY = sys.executable


@pytest.fixture
def anyio_backend():
    return "asyncio"


def py(code: str) -> list[str]:
    return [PY, "-c", textwrap.dedent(code)]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A killed orphan may linger as a zombie until init reaps it: treat that as dead.
    try:
        with open(f"/proc/{pid}/status") as f:
            return "State:\tZ" not in f.read()
    except OSError:
        return True


def wait_dead(pid: int, seconds: float = 3.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return False


SPAWN_GRANDCHILD = """
    import subprocess, sys
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    open(sys.argv[1], "w").write(str(child.pid))
"""


async def test_normal_exit():
    r = await run_process(py("print('the answer is 42')"), dict(os.environ), timeout_s=10)
    assert r.outcome == "exited" and r.exit_code == 0
    assert r.stdout == "the answer is 42\n"
    assert not r.stdout_truncated
    assert r.wall_ms > 0


async def test_crash_keeps_the_end_of_stderr():
    code = "import sys; sys.stderr.write('x' * 10000 + 'Traceback: boom'); sys.exit(3)"
    r = await run_process(py(code), dict(os.environ), timeout_s=10, stderr_tail_bytes=100)
    assert r.outcome == "crashed" and r.exit_code == 3
    assert r.stderr_tail.endswith("Traceback: boom")
    assert len(r.stderr_tail.encode()) <= 100


async def test_timeout_kills_the_agent():
    start = time.monotonic()
    r = await run_process(py("import time; time.sleep(60)"), dict(os.environ), timeout_s=0.5, grace_s=0.5)
    assert r.outcome == "timeout"
    assert time.monotonic() - start < 5


async def test_timeout_escalates_when_sigterm_is_ignored():
    code = """
        import signal, time
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        print("ignoring SIGTERM", flush=True)
        time.sleep(60)
    """
    start = time.monotonic()
    r = await run_process(py(code), dict(os.environ), timeout_s=0.5, grace_s=0.5)
    assert r.outcome == "timeout"
    assert r.stdout == "ignoring SIGTERM\n"  # output before the kill is kept
    assert time.monotonic() - start < 5  # SIGKILL ended it after the grace period


async def test_timeout_kills_grandchildren(tmp_path):
    pidfile = tmp_path / "pid"
    code = SPAWN_GRANDCHILD + "    import time; time.sleep(60)\n"
    r = await run_process([*py(code), str(pidfile)], dict(os.environ), timeout_s=1, grace_s=0.5)
    assert r.outcome == "timeout"
    assert wait_dead(int(pidfile.read_text()))


async def test_leftover_children_are_killed_after_a_normal_exit(tmp_path):
    pidfile = tmp_path / "pid"
    r = await run_process([*py(SPAWN_GRANDCHILD), str(pidfile)], dict(os.environ), timeout_s=10)
    assert r.outcome == "exited"
    assert wait_dead(int(pidfile.read_text()))


async def test_lots_of_output_does_not_hang_and_is_capped():
    code = "import sys; sys.stdout.write('a' * 5_000_000); print('end')"
    r = await run_process(py(code), dict(os.environ), timeout_s=20, max_output_bytes=1000)
    assert r.outcome == "exited"  # not a timeout: the pipe was drained
    assert r.stdout == "a" * 1000
    assert r.stdout_truncated


async def test_invalid_utf8_is_replaced():
    code = r"import sys; sys.stdout.buffer.write(b'ok \xff\xfe done')"
    r = await run_process(py(code), dict(os.environ), timeout_s=10)
    assert r.stdout == "ok �� done"


async def test_environment_is_passed():
    env = run_env(dict(os.environ), "http://127.0.0.1:8787/", "01JDQ0000000000000000000AA")
    code = "import os; print(os.environ['ANTHROPIC_BASE_URL'])"
    r = await run_process(py(code), env, timeout_s=10)
    assert r.stdout.strip() == "http://127.0.0.1:8787/runs/01JDQ0000000000000000000AA"


async def test_missing_command_raises():
    with pytest.raises(FileNotFoundError):
        await run_process(["definitely-not-a-real-command-arl"], dict(os.environ), timeout_s=5)


def test_run_env_does_not_modify_its_input():
    base = {"PATH": "/bin"}
    env = run_env(base, "http://proxy", "RUN")
    assert base == {"PATH": "/bin"}
    assert env == {"PATH": "/bin", "ANTHROPIC_BASE_URL": "http://proxy/runs/RUN"}


async def test_grace_ends_as_soon_as_the_agent_exits():
    # Regression: the grace period used to be slept in full even when SIGTERM worked at once.
    start = time.monotonic()
    r = await run_process(py("import time; time.sleep(60)"), dict(os.environ), timeout_s=0.5, grace_s=10)
    assert r.outcome == "timeout"
    assert time.monotonic() - start < 3  # nowhere near timeout + grace (10.5 s)


async def test_cancelling_the_runner_kills_the_agent(tmp_path):
    # Regression: Ctrl-C on the runner used to leave the agent running (and calling the API).
    import asyncio

    pidfile = tmp_path / "pid"
    code = """
        import os, sys, time
        open(sys.argv[1], "w").write(str(os.getpid()))
        time.sleep(60)
    """
    task = asyncio.create_task(run_process([*py(code), str(pidfile)], dict(os.environ), timeout_s=30))
    deadline = time.monotonic() + 5
    while not pidfile.exists() and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert wait_dead(int(pidfile.read_text()))
