"""The offline demo in one command: scripted model + ARL run + HTML report. No key, no network, $0.

    uv run python scripts/demo.py                 # locally
    docker compose run --rm demo                  # in Docker (writes ./reports/demo.html)

What happens:
1. scripts/demo_model.py starts on 127.0.0.1 (a scripted stand-in for the Claude API).
2. `arl run evals/suites/demo_offline.yaml` runs PulseAgent through ARL's proxy against it.
3. The report is written; the stand-in is stopped.

One case FAILS ON PURPOSE (percentile-where), so `arl run` exits with 1. This script prints why
and exits with arl's own code, so a CI job can't mistake the demo for a green test run.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from arl.cli import main as arl_main

SUITE = Path("evals/suites/demo_offline.yaml")


def wait_until_up(url: str, seconds: float = 15.0) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"demo model did not start at {url}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ARL's offline demo.")
    parser.add_argument("--port", type=int, default=8790, help="port for the scripted model")
    parser.add_argument("--db", type=Path, default=Path("traces/demo.db"))
    parser.add_argument("--hmac-key-file", type=Path, default=Path("traces/demo_hmac.key"))
    parser.add_argument("--report", type=Path, default=Path("reports/demo.html"))
    args = parser.parse_args()

    # Never hand a real key to anything in the demo, even by accident: the suite also sets a fake one.
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    model = subprocess.Popen(
        [sys.executable, "scripts/demo_model.py", "--port", str(args.port)], env=env
    )
    try:
        wait_until_up(f"http://127.0.0.1:{args.port}/healthz")
        code = arl_main([
            "run", str(SUITE),
            "--upstream", f"http://127.0.0.1:{args.port}",
            "--db", str(args.db),
            "--hmac-key-file", str(args.hmac_key_file),
            "--report", str(args.report),
        ])
    finally:
        model.terminate()
        model.wait(timeout=10)

    print()
    shown = args.report
    if args.report.is_absolute() and args.report.parts[:3] == ("/", "app", "reports"):
        shown = Path("reports", *args.report.parts[3:])  # Docker: the ./reports bind mount
    print(f"Report: {shown}  (open it in a browser)")
    if code == 1:
        print("Exit code 1 is expected: `percentile-where` fails on purpose (the scripted model "
              "answers without reading the code). The other three pass, two with signals.")
    return code


if __name__ == "__main__":
    sys.exit(main())
