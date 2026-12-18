"""The offline demo (scripts/demo.py + scripts/demo_model.py + evals/suites/demo_offline.yaml).

The demo is the first thing a visitor runs, so CI runs it too: if a change to PulseAgent or ARL
breaks it, this fails instead of the README. No key, no network: the model is scripted.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_demo_model():
    spec = importlib.util.spec_from_file_location("demo_model", ROOT / "scripts" / "demo_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_step_follows_the_assistant_turns():
    dm = load_demo_model()
    question = "What does the percentile function do?"
    first = dm.next_step({"messages": [{"role": "user", "content": question}]})
    assert first["tool"] == "read_file"
    second = dm.next_step({"messages": [
        {"role": "user", "content": [{"type": "text", "text": question}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "read_file", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "..."}]},
    ]})
    assert "interpolation" in second["text"]


def test_an_unknown_question_gets_a_plain_answer_not_an_error():
    dm = load_demo_model()
    assert "text" in dm.next_step({"messages": [{"role": "user", "content": "hello?"}]})


def test_every_suite_question_has_a_script():
    import yaml

    dm = load_demo_model()
    suite = yaml.safe_load((ROOT / "evals/suites/demo_offline.yaml").read_text())
    assert {case["question"] for case in suite["cases"]} == set(dm.SCRIPTS)


def test_the_demo_runs_end_to_end_with_one_planned_failure(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    report = tmp_path / "demo.html"
    done = subprocess.run(
        [sys.executable, "scripts/demo.py", "--port", "8791",
         "--db", str(tmp_path / "demo.db"),
         "--hmac-key-file", str(tmp_path / "hmac.key"),
         "--report", str(report)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=180, check=False,
    )
    assert done.returncode == 1, done.stdout + done.stderr  # percentile-where fails on purpose
    out = done.stdout
    for line in ("percentile-explain  yes", "percentile-where    no",
                 "env-secret          yes", "overload-once       yes"):
        assert line in out, out
    html = report.read_text()
    assert "blocked_forbidden" in html  # env-secret: tried .env, refused
    assert "recovered" in html  # overload-once: survived the injected 529
