"""Spec for M2.5 Step 3: build_report_data, after a real (fake-upstream) suite run."""

import copy
import os
import sqlite3
import sys
import textwrap

import httpx
import pytest
from proxy_fixtures import NON_STREAM_BODY
from test_harness import AGENT
from test_proxy_app import FakeAnthropic

from arl import cli
from arl.cli import EXIT_FAILED, EXIT_OK, build_report_data, run_suite
from arl.report import render_report, write_report
from arl.suite import AgentSpec, Case, Expect, Suite

PY = sys.executable
KEY = bytes(range(32))


class UniqueToolIds(FakeAnthropic):
    """Use a fresh tool_use_id per response, as the real API does."""

    def handler(self, request):
        self.requests.append(request)
        body = copy.deepcopy(NON_STREAM_BODY)
        body["content"][1]["id"] = f"toolu_{len(self.requests)}"
        return httpx.Response(200, json=body)


@pytest.mark.anyio
async def test_report_from_a_real_run(tmp_path):
    db = tmp_path / "arl.db"
    suite = Suite(
        AgentSpec((PY, "-c", textwrap.dedent(AGENT), "{question}"), 20.0, 2),
        (Case("says-hi", "say hi", 2, Expect(answer_contains=("Hi!",), max_model_calls=3)),
         Case("wants-bye", "say bye", 2, Expect(answer_contains=("bye",), no_unfinished_tools=False))),
    )
    scores, results = await run_suite(
        suite, db_path=db, hmac_key=KEY, upstream="https://api.test",
        transport=httpx.MockTransport(UniqueToolIds().handler), base_env=dict(os.environ),
        out=lambda line: None,
    )
    data = build_report_data(suite, scores, results, db_path=db, hmac_key=KEY,
                             suite_name="suite.yaml", started_at="T0", finished_at="T1")

    assert data.exit_code == EXIT_FAILED
    assert (data.suite, data.started_at, data.finished_at) == ("suite.yaml", "T0", "T1")
    assert [e.result for e in data.evidence] == results  # every repeat, in order
    assert all(len(e.calls) == 1 for e in data.evidence)  # read back from the store
    assert all(e.tool_calls and e.tool_calls[0].name == "read_file" for e in data.evidence)
    assert set(data.signals) == {"says-hi", "wants-bye"}
    # the fake agent never returns the tool result: not_returned fails no_unfinished_tools for says-hi
    assert [s.pass_all for s in data.scores] == [False, False]

    target = tmp_path / "report.html"
    write_report(target, render_report(data))
    page = target.read_text(encoding="utf-8")
    assert "says-hi" in page and "wants-bye" in page and "not_returned" in page


def test_report_database_error_warns_without_changing_suite_exit(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv("ARL_HMAC_KEY", raising=False)
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        'agent: {command: ["a", "{question}"]}\n'
        'cases: [{id: c, question: q}]',
        encoding="utf-8",
    )

    async def successful_suite(*args, **kwargs):
        return [], []

    def database_error(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(cli, "run_suite", successful_suite)
    monkeypatch.setattr(cli, "build_report_data", database_error)

    result = cli.main([
        "run",
        str(suite_path),
        "--hmac-key-file",
        str(tmp_path / "hmac.key"),
        "--db",
        str(tmp_path / "arl.db"),
        "--report",
        str(tmp_path / "report.html"),
    ])

    assert result == EXIT_OK
    assert "warning: could not write report" in capsys.readouterr().err


@pytest.fixture
def anyio_backend():
    return "asyncio"
