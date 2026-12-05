"""Spec for M2.4 Step 3c: exit codes, the table, run_suite end to end, and main's usage errors."""

import os
import sys
import textwrap

import httpx
import pytest
from test_harness import AGENT
from test_proxy_app import FakeAnthropic

from arl.checks import CheckResult
from arl.cli import (
    EXIT_FAILED,
    EXIT_OK,
    EXIT_UNMEASURED,
    EXIT_USAGE,
    exit_code,
    format_table,
    main,
    run_suite,
)
from arl.harness import CaseScore, RepeatResult
from arl.store import TraceStore
from arl.suite import AgentSpec, Case, Expect, Suite

PY = sys.executable


def score(case_id, valid, ok, counts):
    rate = ok / valid if valid else None
    return CaseScore(case_id, valid, ok, rate, (ok == valid) if valid else None, counts)


@pytest.mark.parametrize("scores, code", [
    ([], EXIT_OK),
    ([score("a", 3, 3, {"passed": 3})], EXIT_OK),
    ([score("a", 2, 2, {"passed": 2, "harness_error": 1})], EXIT_OK),
    ([score("a", 3, 3, {"passed": 3}), score("b", 3, 2, {"passed": 2, "timeout": 1})], EXIT_FAILED),
    ([score("a", 3, 3, {"passed": 3}), score("b", 0, 0, {"harness_error": 3})], EXIT_UNMEASURED),
    ([score("a", 3, 0, {"failed": 3}), score("b", 0, 0, {"harness_error": 3})], EXIT_FAILED),
])
def test_exit_code(scores, code):
    assert exit_code(scores) == code


def rr(case_id, repeat, status, checks=(), error=None, stdout=None):
    return RepeatResult(
        case_id, repeat, "R", status, checks, 0, 1.0, False, "", error, stdout=stdout
    )


def test_format_table():
    results = [
        rr("good", 1, "passed"), rr("good", 2, "passed"),
        rr("flaky", 1, "passed"),
        rr("flaky", 2, "failed", (CheckResult("answer_contains", True, "ok"),
                                  CheckResult("must_call", False, "missing: read_file"))),
        rr("flaky", 3, "timeout"),
        rr("broken", 1, "harness_error", error="cannot start agent: no such file"),
    ]
    scores = [score("good", 2, 2, {"passed": 2}), score("flaky", 3, 1, {"passed": 1, "failed": 1, "timeout": 1}),
              score("broken", 0, 0, {"harness_error": 1})]
    text = format_table(scores, results)
    lines = text.splitlines()
    assert len(lines) == 4  # header + one per case
    good, flaky, broken = lines[1:]
    assert good.split()[:3] == ["good", "yes", "100%"]
    assert flaky.split()[:3] == ["flaky", "no", "33%"]
    assert "failed 1, passed 1, timeout 1" in flaky
    assert "must_call: missing: read_file" in flaky  # the FIRST non-passed repeat's first failed check
    assert broken.split()[:3] == ["broken", "n/a", "n/a"]
    assert "cannot start agent" in broken
    assert good.rstrip().endswith("passed 2")  # no problem column content when all passed
    # columns line up: every case's pass^k column starts at the same position
    assert len({line.index(word) for line, word in zip(lines[1:], ["yes", "no", "n/a"], strict=True)}) == 1


def test_format_table_shows_stdout_for_a_pre_call_crash():
    text = format_table(
        [score("auth", 1, 0, {"crashed": 1})],
        [
            rr(
                "auth",
                1,
                "crashed",
                (CheckResult("answer_contains", False, "missing: expected answer"),),
                stdout="Invalid bearer token",
            )
        ],
    )
    assert "stdout before model call: Invalid bearer token" in text


@pytest.fixture
def anyio_backend():
    return "asyncio"


def suite_with(cases):
    return Suite(AgentSpec((PY, "-c", textwrap.dedent(AGENT), "{question}"), 20.0, 2), tuple(cases))


@pytest.mark.anyio
async def test_run_suite_end_to_end(tmp_path):
    fake = FakeAnthropic()
    lines = []
    suite = suite_with([
        Case("says-hi", "say hi", 2, Expect(answer_contains=("Hi!",), no_unfinished_tools=False)),
        Case("wants-bye", "say bye", 2, Expect(answer_contains=("bye",), no_unfinished_tools=False)),
    ])
    scores, results = await run_suite(
        suite, db_path=tmp_path / "arl.db", hmac_key=None, upstream="https://api.test",
        transport=httpx.MockTransport(fake.handler), base_env=dict(os.environ), out=lines.append,
    )
    assert [(s.case_id, s.pass_all, s.valid) for s in scores] == [("says-hi", True, 2), ("wants-bye", False, 2)]
    assert [(r.case_id, r.repeat, r.status) for r in results] == [
        ("says-hi", 1, "passed"), ("says-hi", 2, "passed"), ("wants-bye", 1, "failed"), ("wants-bye", 2, "failed")]
    assert len(lines) == 4 and "says-hi" in lines[0] and "1/2" in lines[0]
    assert exit_code(scores) == EXIT_FAILED
    store = TraceStore(tmp_path / "arl.db")
    try:
        assert {len(store.calls_for_run(r.run_id)) for r in results} == {1}  # one call per run, all stored
        assert all(store.run_ended_at(r.run_id) for r in results)  # every run closed
    finally:
        store.close()


@pytest.mark.anyio
async def test_run_suite_filters_and_overrides(tmp_path):
    suite = suite_with([Case("a", "q", 3, Expect(no_unfinished_tools=False)),
                        Case("b", "q", 3, Expect(no_unfinished_tools=False))])
    scores, results = await run_suite(
        suite, db_path=tmp_path / "arl.db", hmac_key=None, upstream="https://api.test",
        transport=httpx.MockTransport(FakeAnthropic().handler), case_ids={"b"}, repeats=1,
        base_env=dict(os.environ), out=lambda line: None,
    )
    assert [s.case_id for s in scores] == ["b"] and len(results) == 1
    with pytest.raises(ValueError):
        await run_suite(suite, db_path=tmp_path / "arl.db", hmac_key=None, case_ids={"nope"},
                        transport=httpx.MockTransport(FakeAnthropic().handler), out=lambda line: None)


@pytest.mark.anyio
async def test_run_suite_rejects_remote_plain_http_before_opening_store(tmp_path):
    db_path = tmp_path / "arl.db"
    with pytest.raises(ValueError, match="Plain HTTP is only allowed"):
        await run_suite(
            suite_with([]),
            db_path=db_path,
            hmac_key=None,
            upstream="http://api.example.com",
        )
    assert not db_path.exists()


def test_main_usage_errors(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ARL_HMAC_KEY", raising=False)
    assert main(["run", str(tmp_path / "missing.yaml")]) == EXIT_USAGE
    bad = tmp_path / "bad.yaml"
    bad.write_text('agent: {command: ["a", "{question}"]}\ncases: [{id: c, question: q, expect: {answer_contain: [x]}}]')
    assert main(["run", str(bad), "--db", str(tmp_path / "arl.db")]) == EXIT_USAGE
    assert "cases[0].expect" in capsys.readouterr().err
    key = tmp_path / "key"
    key.write_bytes(b"short")
    os.chmod(key, 0o600)
    good = tmp_path / "good.yaml"
    good.write_text('agent: {command: ["a", "{question}"]}\ncases: [{id: c, question: q}]')
    assert main(["run", str(good), "--hmac-key-file", str(key), "--db", str(tmp_path / "arl.db")]) == EXIT_USAGE
    assert main(["run", str(good), "--case", "nope", "--hmac-key-file", str(tmp_path / "k2"),
                 "--db", str(tmp_path / "arl.db")]) == EXIT_USAGE


def test_main_rejects_remote_plain_http_before_creating_key_or_database(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv("ARL_HMAC_KEY", raising=False)
    suite = tmp_path / "good.yaml"
    suite.write_text(
        'agent: {command: ["a", "{question}"]}\n'
        'cases: [{id: c, question: q}]',
        encoding="utf-8",
    )
    key_file = tmp_path / "hmac.key"
    db_file = tmp_path / "arl.db"

    result = main([
        "run",
        str(suite),
        "--upstream",
        "http://api.example.com",
        "--hmac-key-file",
        str(key_file),
        "--db",
        str(db_file),
    ])

    assert result == EXIT_USAGE
    assert "Plain HTTP is only allowed" in capsys.readouterr().err
    assert not key_file.exists()
    assert not db_file.exists()
