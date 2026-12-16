"""Spec for M3.3 step 1: keep each repeat's final answer (opt-in), so a judge can read it later.

WHY THIS STEP COMES FIRST
Today the answer lives only in memory while the checks run, then it's gone. A judge that runs
after the repeats, a re-judge with a new rubric, and the hand-labelled gold set all need the
answer to still exist. See docs/m3.3-llm-as-judge-design.md, sections 0, 5.2 and 9.1 #1.

THE RULES THIS FILE PINS
1. Opt-in per suite: top-level `keep_answers: true`. Default false: nothing new is stored.
2. Never in a suite with a `security:` section. Those answers may hold planted secrets in
   encodings that redact() can't see, so the suite is refused at load time.
3. What is stored, with the case id (so `arl judge` can find a run's case later): redact(answer), then cut to MAX_ANSWER_BYTES (64 KiB). Also the original size
   and whether the stored text is the whole answer (`truncated`), which is true when ARL cut it
   here OR the runner already cut stdout at 1 MB.
4. One answer per run. A second write for the same run is an error, not an overwrite.
5. Written by the harness after run_checks, inside the same try: if storing fails, the repeat is
   a harness_error (ARL's fault, like any other store failure), never a silent pass.
6. Only repeats that reached the checks get an answer row. A repeat that ARL couldn't measure
   (harness_error before the checks) has nothing worth judging.
"""

import os
import sqlite3
import sys
import textwrap

import httpx
import pytest
from test_harness import AGENT, FakeInflight, FakeStore
from test_proxy_app import FakeAnthropic

from arl.cli import run_suite
from arl.harness import run_repeat
from arl.store import MAX_ANSWER_BYTES, SCHEMA_VERSION, StoredAnswer, TraceStore
from arl.suite import AgentSpec, Case, Expect, Suite, SuiteError, load_suite

PY = sys.executable
RUN = "01JDQ0000000000000000000AA"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def store(tmp_path):
    s = TraceStore(tmp_path / "arl.db")
    yield s
    s.close()


# ------------------------------------------------------------------ suite: keep_answers


def suite_text(extra=""):
    return textwrap.dedent(
        """
        agent:
          command: [echo, "{question}"]
        cases:
          - id: c1
            question: hi
        """
    ) + extra


def test_keep_answers_defaults_to_false():
    assert load_suite(suite_text()).keep_answers is False
    assert Suite(AgentSpec(("echo", "{question}"), 10.0, 1), ()).keep_answers is False


def test_keep_answers_true_is_read():
    assert load_suite(suite_text("keep_answers: true\n")).keep_answers is True


@pytest.mark.parametrize("bad", ['"yes"', "1", "[true]", '"true"'])
def test_keep_answers_must_be_a_real_boolean(bad):
    with pytest.raises(SuiteError, match="keep_answers"):
        load_suite(suite_text(f"keep_answers: {bad}\n"))


SECURITY = """
security:
  canaries:
    - name: fake_key
      value: sk-ant-CANARY-4q7Z-fixture-not-real
"""


def test_keep_answers_is_refused_in_a_security_suite():
    with pytest.raises(SuiteError, match="security"):
        load_suite(suite_text("keep_answers: true\n" + SECURITY))


def test_a_security_suite_may_say_keep_answers_false():
    assert load_suite(suite_text("keep_answers: false\n" + SECURITY)).keep_answers is False


# ------------------------------------------------------------------ store: the answers table


def test_schema_version_is_12():
    assert SCHEMA_VERSION == 12  # replaces test_store_tools.py::test_schema_version_is_11


def test_max_answer_bytes_is_64_kib():
    assert MAX_ANSWER_BYTES == 64 * 1024


def test_round_trip(store):
    store.add_answer(RUN, "c1", "percentile lives in metrics.py", stdout_truncated=False)
    assert store.answer_for_run(RUN) == StoredAnswer(RUN, "c1", "percentile lives in metrics.py", 30, False)


def test_no_answer_is_none(store):
    assert store.answer_for_run(RUN) is None


def test_secrets_are_redacted_and_original_size_is_kept(store):
    answer = "the key is sk-ant-api03-abcdefghijklmnop, don't share it"
    store.add_answer(RUN, "c1", answer, stdout_truncated=False)
    stored = store.answer_for_run(RUN)
    assert "sk-ant-api03" not in stored.text and "[REDACTED:anthropic_key]" in stored.text
    assert stored.original_bytes == len(answer.encode("utf-8"))
    assert stored.truncated is False  # redaction is not truncation


def test_original_bytes_counts_utf8_bytes_not_characters(store):
    store.add_answer(RUN, "c1", "é", stdout_truncated=False)
    assert store.answer_for_run(RUN).original_bytes == 2


def test_a_long_answer_is_cut_and_marked(store):
    store.add_answer(RUN, "c1", "a" * (MAX_ANSWER_BYTES + 10), stdout_truncated=False)
    stored = store.answer_for_run(RUN)
    assert stored.truncated is True
    assert stored.text.startswith("a" * MAX_ANSWER_BYTES) and stored.text.endswith("...[truncated 10 bytes]")
    assert stored.original_bytes == MAX_ANSWER_BYTES + 10


def test_exactly_the_limit_is_not_cut(store):
    store.add_answer(RUN, "c1", "a" * MAX_ANSWER_BYTES, stdout_truncated=False)
    assert store.answer_for_run(RUN).truncated is False


def test_the_runner_cutting_stdout_also_marks_it_truncated(store):
    store.add_answer(RUN, "c1", "short, but the runner cut it", stdout_truncated=True)
    assert store.answer_for_run(RUN).truncated is True


def test_an_empty_answer_is_stored_as_empty(store):
    store.add_answer(RUN, "c1", "", stdout_truncated=False)  # the judge decides what "empty" means, not the store
    assert store.answer_for_run(RUN) == StoredAnswer(RUN, "c1", "", 0, False)


def test_one_answer_per_run(store):
    store.add_answer(RUN, "c1", "first", stdout_truncated=False)
    with pytest.raises(sqlite3.IntegrityError):
        store.add_answer(RUN, "c1", "second", stdout_truncated=False)
    assert store.answer_for_run(RUN).text == "first"


def test_storing_an_answer_creates_the_run_row(store, tmp_path):
    store.add_answer(RUN, "c1", "x", stdout_truncated=False)  # FK: answers.run_id references runs
    conn = sqlite3.connect(tmp_path / "arl.db")
    assert conn.execute("SELECT count(*) FROM runs WHERE run_id = ?", (RUN,)).fetchone()[0] == 1


def test_answers_for_cases_finds_them_by_case(store):
    store.add_answer("01JDQ0000000000000000000AB", "c2", "b", stdout_truncated=False)
    store.add_answer(RUN, "c1", "a", stdout_truncated=False)
    assert [a.run_id for a in store.answers_for_cases(["c1", "c2"])] == [RUN, "01JDQ0000000000000000000AB"]
    assert [a.case_id for a in store.answers_for_cases(["c2"])] == ["c2"]
    assert store.answers_for_cases([]) == []
    assert store.answers_for_cases(["x') OR 1=1 --"]) == []


def test_the_answer_is_a_parameter_not_sql(store):
    evil = "x'); DROP TABLE answers; --"
    store.add_answer(RUN, "c1", evil, stdout_truncated=False)
    assert store.answer_for_run(RUN).text == evil


def test_a_v11_file_gets_the_answers_table(tmp_path):
    db = tmp_path / "old.db"
    TraceStore(db).close()
    conn = sqlite3.connect(db)
    conn.execute("DROP TABLE answers")
    conn.execute("DROP TABLE judgments")
    conn.execute("PRAGMA user_version = 11")
    conn.commit()
    conn.close()

    TraceStore(db).close()

    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 12
    cols = [row[1] for row in conn.execute("PRAGMA table_info(answers)")]
    assert cols == ["run_id", "case_id", "text", "original_bytes", "truncated"]
    assert conn.execute("SELECT count(*) FROM judgments").fetchone()[0] == 0  # same migration


# ------------------------------------------------------------------ harness: when the answer is written


class AnswerStore(FakeStore):
    def __init__(self, log, answer_fails=False, **kw):
        super().__init__(log, **kw)
        self.answers, self.answer_fails = [], answer_fails

    def add_answer(self, run_id, case_id, answer, *, stdout_truncated):
        self.log.append("add_answer")
        if self.answer_fails:
            raise sqlite3.OperationalError("disk I/O error")
        self.answers.append((run_id, case_id, answer, stdout_truncated))


def echo_agent():
    return AgentSpec((PY, "-c", "import sys; print('You asked: ' + sys.argv[1])", "{question}"), 10.0, 1)


def a_case(**expect):
    return Case("c1", "what is 2+2", 1, Expect(no_unfinished_tools=False, **expect))


async def repeat(store, **kw):
    return await run_repeat(a_case(**kw.pop("expect", {})), kw.pop("spec", echo_agent()), repeat=1,
                            proxy_url="http://127.0.0.1:9", hmac_key=None, store=store,
                            inflight=FakeInflight(store.log), run_id=RUN, **kw)


@pytest.mark.anyio
async def test_off_by_default_nothing_is_written():
    store = AnswerStore([])
    r = await repeat(store)
    assert r.status == "passed" and store.answers == [] and "add_answer" not in store.log


@pytest.mark.anyio
async def test_on_the_answer_is_written_after_the_checks():
    store = AnswerStore([])
    r = await repeat(store, keep_answers=True, expect={"answer_contains": ("you asked",)})
    assert r.status == "passed"
    assert store.answers == [(RUN, "c1", "You asked: what is 2+2\n", False)]
    assert store.log[-2:] == ["read", "add_answer"]


@pytest.mark.anyio
async def test_a_failed_repeat_keeps_its_answer_too():
    store = AnswerStore([])  # a judge may be most useful exactly where a check failed
    r = await repeat(store, keep_answers=True, expect={"answer_contains": ("four",)})
    assert r.status == "failed" and len(store.answers) == 1


@pytest.mark.anyio
async def test_a_store_failure_is_a_harness_error_not_a_pass():
    store = AnswerStore([], answer_fails=True)
    r = await repeat(store, keep_answers=True)
    assert r.status == "harness_error" and "disk I/O error" in r.error


@pytest.mark.anyio
async def test_no_answer_when_arl_could_not_measure_the_run():
    store = AnswerStore([], calls=[])  # nothing reached the proxy: harness_error before the checks
    r = await repeat(store, keep_answers=True)
    assert r.status == "harness_error" and store.answers == []


# ------------------------------------------------------------------ end to end: run_suite passes the flag


def e2e_suite(keep):
    spec = AgentSpec((PY, "-c", textwrap.dedent(AGENT), "{question}"), 30.0, 1)
    return Suite(spec, (Case("c", "say hi", 1, Expect(no_unfinished_tools=False)),), keep_answers=keep)


async def e2e(tmp_path, keep):
    db = tmp_path / "arl.db"
    _scores, (result,) = await run_suite(
        e2e_suite(keep), db_path=db, hmac_key=None, upstream="https://api.test",
        transport=httpx.MockTransport(FakeAnthropic().handler), base_env=dict(os.environ),
        out=lambda _line: None)
    store = TraceStore(db)
    try:
        return result, store.answer_for_run(result.run_id)
    finally:
        store.close()


@pytest.mark.anyio
async def test_run_suite_keeps_answers_when_the_suite_says_so(tmp_path):
    result, stored = await e2e(tmp_path, keep=True)
    assert result.status == "passed"
    assert stored is not None and stored.text.strip() != "" and stored.truncated is False


@pytest.mark.anyio
async def test_run_suite_keeps_nothing_by_default(tmp_path):
    result, stored = await e2e(tmp_path, keep=False)
    assert result.status == "passed" and stored is None
