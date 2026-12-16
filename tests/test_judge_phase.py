"""Spec for M3.3: the judge client, the judge phase inside `arl run`, `arl judge`, and the report.

The judge model is a fake (httpx.MockTransport). No real API is called here, ever.

THE RULES THIS FILE PINS
1. The client calls the Messages API directly, with structured output (output_config.format) and
   WITHOUT temperature or tools: Sonnet 5.5 refuses both with a 400 (first live run, 2026-12-11).
   Never through ARL's proxy: the run's model calls stay the agent's alone.
2. Retries: 429/5xx/529 and timeouts, at most twice. Then abstain "judge_unavailable".
   A 4xx is not retried; it keeps the API's error message (redacted, at most 200 characters),
   because that message is what says which parameter was refused. And it stops the judge phase:
   every later call would fail the same way.
3. The judge phase runs after ALL repeats. Whatever the judge says or does (pass, fail, abstain,
   an exception), statuses, scores and the exit code are exactly what they'd be without it.
4. A judgment is stored per (run, judge config). The same judge isn't asked twice.
5. No API key and something to judge: refused before any agent starts.
6. The report shows verdicts, reasons and labels, never the quotes or the judge's note.
"""

import argparse
import asyncio
import json
import os
import re
import sys
import textwrap

import httpx
import pytest
from test_harness import AGENT as GREETER
from test_proxy_app import FakeAnthropic

from arl.cli import build_report_data, exit_code, judge_command, run_suite
from arl.judge import JudgeClient, judge_config_id, output_schema
from arl.report import ALLOWED_TAGS, render_report
from arl.store import TraceStore
from arl.suite import AgentSpec, Case, Expect, Fact, JudgeSpec, Suite

PY = sys.executable
# The harness's test agent, plus one distinctive line: the fake judge quotes it, and the report
# test checks that this quote never shows up in the page.
AGENT = GREETER.rstrip() + '\n    print("QUOTE-ME: the agent replied to the question.")\n'
SPEC = JudgeSpec("claude-sonnet-5-5", timeout_s=5)


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeJudge:
    """A judge model. `decide(user_message) -> tool input`; or `statuses` to fail first."""

    def __init__(self, decide=None, statuses=(), body=None, stop_reason="tool_use"):
        self.decide = decide or (
            lambda message: {"facts": {}, "cannot_judge": "reference_ambiguous", "note": ""}
        )
        self.statuses = list(statuses)
        self.body = body
        self.stop_reason = stop_reason
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.statuses:
            status = self.statuses.pop(0)
            if status == "timeout":
                raise httpx.ReadTimeout("slow", request=request)
            return httpx.Response(status, json={"type": "error", "error": {
                "type": "invalid_request_error",
                "message": "temperature: not supported for this model (key sk-ant-api03-abcdefghijklmnop) "
                           + "x" * 500}})
        if self.body is not None:
            return httpx.Response(200, json=self.body)
        message = json.loads(request.content)["messages"][0]["content"]
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": SPEC.model,
            "stop_reason": self.stop_reason,
            "content": [{"type": "thinking", "thinking": "", "signature": "sig"},
                        {"type": "text", "text": json.dumps(self.decide(message))}],
            "usage": {"input_tokens": 321, "output_tokens": 45},
        })


async def no_sleep(_seconds):
    return None


def client(fake):
    return JudgeClient(SPEC, api_key="sk-ant-test", upstream="https://api.test",
                       transport=httpx.MockTransport(fake.handler), sleep=no_sleep)


# ------------------------------------------------------------------ the client


@pytest.mark.anyio
async def test_the_request_uses_structured_output_and_no_refused_parameters():
    fake = FakeJudge()
    schema = output_schema((Fact("F1", "x"),))
    reply = await client(fake).call("hello", schema)
    (request,) = fake.requests
    body = json.loads(request.content)
    assert request.url == "https://api.test/v1/messages"
    assert request.headers["x-api-key"] == "sk-ant-test"
    assert body["model"] == "claude-sonnet-5-5"
    assert body["output_config"] == {"format": {"type": "json_schema", "schema": schema}}
    # Each of these returns HTTP 400 on Claude Sonnet 5.5:
    assert not {"temperature", "top_p", "top_k", "tools", "tool_choice", "thinking"} & set(body)
    assert body["messages"] == [{"role": "user", "content": "hello"}]
    assert reply.error is None and reply.output["cannot_judge"] == "reference_ambiguous"
    assert (reply.input_tokens, reply.output_tokens) == (321, 45)


@pytest.mark.anyio
async def test_overload_is_retried_twice_then_succeeds():
    fake = FakeJudge(statuses=[529, "timeout"])
    reply = await client(fake).call("hello", {})
    assert reply.error is None and len(fake.requests) == 3


@pytest.mark.anyio
async def test_three_failures_give_up():
    fake = FakeJudge(statuses=[529, 529, 529, 529])
    reply = await client(fake).call("hello", {})
    assert reply.error == "judge_unavailable: HTTP 529" and len(fake.requests) == 3


@pytest.mark.anyio
async def test_a_400_is_not_retried_and_says_why_safely():
    fake = FakeJudge(statuses=[400])
    reply = await client(fake).call("hello", {})
    assert len(fake.requests) == 1 and reply.fatal is True
    assert reply.error.startswith(
        "judge_unavailable: HTTP 400 invalid_request_error: temperature: not supported"
    )
    assert "sk-ant-api03" not in reply.error and "[REDACTED:anthropic_key]" in reply.error
    assert len(reply.error) < 260  # the message is cut at 200 characters


@pytest.mark.anyio
async def test_a_retried_529_is_not_fatal():
    reply = await client(FakeJudge(statuses=[529, 529, 529])).call("hello", {})
    assert reply.fatal is False


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body, error",
    [
        ({"content": [{"type": "text", "text": "pass!"}]}, "text is not JSON"),
        ({"content": []}, "expected one text block"),
        ({"content": [{"type": "text", "text": "{}"}, {"type": "text", "text": "{}"}]},
         "expected one text block"),
        ({"stop_reason": "refusal", "content": [{"type": "text", "text": "{}"}]}, "refusal"),
        ([1, 2], "not an object"),
    ],
)
async def test_replies_without_one_tool_call_are_invalid(body, error):
    reply = await client(FakeJudge(body=body)).call("hello", {})
    assert reply.output is None and error in reply.error


@pytest.mark.anyio
async def test_a_reply_cut_at_max_tokens_is_not_trusted():
    reply = await client(FakeJudge(stop_reason="max_tokens")).call("hello", {})
    assert reply.output is None and reply.error == "invalid_output: hit max_tokens"


# ------------------------------------------------------------------ inside `arl run`


FACTS = (Fact("F1", "the agent replied"),)


def judged_suite(facts=FACTS, keep=True, judge=SPEC, answer_contains=()):
    spec = AgentSpec((PY, "-c", textwrap.dedent(AGENT), "{question}"), 30.0, 2)
    case = Case("c", "say hi", 2, Expect(no_unfinished_tools=False, answer_contains=answer_contains),
                facts=facts)
    return Suite(spec, (case,), keep_answers=keep, judge=judge)


def quote_last_line(message):
    """A judge that labels F1 supported, quoting the answer's last line."""
    answer = message.split(">>>\n", 1)[1].split("\n<<<END ANSWER", 1)[0]
    return {"facts": {"F1": {"label": "supported", "quote": answer.strip().splitlines()[-1]}},
            "cannot_judge": "none", "note": ""}


async def run(tmp_path, suite, fake, env=None, lines=None):
    db = tmp_path / "arl.db"
    agent_fake = FakeAnthropic()
    scores, results = await run_suite(
        suite, db_path=db, hmac_key=None, upstream="https://api.test",
        transport=httpx.MockTransport(agent_fake.handler),
        judge_transport=httpx.MockTransport(fake.handler),
        base_env={**os.environ, "ANTHROPIC_API_KEY": "sk-ant-test"} if env is None else env,
        out=(lines.append if lines is not None else (lambda _line: None)))
    return db, scores, results, agent_fake


def judgments(db, suite, results):
    store = TraceStore(db)
    try:
        config = judge_config_id(suite.judge)
        return [store.judgment_for_run(r.run_id, config) for r in results]
    finally:
        store.close()


@pytest.mark.anyio
async def test_every_repeat_is_judged_after_all_repeats(tmp_path):
    lines = []
    suite = judged_suite()
    db, _scores, results, agent_fake = await run(tmp_path, suite, FakeJudge(quote_last_line), lines=lines)
    assert [r.status for r in results] == ["passed", "passed"]
    assert [j.verdict for j in judgments(db, suite, results)] == ["pass", "pass"]
    assert lines == ["c  1/2  passed", "c  2/2  passed", "judge  c  1  pass", "judge  c  2  pass"]
    assert len(agent_fake.requests) == 2  # the judge's calls never went through ARL's proxy


@pytest.mark.anyio
async def test_the_judge_never_changes_statuses_scores_or_exit_code(tmp_path):
    suite = judged_suite(answer_contains=("never in the answer",))
    fail_everything = FakeJudge(lambda m: {"facts": {"F1": {"label": "not_mentioned", "quote": ""}},
                                           "cannot_judge": "none", "note": ""})
    _db, scores_a, results_a, _ = await run(tmp_path / "a", suite, fail_everything)
    pass_everything = FakeJudge(quote_last_line)
    _db, scores_b, results_b, _ = await run(tmp_path / "b", suite, pass_everything)
    assert [r.status for r in results_a] == [r.status for r in results_b] == ["failed", "failed"]
    assert scores_a == scores_b and exit_code(scores_a) == exit_code(scores_b) == 1


@pytest.mark.anyio
async def test_a_dead_judge_abstains_and_the_run_is_untouched(tmp_path):
    suite = judged_suite()
    db, scores, results, _ = await run(tmp_path, suite, FakeJudge(statuses=[503] * 99))
    assert [r.status for r in results] == ["passed", "passed"] and exit_code(scores) == 0
    assert {j.reason for j in judgments(db, suite, results)} == {"judge_unavailable: HTTP 503"}


@pytest.mark.anyio
async def test_a_refused_request_stops_the_phase_after_one_call(tmp_path):
    lines = []
    fake = FakeJudge(statuses=[400] * 99)
    _db, scores, results, _ = await run(tmp_path, judged_suite(), fake, lines=lines)
    assert len(fake.requests) == 1  # not 2: the second answer would fail the same way
    assert [r.status for r in results] == ["passed", "passed"] and exit_code(scores) == 0
    assert lines[-1].startswith("judge  stopped: the API refused the request; 1 answer(s) not sent")


def test_after_fixing_it_arl_judge_asks_again(tmp_path):
    db, _scores, results, _ = asyncio.run(run(tmp_path, judged_suite(), FakeJudge(statuses=[400] * 99)))
    fake = FakeJudge(quote_last_line)
    code = judge_command(judge_args(write_suite(tmp_path / "s.yaml"), db), env={"ANTHROPIC_API_KEY": "k"},
                         transport=httpx.MockTransport(fake.handler), out=lambda _l: None)
    assert code == 0 and len(fake.requests) == 2  # the refused one AND the never-sent one
    assert [j.verdict for j in judgments(db, judged_suite(), results)] == ["pass", "pass"]


@pytest.mark.anyio
async def test_a_judge_bug_is_reported_and_the_results_survive(tmp_path, monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("bug in the judge phase")

    monkeypatch.setattr("arl.cli.judge_runs", broken)
    lines = []
    _db, _scores, results, _ = await run(tmp_path, judged_suite(), FakeJudge(), lines=lines)
    assert [r.status for r in results] == ["passed", "passed"]
    assert lines[-1] == "judge  stopped: RuntimeError: bug in the judge phase"


@pytest.mark.anyio
async def test_no_api_key_is_refused_before_any_agent_runs(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        await run(tmp_path, judged_suite(), FakeJudge(), env=env)
    assert not (tmp_path / "arl.db").exists()


@pytest.mark.anyio
async def test_cases_without_facts_are_not_judged_and_need_no_key(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    fake = FakeJudge()
    _db, _scores, results, _ = await run(tmp_path, judged_suite(facts=()), fake, env=env)
    assert [r.status for r in results] == ["passed", "passed"] and fake.requests == []


@pytest.mark.anyio
async def test_the_judge_sees_the_question_the_facts_and_the_answer(tmp_path):
    fake = FakeJudge(quote_last_line)
    await run(tmp_path, judged_suite(), fake)
    body = json.loads(fake.requests[0].content)
    assert body["output_config"]["format"]["schema"] == output_schema(FACTS)  # this case's ids
    message = body["messages"][0]["content"]
    assert "say hi" in message and "- F1: the agent replied" in message
    assert "<<<ANSWER " in message and "<<<END ANSWER " in message


# ------------------------------------------------------------------ `arl judge` (offline)


def write_suite(path, model="claude-sonnet-5-5"):
    path.write_text(textwrap.dedent(f"""
        keep_answers: true
        judge:
          model: {model}
        agent:
          command: [echo, "{{question}}"]
        cases:
          - id: c
            question: say hi
            facts:
              - {{id: F1, text: the agent replied}}
    """))
    return path


def judge_args(suite_path, db):
    return argparse.Namespace(suite=suite_path, db=db, upstream="https://api.test", case=None)


def test_arl_judge_rejudges_stored_answers_with_a_new_model(tmp_path):
    suite = judged_suite()  # judge_command runs its own event loop, so this test has none
    db, _scores, results, _ = asyncio.run(run(tmp_path, suite, FakeJudge(quote_last_line)))
    fake = FakeJudge(quote_last_line)
    lines = []
    code = judge_command(judge_args(write_suite(tmp_path / "s.yaml", model="claude-opus-5-5"), db),
                         env={"ANTHROPIC_API_KEY": "k"}, transport=httpx.MockTransport(fake.handler),
                         out=lines.append)
    assert code == 0 and len(fake.requests) == 2
    assert lines[-1] == "c  pass 2"
    store = TraceStore(db)
    try:
        new = judge_config_id(JudgeSpec("claude-opus-5-5"))
        assert all(store.judgment_for_run(r.run_id, new).judge_model == "claude-opus-5-5" for r in results)
        old = judge_config_id(SPEC)
        assert all(store.judgment_for_run(r.run_id, old) is not None for r in results)  # both kept
    finally:
        store.close()


def test_arl_judge_does_not_ask_the_same_judge_twice(tmp_path):
    db, _scores, _results, _ = asyncio.run(run(tmp_path, judged_suite(), FakeJudge(quote_last_line)))
    fake = FakeJudge(quote_last_line)
    code = judge_command(judge_args(write_suite(tmp_path / "s.yaml"), db), env={"ANTHROPIC_API_KEY": "k"},
                         transport=httpx.MockTransport(fake.handler), out=lambda _l: None)
    assert code == 0 and fake.requests == []


def test_arl_judge_usage_errors(tmp_path, capsys):
    suite_path = write_suite(tmp_path / "s.yaml")
    assert judge_command(judge_args(suite_path, tmp_path / "missing.db"), env={"ANTHROPIC_API_KEY": "k"}) == 4
    assert judge_command(judge_args(suite_path, tmp_path / "missing.db"), env={}) == 4
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


# ------------------------------------------------------------------ the report


@pytest.mark.anyio
async def test_the_report_shows_verdicts_but_never_quotes_or_notes(tmp_path):
    suite = judged_suite()

    def sneaky(message):
        verdict = quote_last_line(message)
        verdict["note"] = "<script>alert(1)</script> NOTE-TEXT"
        return verdict

    db, scores, results, _ = await run(tmp_path, suite, FakeJudge(sneaky))
    page = render_report(build_report_data(suite, scores, results, db_path=db, hmac_key=None,
                                           suite_name="s", started_at="a", finished_at="b"))
    quote = judgments(db, suite, results)[0].labels[0].quote
    assert quote.startswith("QUOTE-ME")
    assert "Judge (shadow)" in page and "<li>F1: supported</li>" in page and "pass 2" in page
    assert "QUOTE-ME" not in page and "NOTE-TEXT" not in page and "<script>" not in page
    assert set(re.findall(r"<([a-z0-9]+)", page)) <= ALLOWED_TAGS


@pytest.mark.anyio
async def test_the_report_flags_a_disagreement(tmp_path):
    suite = judged_suite(answer_contains=("never in the answer",))  # the checks fail
    db, scores, results, _ = await run(tmp_path, suite, FakeJudge(quote_last_line))  # the judge passes
    page = render_report(build_report_data(suite, scores, results, db_path=db, hmac_key=None,
                                           suite_name="s", started_at="a", finished_at="b"))
    assert "The checks failed, but the judge says pass" in page


@pytest.mark.anyio
async def test_no_judge_no_judge_column(tmp_path):
    suite = judged_suite(facts=(), judge=None, keep=False)
    db, scores, results, _ = await run(tmp_path, suite, FakeJudge())
    page = render_report(build_report_data(suite, scores, results, db_path=db, hmac_key=None,
                                           suite_name="s", started_at="a", finished_at="b"))
    assert "Judge (shadow)" not in page
