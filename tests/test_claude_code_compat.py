"""Compatibility with a real third-party agent: Claude Code (found 2026-12-03).

An offline probe ran Claude Code 2.1.335 (`claude -p`) through the ARL proxy against a fake upstream.
It works end to end, but it showed two places where ARL assumed more than the API promises:

1. Claude Code posts to /v1/messages?beta=true. The proxy forwarded the path but DROPPED the query
   string. A transparent proxy must forward the request unchanged: path AND query.
2. Claude Code puts `system` role messages inside `messages`, AFTER the user message that carries
   the tool results. new_tool_results only looked at the LAST message, saw role "system", and
   found nothing: every tool call stayed pending and became not_returned, although Claude Code
   had reported the result. With no_unfinished_tools on (the default), ARL would have failed a
   correct agent. Fix: new results are the tool_result blocks in USER messages that come after
   the LAST ASSISTANT message, and that assistant message is where their calls are looked up.
"""

import httpx
import pytest
from proxy_fixtures import REQUEST
from test_proxy_app import HEADERS, FakeAnthropic

from arl.ids import new_ulid
from arl.proxy.app import create_app
from arl.proxy.tools import new_tool_results

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.parametrize("path", ["/v1/messages?beta=true", "/runs/{run}/v1/messages?beta=true"])
async def test_query_string_is_forwarded(tmp_path, path):
    fake = FakeAnthropic()
    app = create_app(upstream="https://api.test", db_path=tmp_path / "arl.db",
                     transport=httpx.MockTransport(fake.handler))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
        r = await client.post(path.format(run=new_ulid()), json=REQUEST, headers=HEADERS)
    assert r.status_code == 200
    assert fake.requests[0].url.path == "/v1/messages"
    assert fake.requests[0].url.query == b"beta=true"


def claude_code_style_request(extra_after=()):
    return {"model": "m", "messages": [
        {"role": "user", "content": "What's in notes.txt?"},
        {"role": "system", "content": [{"type": "text", "text": "# Environment ..."}]},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "/w/notes.txt"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "the answer is in here"}]},
        {"role": "system", "content": [{"type": "text", "text": "<total_tokens>...</total_tokens>"}]},
        *extra_after,
    ]}


def test_results_are_found_when_a_system_message_comes_last():
    (result,) = new_tool_results(claude_code_style_request())
    assert result.tool_use_id == "toolu_1"
    assert result.text == "the answer is in here"
    assert result.call is not None and result.call.name == "Read"


def test_results_in_several_user_messages_after_the_assistant():
    body = claude_code_style_request(extra_after=(
        {"role": "user", "content": [{"type": "text", "text": "also this"}]},
    ))
    assert [r.tool_use_id for r in new_tool_results(body)] == ["toolu_1"]


def test_results_before_the_last_assistant_message_are_old():
    body = claude_code_style_request(extra_after=(
        {"role": "assistant", "content": [{"type": "text", "text": "It says the answer is in here."}]},
    ))
    assert new_tool_results(body) == []  # the assistant already answered: nothing new
