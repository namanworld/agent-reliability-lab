"""Shared test data for the proxy tests: a realistic Anthropic streaming response.

Built with json.dumps so every event is valid JSON, in the exact SSE wire format:
    event: <name>\n
    data: <json>\n
    \n            <- a blank line ends each event
"""

import json


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


EVENTS = [
    ("message_start", {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5", "content": [],
        "usage": {"input_tokens": 20, "cache_read_input_tokens": 1300, "cache_creation_input_tokens": 0,
                  "output_tokens": 1}}}),
    ("ping", {"type": "ping"}),
    ("content_block_start", {"type": "content_block_start", "index": 0,
                             "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "text_delta", "text": "\n"}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "text_delta", "text": "Let me search."}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("content_block_start", {"type": "content_block_start", "index": 1,
                             "content_block": {"type": "tool_use", "id": "toolu_1", "name": "search_code",
                                               "input": {}}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1,
                             "delta": {"type": "input_json_delta", "partial_json": "{\"query\": \"def percentile\"}"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 1}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                       "usage": {"output_tokens": 42}}),
    ("message_stop", {"type": "message_stop"}),
]

STREAM_TEXT = "".join(sse(name, data) for name, data in EVENTS)
STREAM_BYTES = STREAM_TEXT.encode()

NON_STREAM_BODY = {
    "id": "msg_2", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "Hi!"},
                {"type": "tool_use", "id": "toolu_2", "name": "read_file", "input": {"path": "a.py"}}],
    "stop_reason": "tool_use",
    "usage": {"input_tokens": 10, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 900,
              "output_tokens": 15},
}

REQUEST = {"model": "claude-haiku-5-5", "max_tokens": 1024,
           "messages": [{"role": "user", "content": "Where is percentile?"}]}

API_KEY = "sk-ant-test-key-that-must-never-be-recorded"
