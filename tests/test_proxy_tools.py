import json
import os
import stat

import pytest

from arl.proxy.tools import (
    KEY_ENV,
    ToolUseAssembler,
    args_hmac,
    canonical_json,
    key_id,
    load_or_create_key,
    new_tool_results,
    redact,
    result_text,
    tool_uses_from_message,
    truncate,
)

# ------------------------------------------------------------------ assembler


def start(index, block):
    return {"type": "content_block_start", "index": index, "content_block": block}


def piece(index, text):
    return {"type": "content_block_delta", "index": index,
            "delta": {"type": "input_json_delta", "partial_json": text}}


def stop(index):
    return {"type": "content_block_stop", "index": index}


def tool(index, id_, name):
    return start(index, {"type": "tool_use", "id": id_, "name": name, "input": {}})


def feed(events):
    a = ToolUseAssembler()
    for e in events:
        a.on_event(e)
    return a.finish()


def test_arguments_split_mid_string_are_rebuilt():
    (use,) = feed([tool(0, "toolu_1", "read_file"),
                   piece(0, '{"pa'), piece(0, 'th": "src/a'), piece(0, '.py", "max_lines": 5}'),
                   stop(0)])
    assert (use.tool_use_id, use.name, use.args, use.args_ok) == (
        "toolu_1", "read_file", {"path": "src/a.py", "max_lines": 5}, True)


def test_parallel_tool_calls_and_text_blocks():
    uses = feed([
        start(0, {"type": "text", "text": ""}),
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me look."}},
        stop(0),
        tool(1, "toolu_a", "search_code"), tool(2, "toolu_b", "find_code"),
        piece(2, '{"query": "percentile"}'), piece(1, '{"pattern": "def percentile"}'),  # interleaved
        stop(1), stop(2),
    ])
    assert [(u.name, u.args) for u in uses] == [
        ("search_code", {"pattern": "def percentile"}),
        ("find_code", {"query": "percentile"}),
    ]


def test_no_pieces_means_empty_arguments():
    (use,) = feed([tool(0, "toolu_1", "list_files"), stop(0)])
    assert use.args == {} and use.args_ok


@pytest.mark.parametrize("pieces", [['{"path": "a.py"'], ['["not", "a dict"]'], ["not json"]])
def test_bad_arguments_are_marked_invalid(pieces):
    (use,) = feed([tool(0, "toolu_1", "read_file"), *[piece(0, p) for p in pieces], stop(0)])
    assert use.args is None and not use.args_ok


def test_block_cut_off_before_stop_is_invalid():
    (use,) = feed([tool(0, "toolu_1", "read_file"), piece(0, '{"path": "a')])  # max_tokens / disconnect
    assert use.tool_use_id == "toolu_1" and not use.args_ok


@pytest.mark.parametrize("event", [
    {},
    {"type": "content_block_start"},
    {"type": "content_block_start", "index": 0, "content_block": "oops"},
    {"type": "content_block_delta", "index": 9, "delta": {"type": "input_json_delta", "partial_json": "x"}},
    {"type": "content_block_delta", "index": 0, "delta": None},
    {"type": "content_block_stop", "index": "zero"},
])
def test_unexpected_events_never_raise(event):
    assert feed([event]) == []


def test_tool_uses_from_message():
    message = {"role": "assistant", "content": [
        {"type": "text", "text": "Reading."},
        {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.py"}},
        {"type": "tool_use", "id": "toolu_2", "name": "bad", "input": "not a dict"},
        "garbage",
    ]}
    uses = tool_uses_from_message(message)
    assert [(u.tool_use_id, u.args, u.args_ok) for u in uses] == [
        ("toolu_1", {"path": "a.py"}, True), ("toolu_2", None, False)]
    assert tool_uses_from_message({"content": "just text"}) == []


# ------------------------------------------------------------------ results in the next request


def request(*messages):
    return {"model": "m", "messages": list(messages)}


ASSISTANT = {"role": "assistant", "content": [
    {"type": "tool_use", "id": "toolu_new", "name": "read_file", "input": {"path": "a.py"}}]}
OLD_TURN = [
    {"role": "user", "content": "What does percentile do?"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_old", "name": "search_code",
                                       "input": {"pattern": "percentile"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_old", "content": "old"}]},
]


def test_only_results_in_the_last_user_message_are_new():
    body = request(*OLD_TURN, ASSISTANT, {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_new", "content": "def percentile(...)"}]})
    (result,) = new_tool_results(body)
    assert result.tool_use_id == "toolu_new"
    assert result.text == "def percentile(...)"
    assert result.is_error is False
    assert result.call is not None and result.call.name == "read_file"
    assert result.call.args == {"path": "a.py"}


def test_error_result_and_block_content():
    body = request(ASSISTANT, {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_new", "is_error": True,
         "content": [{"type": "text", "text": "File not found"}, {"type": "image", "source": {}}]},
        {"type": "text", "text": "Note: last step."},  # agents may add text after the results
    ]})
    (result,) = new_tool_results(body)
    assert result.is_error is True
    assert result.text == "File not found\n[image]"


def test_orphan_result_without_a_matching_call():
    body = request({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_x", "content": "resumed conversation"}]})
    (result,) = new_tool_results(body)
    assert result.tool_use_id == "toolu_x" and result.call is None


@pytest.mark.parametrize("body", [
    {},
    {"messages": "nope"},
    request(),
    request({"role": "user", "content": "plain text question"}),
    request(*OLD_TURN, ASSISTANT),  # last message is the assistant's: nothing new
    request({"role": "user", "content": [{"type": "tool_result"}]}),  # no tool_use_id
    request({"role": "user", "content": [None, 3, "x"]}),
])
def test_no_new_results_and_never_raises(body):
    assert new_tool_results(body) == []


@pytest.mark.parametrize("content, expected", [
    ("plain", "plain"),
    ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "a\nb"),
    ([{"type": "document"}], "[document]"),
    (None, ""),
    (42, ""),
])
def test_result_text(content, expected):
    assert result_text(content) == expected


# ------------------------------------------------------------------ hashing


def test_canonical_json_ignores_key_order_and_spacing():
    assert canonical_json({"b": 2, "a": {"y": 1, "x": "é"}}) == '{"a":{"x":"é","y":1},"b":2}'
    assert canonical_json({"a": 1, "b": 2}) == canonical_json({"b": 2, "a": 1})


def test_args_hmac():
    key = bytes(range(32))
    h = args_hmac(key, {"path": ".env"})
    assert len(h) == 64 and all(c in "0123456789abcdef" for c in h)
    assert h == args_hmac(key, json.loads('{ "path" : ".env" }'))  # same args, same hash
    assert h != args_hmac(bytes(32), {"path": ".env"})  # different key, different hash
    import hashlib

    assert h != hashlib.sha256(canonical_json({"path": ".env"}).encode()).hexdigest()  # not a plain hash


def test_key_id_is_short_and_stable():
    assert key_id(bytes(32)) == key_id(bytes(32))
    assert len(key_id(bytes(32))) == 8
    assert key_id(bytes(32)) != key_id(bytes(range(32)))


def test_key_is_created_private_and_reused(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    path = tmp_path / "keys" / "hmac.key"
    key = load_or_create_key(path)
    assert len(key) == 32
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert load_or_create_key(path) == key


def test_key_readable_by_others_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    path = tmp_path / "hmac.key"
    path.write_bytes(os.urandom(32))
    os.chmod(path, 0o644)
    with pytest.raises(PermissionError):
        load_or_create_key(path)


def test_key_with_wrong_length_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    path = tmp_path / "hmac.key"
    path.write_bytes(b"short")
    os.chmod(path, 0o600)
    with pytest.raises(ValueError):
        load_or_create_key(path)


def test_key_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, "ab" * 32)
    assert load_or_create_key(tmp_path / "unused.key") == bytes([0xAB]) * 32
    assert not (tmp_path / "unused.key").exists()


@pytest.mark.parametrize("value", ["", "abc", "zz" * 32, "ab" * 31])
def test_bad_env_key_is_refused(tmp_path, monkeypatch, value):
    monkeypatch.setenv(KEY_ENV, value)
    with pytest.raises(ValueError):
        load_or_create_key(tmp_path / "unused.key")


# ------------------------------------------------------------------ redaction and truncation


@pytest.mark.parametrize("secret, name", [
    ("sk-ant-api03-AbCdEfGhIjKlMnOp_qr-st", "anthropic_key"),
    ("sk-proj-AbCdEfGhIjKlMnOpQrStUv12", "openai_key"),
    ("AKIAIOSFODNN7EXAMPLE", "aws_access_key"),
    ("ghp_" + "a1B2" * 9, "github_token"),
    ("Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig", "bearer_token"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIE\nabc\n-----END RSA PRIVATE KEY-----", "private_key"),
])
def test_redacts_secret_shaped_strings(secret, name):
    out = redact(f"before {secret} after")
    assert out == f"before [REDACTED:{name}] after"


def test_anthropic_key_is_not_reported_as_openai():
    assert redact("sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz") == "[REDACTED:anthropic_key]"


def test_redaction_leaves_normal_text_alone():
    text = 'def percentile(values, p):\n    """Return the p-th percentile."""  # task-list, skip'
    assert redact(text) == text


def test_truncate():
    assert truncate("short", 100) == "short"
    assert truncate("a" * 10, 4) == "aaaa...[truncated 6 bytes]"
    # "é" is 2 bytes in UTF-8: cutting at 3 bytes would split the second one.
    assert truncate("ééé", 3) == "é...[truncated 4 bytes]"

def test_deeply_nested_arguments_do_not_raise():
    (use,) = feed([
        tool(0, "toolu_1", "read_file"),
        piece(0, "[" * 10_000 + "]" * 10_000),
        stop(0),
    ])
    assert use.args is None
    assert not use.args_ok


@pytest.mark.parametrize("value", ["x", None, 123, []])
def test_message_helpers_reject_non_dict_inputs(value):
    assert tool_uses_from_message(value) == []
    assert new_tool_results(value) == []