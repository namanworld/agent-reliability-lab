"""Spec for building a call record (src/arl/proxy/record.py). Make these pass."""

import json
import re

from proxy_fixtures import API_KEY, NON_STREAM_BODY, REQUEST, STREAM_BYTES

from arl.proxy.record import CallRecorder, append_jsonl
from arl.proxy.sse import SSEEvent, SSEParser


def record_from_stream(times: list[float] | None = None):
    events = SSEParser().feed(STREAM_BYTES)
    times = times or [float(10 * (i + 1)) for i in range(len(events))]  # 10, 20, 30, ... ms
    rec = CallRecorder({**REQUEST, "stream": True}, stream=True)
    for event, ms in zip(events, times, strict=True):
        rec.on_event(event, ms)
    return rec.finish(status=200, total_ms=200.0)


def test_streamed_call_summary():
    r = record_from_stream()
    assert r.model == "claude-haiku-5-5" and r.stream is True and r.status == 200
    assert r.outcome == "completed"
    assert r.input_tokens == 20 + 1300 + 0  # uncached + cache read + cache write
    assert r.cache_read_tokens == 1300 and r.cache_write_tokens == 0
    assert r.output_tokens == 42
    assert r.stop_reason == "tool_use"
    assert r.tool_calls == ["search_code"]
    assert r.total_ms == 200.0 and r.error is None


def test_ttft_is_first_visible_output_not_first_event():
    # Event order: message_start(10) ping(20) block_start(30) "\n"(40) "Let me search."(50) ...
    # message_start, ping and a whitespace-only delta are not visible output.
    assert record_from_stream().ttft_ms == 50.0


def test_non_streamed_call_summary():
    rec = CallRecorder(REQUEST, stream=False)
    rec.on_json(NON_STREAM_BODY, elapsed_ms=900.0)
    r = rec.finish(status=200, total_ms=900.0)
    assert r.stream is False
    assert r.outcome == "completed"
    assert r.input_tokens == 10 + 0 + 900 and r.cache_write_tokens == 900
    assert r.output_tokens == 15 and r.stop_reason == "tool_use"
    assert r.tool_calls == ["read_file"]


def test_records_get_unique_ids_and_a_start_time():
    a, b = record_from_stream(), record_from_stream()
    assert a.id != b.id and a.started_at


def test_started_at_has_millisecond_precision():
    rec = CallRecorder(REQUEST, stream=False)
    assert re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z",
        rec.started_at,
    )


def test_run_id_is_captured_when_recorder_is_created():
    run_id = "01JDQ0000000000000000000AA"
    rec = CallRecorder(REQUEST, stream=False, run_id=run_id)
    assert rec.finish(status=200, total_ms=1.0).run_id == run_id


def test_append_jsonl_writes_one_json_line_per_record(tmp_path):
    path = tmp_path / "records" / "calls.jsonl"
    append_jsonl(path, record_from_stream())
    append_jsonl(path, record_from_stream())
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["stop_reason"] == "tool_use"
    assert json.loads(lines[0])["outcome"] == "completed"
    assert API_KEY not in path.read_text()


def test_message_delta_without_usage_is_ignored():
    rec = CallRecorder(REQUEST, stream=True)
    rec.on_event(
        SSEEvent(
            "message_delta",
            '{"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
        ),
        elapsed_ms=25.0,
    )
    assert rec.stop_reason == "end_turn"
    assert rec.output_tokens is None


def test_non_object_json_is_ignored():
    rec = CallRecorder(REQUEST, stream=True)
    rec.on_event(SSEEvent("ping", "[1,2]"), elapsed_ms=25.0)
    assert rec.ttft_ms is None


def test_null_input_tokens_are_treated_as_zero():
    rec = CallRecorder(REQUEST, stream=True)
    rec.on_event(
        SSEEvent(
            "message_start",
            '{"type":"message_start","message":{"usage":'
            '{"input_tokens":null,"cache_read_input_tokens":10,'
            '"cache_creation_input_tokens":2}}}',
        ),
        elapsed_ms=25.0,
    )
    assert rec.input_tokens == 12
    assert rec.cache_read_tokens == 10
    assert rec.cache_write_tokens == 2


def test_stream_error_message_is_recorded():
    rec = CallRecorder(REQUEST, stream=True)
    rec.on_event(
        SSEEvent(
            "error",
            '{"type":"error","error":{"type":"overloaded_error",'
            '"message":"Temporarily unavailable"}}',
        ),
        elapsed_ms=25.0,
    )
    assert rec.error == "overloaded_error"
    assert rec.outcome == "upstream_error"


def test_finish_copies_tool_calls():
    rec = CallRecorder(REQUEST, stream=True)
    rec.tool_calls.append("first")
    record = rec.finish(status=200, total_ms=100.0)
    rec.tool_calls.append("second")
    assert record.tool_calls == ["first"]
