import json

import pytest

from arl.proxy.bench import fake_stream_bytes, run_order, split_chunks, summarize
from arl.proxy.record import CallRecorder
from arl.proxy.sse import SSEParser


def events_of(data: bytes):
    parser = SSEParser()
    return [*parser.feed(data), *parser.flush()]


def test_fake_stream_has_the_right_event_sequence():
    events = events_of(fake_stream_bytes(3))
    types = [json.loads(e.data)["type"] for e in events]
    assert types == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert all(e.event == json.loads(e.data)["type"] for e in events)


def test_fake_stream_is_recorded_like_a_real_one():
    recorder = CallRecorder({"model": "fake", "stream": True}, stream=True)
    for i, event in enumerate(events_of(fake_stream_bytes(50))):
        recorder.on_event(event, float(i))
    record = recorder.finish(status=200, total_ms=1.0)
    assert record.outcome == "completed"
    assert record.stop_reason == "end_turn"
    assert record.output_tokens == 50
    assert record.ttft_ms is not None


def test_fake_stream_rejects_zero_deltas():
    with pytest.raises(ValueError):
        fake_stream_bytes(0)


@pytest.mark.parametrize("n", [1, 2, 7, 200])
def test_split_chunks_keeps_all_bytes_in_order(n):
    data = fake_stream_bytes(40)
    chunks = split_chunks(data, n)
    assert b"".join(chunks) == data
    assert len(chunks) == n
    sizes = [len(c) for c in chunks]
    assert max(sizes) - min(sizes) <= 1


def test_split_chunks_never_makes_empty_pieces():
    assert split_chunks(b"abc", 10) == [b"a", b"b", b"c"]


def test_split_chunks_rejects_zero():
    with pytest.raises(ValueError):
        split_chunks(b"abc", 0)


def test_run_order_is_paired():
    order = run_order(50, seed=1)
    assert len(order) == 100
    for i in range(0, 100, 2):
        assert sorted(order[i : i + 2]) == ["direct", "proxy"]


def test_run_order_randomizes_within_pairs_and_is_reproducible():
    order = run_order(50, seed=1)
    firsts = {order[i] for i in range(0, 100, 2)}
    assert firsts == {"direct", "proxy"}  # not always the same one first
    assert run_order(50, seed=1) == order


def test_summarize_uses_the_pairing():
    # Drift: both paths get slower over time. The proxy always adds exactly 2 ms.
    direct = [10.0, 20.0, 30.0, 40.0, 50.0]
    proxy = [12.0, 22.0, 32.0, 42.0, 52.0]
    s = summarize(direct, proxy)
    assert s["n"] == 5
    assert s["direct_p50"] == 30.0
    assert s["proxy_p50"] == 32.0
    assert s["overhead_p50"] == 2.0


def test_summarize_median_of_differences_differs_from_difference_of_medians():
    direct = [10.0, 10.0, 50.0]
    proxy = [11.0, 60.0, 51.0]
    s = summarize(direct, proxy)
    assert s["overhead_p50"] == 1.0  # differences: 1, 50, 1
    assert s["proxy_p50"] - s["direct_p50"] == 41.0  # 51 - 10: misleading


def test_summarize_rejects_mismatched_or_empty_input():
    with pytest.raises(ValueError):
        summarize([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        summarize([], [])
