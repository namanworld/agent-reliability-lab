"""Spec for M3.5: the pure parts of the proxy load test (src/arl/proxy/load.py).

The script (scripts/load_proxy.py) starts servers and opens hundreds of streams; that part is I/O.
These functions decide whether its numbers and its correctness verdict are RIGHT, so they're tested.
"""

import pytest

from arl.proxy.load import (
    DEFAULT_LEVELS,
    MAX_CONCURRENCY,
    MAX_REQUESTS_PER_LEVEL,
    LevelResult,
    Sample,
    attribution_problems,
    check_local,
    parse_levels,
    summarize_level,
)

# ------------------------------------------------------------------ safety: caps and local-only


def test_defaults_and_caps():
    assert DEFAULT_LEVELS == (1, 10, 50, 100, 200)
    assert MAX_CONCURRENCY == 500 and MAX_REQUESTS_PER_LEVEL == 5000


@pytest.mark.parametrize("text, levels", [("1", (1,)), ("1,10,50", (1, 10, 50)), (" 1, 20 ", (1, 20)),
                                          ("500", (500,))])
def test_parse_levels(text, levels):
    assert parse_levels(text) == levels


@pytest.mark.parametrize(
    "text, match",
    [("", "comma"), ("1,,5", "comma"), ("a,2", "whole"), ("1.5", "whole"), ("0,5", "at least 1"),
     ("-3", "at least 1"), ("501", "at most 500"), ("10,5", "increasing"), ("5,5", "increasing")],
)
def test_bad_levels_are_refused(text, match):
    with pytest.raises(ValueError, match=match):
        parse_levels(text)


@pytest.mark.parametrize("url", ["http://127.0.0.1:8792", "http://localhost:8792/v1", "http://[::1]:9"])
def test_local_upstreams_are_allowed(url):
    check_local(url)


@pytest.mark.parametrize(
    "url",
    ["https://api.anthropic.com", "http://api.anthropic.com", "https://127.0.0.1:8792",
     "http://10.0.0.5:8792", "http://127.0.0.1.evil.com", "http://localhost.evil.com:80", "127.0.0.1:8792"],
)
def test_anything_that_could_reach_a_real_api_is_refused(url):
    with pytest.raises(ValueError, match="only run against this machine"):
        check_local(url)


# ------------------------------------------------------------------ summarize one level


def ok(ttfb, total):
    return Sample(True, ttfb, total)


def test_percentiles_use_only_ok_samples_and_errors_are_counted_by_kind():
    samples = [ok(1.0, 10.0), ok(3.0, 30.0), ok(2.0, 20.0),
               Sample(False, error="HTTP 502"), Sample(False, error="ReadTimeout"),
               Sample(False, error="HTTP 502"), Sample(False)]
    r = summarize_level(50, samples, wall_s=2.0)
    assert (r.concurrency, r.n, r.ok) == (50, 7, 3)
    assert r.errors == {"HTTP 502": 2, "ReadTimeout": 1, "unknown": 1}
    assert (r.ttfb_p50, r.total_p50) == (2.0, 20.0)
    assert r.ttfb_p95 == pytest.approx(2.9) and r.total_p95 == pytest.approx(29.0)
    assert r.throughput_rps == 1.5  # 3 ok in 2 s: failures don't count as throughput


def test_errors_are_listed_in_a_stable_order():
    r = summarize_level(1, [Sample(False, error="b"), Sample(False, error="a")], wall_s=1.0)
    assert list(r.errors) == ["a", "b"]


def test_all_failed_has_no_timings():
    r = summarize_level(10, [Sample(False, error="ConnectError")] * 3, wall_s=1.0)
    assert r == LevelResult(10, 3, 0, {"ConnectError": 3}, None, None, None, None, 0.0)


def test_wall_time_must_be_positive():
    with pytest.raises(ValueError):
        summarize_level(1, [ok(1, 1)], wall_s=0)


# ------------------------------------------------------------------ correctness: every call, once, right run


def test_clean_run_has_no_problems():
    expected = {"r1": 200, "r2": 200}
    assert attribution_problems(expected, [("r1", 200, 200), ("r2", 200, 200)]) == []


def test_every_kind_of_problem_is_reported_sorted():
    expected = {"r1": 200, "r2": 200, "r3": 200, "r4": 200}
    rows = [
        ("r1", 200, 200), ("r1", 200, 200),   # duplicate
        ("r2", 502, None),                     # failed upstream, no tokens
        # r3 missing
        ("r4", 200, 150),                      # wrong token count
        ("r9", 200, 200),                      # a run we never sent
        (None, 200, 200),                      # a call recorded without a run
    ]
    assert attribution_problems(expected, rows) == sorted([
        "duplicate: r1 (2 rows)",
        "status: r2 502",
        "tokens: r2 None != 200",
        "missing: r3",
        "tokens: r4 150 != 200",
        "unexpected: r9",
        "unexpected: None",
    ])


def test_nothing_recorded_means_everything_missing():
    assert attribution_problems({"a": 1, "b": 1}, []) == ["missing: a", "missing: b"]
