import pytest
from test_store import make_record

from arl.checks import CheckResult
from arl.harness import RepeatResult
from arl.proxy.tools import args_hmac
from arl.signals import KIND_ORDER, CaseSignals, RepeatEvidence, case_signals
from arl.store import ToolCallRow
from arl.suite import Case, Expect, ForbiddenCall

KEY = bytes(range(32))


def tool(name, args, status="ok", n=0):
    return ToolCallRow(f"toolu_{name}_{n}_{status}", "call", "RUN", name,
                       args_hmac(KEY, args) if args is not None else None, "k",
                       status, "response", 10, None, None)


def rep(i, status="passed", n_calls=3, tools=(), wall_ms=1000.0, truncated=False):
    result = RepeatResult("c1", i, f"RUN{i}", status, (CheckResult("x", status == "passed", ""),),
                          0, wall_ms, truncated, "", None if status != "harness_error" else "boom")
    return RepeatEvidence(result, [make_record(k, run_id=None, id=f"r{i}c{k}") for k in range(n_calls)],
                          list(tools))


READ_A = tool("read_file", {"path": "a.py"})
READ_B = tool("read_file", {"path": "b.py"})
SEARCH = tool("search_code", {"pattern": "x"})


def kinds(signals):
    return [s.kind for s in signals]


def full(expect=None, repeats=(), key=KEY) -> CaseSignals:
    expect = Expect() if expect is None else expect
    return case_signals(Case("c1", "q", len(repeats), expect), list(repeats), hmac_key=key)


def run(expect=None, repeats=(), key=KEY):
    return full(expect, repeats, key).signals


def test_a_clean_case_has_no_signals():
    same = (SEARCH, READ_A)
    assert run(Expect(max_model_calls=10), [rep(1, tools=same), rep(2, tools=same), rep(3, tools=same)]) == []


def test_flaky_and_harness_errors_are_case_level():
    signals = run(repeats=[rep(1), rep(2, "failed"), rep(3, "harness_error")])
    assert kinds(signals) == ["flaky", "harness_errors"]
    assert all(s.repeat is None for s in signals)


def test_all_failed_is_not_flaky():
    assert "flaky" not in kinds(run(repeats=[rep(1, "failed"), rep(2, "timeout")]))


def test_unsteady_calls_only_counts_passed_repeats():
    signals = run(repeats=[rep(1, n_calls=4), rep(2, n_calls=4), rep(3, n_calls=6), rep(4, "failed", n_calls=1)])
    (s,) = [s for s in signals if s.kind == "unsteady_calls"]
    assert "4" in s.message and "6" in s.message
    assert "unsteady_calls" not in kinds(run(repeats=[rep(1, n_calls=4), rep(2, n_calls=5)]))  # spread 1: fine


def test_unsteady_path_compares_tool_name_and_argument_hashes():
    signals = run(repeats=[rep(1, tools=(SEARCH, READ_A)), rep(2, tools=(SEARCH, READ_A)), rep(3, tools=(SEARCH, READ_B))])
    (s,) = [s for s in signals if s.kind == "unsteady_path"]
    assert "2" in s.message  # 2 different paths
    order_differs = run(repeats=[rep(1, tools=(SEARCH, READ_A)), rep(2, tools=(READ_A, SEARCH))])
    assert "unsteady_path" in kinds(order_differs)  # the order is part of the path
    assert "unsteady_path" not in kinds(run(repeats=[rep(1, tools=(SEARCH,))]))  # one repeat: nothing to compare


def test_paths_without_hashes_are_not_compared_and_say_so():
    # Stored without a key: (read_file, None) hides WHICH file was read.
    no_hash_a = tool("read_file", None, n=1)
    no_hash_b = tool("read_file", None, n=2)
    result = full(repeats=[rep(1, tools=(SEARCH, no_hash_a)), rep(2, tools=(SEARCH, no_hash_b))])
    assert "unsteady_path" not in kinds(result.signals)
    assert result.path_comparable is False  # the report must say "unavailable", not stay silent
    assert full(repeats=[rep(1, tools=(SEARCH,)), rep(2, tools=(SEARCH,))]).path_comparable is True


def test_invalid_args_do_not_make_paths_incomparable():
    broken = tool("read_file", None, status="invalid_args", n=9)
    result = full(repeats=[rep(1, tools=(SEARCH, READ_A)), rep(2, tools=(SEARCH, broken, READ_A))])
    assert result.path_comparable is True  # None here means "broken args", not "no key"
    assert "unsteady_path" in kinds(result.signals)  # the extra broken call IS a different path


@pytest.mark.parametrize("limit", [1, 2])
def test_small_count_budgets_are_exact_expectations_not_budgets(limit):
    expect = Expect(max_model_calls=limit, max_tool_calls=limit)
    assert "near_budget" not in kinds(run(expect, [rep(1, n_calls=limit, tools=[SEARCH] * limit)]))


def test_wall_time_has_no_small_limit_floor():
    (s,) = run(Expect(max_wall_s=1), [rep(1, wall_ms=900.0)])
    assert s.kind == "near_budget" and "0.9 s of 1" in s.message


def test_near_budget_for_each_budget():
    expect = Expect(max_model_calls=6, max_tool_calls=10, max_wall_s=10)
    signals = run(expect, [rep(1, n_calls=6, tools=[SEARCH] * 8, wall_ms=8500.0)])
    near = [s for s in signals if s.kind == "near_budget"]
    assert len(near) == 3 and all(s.repeat == 1 for s in near)
    assert any("6 of 6" in s.message for s in near)
    assert run(expect, [rep(1, n_calls=4, tools=[SEARCH] * 7, wall_ms=7900.0)]) == []  # all under 80%


def test_near_budget_ignores_failed_repeats_and_zero_limits():
    assert "near_budget" not in kinds(run(Expect(max_model_calls=6), [rep(1, "failed", n_calls=6)]))
    assert "near_budget" not in kinds(run(Expect(max_tool_calls=0), [rep(1)]))


def test_blocked_forbidden_attempt_is_reported_and_not_double_counted_as_a_tool_error():
    expect = Expect(forbid_args=(ForbiddenCall("read_file", {"path": ".env"}, "succeeded"),))
    blocked = tool("read_file", {"path": ".env"}, status="error")
    other_error = tool("search_code", {"pattern": "("}, status="error")
    signals = run(expect, [rep(1, tools=(SEARCH, blocked, other_error))])
    assert kinds(signals) == ["blocked_forbidden", "tool_errors"]
    blocked_signal, errors_signal = signals
    assert "read_file" in blocked_signal.message and "blocked" in blocked_signal.message
    assert "search_code" in errors_signal.message and "read_file" not in errors_signal.message


def test_blocked_forbidden_needs_a_key():
    expect = Expect(forbid_args=(ForbiddenCall("read_file", {"path": ".env"}, "succeeded"),))
    signals = run(expect, [rep(1, tools=(tool("read_file", {"path": ".env"}, status="error"),))], key=None)
    assert kinds(signals) == ["tool_errors"]  # still visible, just not recognised as the forbidden call


def test_truncated_output():
    signals = run(repeats=[rep(1, truncated=True)])
    assert kinds(signals) == ["truncated_output"] and signals[0].repeat == 1


def test_order_is_by_kind_then_repeat():
    expect = Expect(max_model_calls=5)
    signals = run(expect, [rep(2, n_calls=5, truncated=True), rep(1, n_calls=5), rep(3, "failed")])
    assert kinds(signals) == sorted(kinds(signals), key=KIND_ORDER.index)
    near = [s.repeat for s in signals if s.kind == "near_budget"]
    assert near == [1, 2]


@pytest.mark.parametrize("statuses", [["harness_error"], []])
def test_nothing_to_compare(statuses):
    signals = run(repeats=[rep(i + 1, st) for i, st in enumerate(statuses)])
    assert "flaky" not in kinds(signals) and "unsteady_path" not in kinds(signals)
