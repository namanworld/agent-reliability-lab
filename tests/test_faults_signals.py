"""M3.1 Step 4 spec: what signals and the report say about faults.

Two new signal kinds (signals never change a status or the exit code):
  fault_not_reached  any VALID repeat (passed, failed, timeout, crashed; not harness_error) where a planned
                     faulted call didn't get its fault: the agent never made that call, or the fault
                     didn't apply (a stream fault on a non-streaming call, or a stream that ended first).
                     The status says how the agent did; this says the TEST didn't run as planned.
                     "planned faults did not fire on call(s) 2, 3 (the run made 1 model call)"
  recovered          a PASSED repeat in which at least one fault was injected: it got through.
                     "passed despite 1 injected fault(s); first: status 529 on call 1, next call 1.5 s after it"
                     The wait is from the END of the faulted call to the START of the next one: how long the
                     agent backed off. "no model call after it" when the faulted call was the last one.
KIND_ORDER: fault_not_reached right after harness_errors (both are about the measurement), recovered last.

Helpers in signals.py, shared with the report:
  injected_calls(calls)     [(1-based call number, call.injected)] for calls with a fault injected
  planned_fault_calls(case) every call number some fault is planned for, ascending, no duplicates

Report: a repeat's "Model calls: 2" becomes "Model calls: 2 (1 injected: call 1 status 529)".
"""

from dataclasses import replace

import pytest
from test_signals import KEY
from test_store import make_record

from arl.checks import CheckResult
from arl.harness import RepeatResult
from arl.report import injected_note
from arl.signals import (
    KIND_ORDER,
    RepeatEvidence,
    case_signals,
    injected_calls,
    planned_fault_calls,
)
from arl.suite import Case, Expect, Fault

OVERLOAD = Fault("status", 1, status=529)


def call(n, injected=None, start="2026-12-05T10:00:00.000Z", total_ms=200.0):
    return replace(make_record(n, run_id=None, id=f"c{n}"), injected=injected, started_at=start,
                   total_ms=total_ms, outcome="injected" if injected else "completed")


def rep(i, calls, status="passed"):
    result = RepeatResult("c1", i, f"RUN{i}", status, (CheckResult("x", status == "passed", ""),),
                          0, 1000.0, False, "", "boom" if status == "harness_error" else None)
    return RepeatEvidence(result, calls, [])


def signals_for(faults, repeats, expect=None):
    case = Case("c1", "q", len(repeats), expect or Expect(), tuple(faults))
    return case_signals(case, list(repeats), hmac_key=KEY).signals


def kinds(signals):
    return [s.kind for s in signals]


RETRIED = [call(1, "status 529", start="2026-12-05T10:00:00.000Z", total_ms=500.0),
           call(2, None, start="2026-12-05T10:00:02.000Z")]


# --- helpers -------------------------------------------------------------------------------------------

def test_injected_calls_numbers_from_one():
    assert injected_calls([call(1), call(2, "status 529"), call(3, "delay 2s")]) == [
        (2, "status 529"), (3, "delay 2s")]
    assert injected_calls([]) == []


def test_planned_fault_calls():
    case = Case("c", "q", 1, Expect(), (Fault("status", 2, times=2, status=529), Fault("delay", 6, seconds=1.0)))
    assert planned_fault_calls(case) == [2, 3, 6]
    assert planned_fault_calls(Case("c", "q", 1, Expect())) == []


def test_kind_order():
    assert KIND_ORDER.index("fault_not_reached") == KIND_ORDER.index("harness_errors") + 1
    assert KIND_ORDER.index("recovered") == KIND_ORDER.index("truncated_output") + 1  # M3.2 kinds may follow


# --- recovered -------------------------------------------------------------------------------------------

def test_recovered_with_the_back_off_time():
    (signal,) = signals_for([OVERLOAD], [rep(1, RETRIED)])
    assert signal.kind == "recovered" and signal.repeat == 1
    assert "1 injected" in signal.message and "status 529" in signal.message and "call 1" in signal.message
    assert "1.5 s" in signal.message  # ended at 0.5 s, next call started at 2.0 s


def test_recovered_counts_every_injected_call():
    calls = [call(1, "status 529"), call(2, "status 529"), call(3, "status 529"), call(4)]
    (signal,) = signals_for([Fault("status", 1, times=3, status=529)], [rep(1, calls)])
    assert "3 injected" in signal.message


def test_fault_on_the_last_call_says_so():
    calls = [call(1), call(2, "stream_error after 3 events")]
    (signal,) = signals_for([Fault("stream_error", 2, after_events=3)], [rep(1, calls)])
    assert signal.kind == "recovered" and "no model call after it" in signal.message


@pytest.mark.parametrize("status", ["failed", "crashed", "timeout"])
def test_no_recovered_signal_unless_passed(status):
    assert "recovered" not in kinds(signals_for([OVERLOAD], [rep(1, RETRIED, status)]))


def test_no_fault_signals_without_faults():
    assert signals_for([], [rep(1, [call(1)])]) == []


# --- fault_not_reached --------------------------------------------------------------------------------------

def test_the_agent_never_made_the_faulted_call():
    (signal,) = signals_for([Fault("status", 2, status=529)], [rep(1, [call(1)])])
    assert signal.kind == "fault_not_reached" and signal.repeat == 1
    assert "call(s) 2" in signal.message and "1 model call" in signal.message


def test_the_call_happened_but_the_fault_did_not_apply():
    """A stream fault on a non-streaming call, or after more events than the stream had: injected is None."""
    (signal,) = signals_for([Fault("cut_stream", 1, after_events=500)], [rep(1, [call(1)])])
    assert signal.kind == "fault_not_reached" and "call(s) 1" in signal.message


def test_lists_every_missed_call():
    faults = [Fault("status", 1, status=529), Fault("status", 3, times=2, status=500)]
    calls = [call(1, "status 529"), call(2)]
    found = signals_for(faults, [rep(1, calls)])
    (missed,) = [s for s in found if s.kind == "fault_not_reached"]
    assert "3, 4" in missed.message and "2 model calls" in missed.message
    assert "recovered" in kinds(found)  # the fault that DID fire was survived


@pytest.mark.parametrize("status", ["passed", "failed", "crashed", "timeout"])
def test_reported_for_every_valid_repeat(status):
    assert kinds(signals_for([Fault("status", 2, status=529)], [rep(1, [call(1)], status)])) == ["fault_not_reached"]


def test_not_reported_for_harness_errors():
    assert kinds(signals_for([Fault("status", 2, status=529)], [rep(1, [], "harness_error")])) == ["harness_errors"]


def test_one_signal_per_repeat_in_repeat_order():
    found = signals_for([Fault("status", 2, status=529)], [rep(2, [call(1)]), rep(1, [call(1)])])
    assert [(s.kind, s.repeat) for s in found] == [("fault_not_reached", 1), ("fault_not_reached", 2)]


# --- report -----------------------------------------------------------------------------------------------

def test_injected_note():
    assert injected_note([call(1)]) == ""
    assert injected_note(RETRIED) == " (1 injected: call 1 status 529)"
    two = [call(1, "status 529"), call(2, "delay 2s"), call(3)]
    assert injected_note(two) == " (2 injected: call 1 status 529, call 2 delay 2s)"
