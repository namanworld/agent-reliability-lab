"""M3.1 Step 1 spec: faults in the suite file, and which call a fault applies to.

Pure data and logic: no proxy, no processes. Steps 2-4 build on Fault and fault_for_call.
"""

import pytest

from arl.suite import ERROR_TYPES, Case, Fault, SuiteError, fault_for_call, load_suite


def suite_with_faults(faults_yaml: str):
    return load_suite(
        'agent: {command: ["a", "{question}"]}\n'
        f"cases: [{{id: c, question: q, faults: {faults_yaml}}}]"
    )


def faults_of(faults_yaml: str) -> tuple[Fault, ...]:
    return suite_with_faults(faults_yaml).cases[0].faults


# --- parsing: the four kinds ----------------------------------------------------------------------

def test_status_fault():
    assert faults_of("[{on_call: 1, kind: status, status: 529}]") == (Fault("status", 1, status=529),)


def test_status_fault_with_retry_after_and_times():
    (fault,) = faults_of("[{on_call: 2, times: 3, kind: status, status: 429, retry_after_s: 0}]")
    assert fault == Fault("status", 2, times=3, status=429, retry_after_s=0)


def test_delay_fault():
    assert faults_of("[{on_call: 1, kind: delay, seconds: 2.5}]") == (Fault("delay", 1, seconds=2.5),)
    (whole,) = faults_of("[{on_call: 1, kind: delay, seconds: 20}]")
    assert whole.seconds == 20.0 and isinstance(whole.seconds, float)


@pytest.mark.parametrize("kind", ["stream_error", "cut_stream"])
def test_stream_faults(kind):
    assert faults_of(f"[{{on_call: 1, kind: {kind}, after_events: 0}}]") == (Fault(kind, 1, after_events=0),)


def test_several_faults_keep_their_order():
    faults = faults_of("[{on_call: 3, kind: delay, seconds: 1}, {on_call: 1, kind: status, status: 500}]")
    assert [f.on_call for f in faults] == [3, 1]


def test_no_faults():
    assert load_suite('agent: {command: ["a", "{question}"]}\ncases: [{id: c, question: q}]').cases[0].faults == ()
    assert faults_of("[]") == ()


def test_every_allowed_status_has_an_anthropic_error_type():
    assert ERROR_TYPES == {400: "invalid_request_error", 429: "rate_limit_error",
                           500: "api_error", 529: "overloaded_error"}
    for status in ERROR_TYPES:
        assert faults_of(f"[{{on_call: 1, kind: status, status: {status}}}]")[0].status == status


def test_case_stays_hashable_and_old_constructors_still_work():
    case = suite_with_faults("[{on_call: 1, kind: status, status: 529}]").cases[0]
    assert hash(case)
    assert Case("c", "q", 1, case.expect).faults == ()


# --- parsing: errors say where ---------------------------------------------------------------------

@pytest.mark.parametrize("faults, where", [
    ("{on_call: 1, kind: status, status: 529}", "cases[0].faults"),               # not a list
    ("[529]", "cases[0].faults[0]"),                                               # not a mapping
    ("[{kind: status, status: 529}]", "cases[0].faults[0]"),                       # missing on_call
    ("[{on_call: 1, status: 529}]", "cases[0].faults[0]"),                         # missing kind
    ("[{on_call: 1, kind: explode}]", "cases[0].faults[0].kind"),                  # unknown kind
    ("[{on_call: 1, kind: [status]}]", "cases[0].faults[0].kind"),                 # kind not a string
    ("[{on_call: 0, kind: status, status: 529}]", "cases[0].faults[0].on_call"),
    ("[{on_call: true, kind: status, status: 529}]", "cases[0].faults[0].on_call"),  # YAML bool
    ("[{on_call: 1.5, kind: status, status: 529}]", "cases[0].faults[0].on_call"),
    ("[{on_call: 1, times: 0, kind: status, status: 529}]", "cases[0].faults[0].times"),
    ("[{on_call: 1, kind: status}]", "cases[0].faults[0]"),                        # status required
    ("[{on_call: 1, kind: status, status: 503}]", "cases[0].faults[0].status"),    # not in ERROR_TYPES
    ("[{on_call: 1, kind: status, status: '529'}]", "cases[0].faults[0].status"),  # string, not int
    ("[{on_call: 1, kind: status, status: 429, retry_after_s: -1}]", "cases[0].faults[0].retry_after_s"),
    ("[{on_call: 1, kind: delay}]", "cases[0].faults[0]"),                         # seconds required
    ("[{on_call: 1, kind: delay, seconds: 0}]", "cases[0].faults[0].seconds"),
    ("[{on_call: 1, kind: delay, seconds: 601}]", "cases[0].faults[0].seconds"),   # above the cap
    ("[{on_call: 1, kind: delay, seconds: .inf}]", "cases[0].faults[0].seconds"),
    ("[{on_call: 1, kind: cut_stream}]", "cases[0].faults[0]"),                    # after_events required
    ("[{on_call: 1, kind: stream_error, after_events: -1}]", "cases[0].faults[0].after_events"),
])
def test_invalid_faults(faults, where):
    with pytest.raises(SuiteError) as info:
        suite_with_faults(faults)
    assert str(info.value).startswith(where), str(info.value)


@pytest.mark.parametrize("faults", [
    "[{on_call: 1, kind: delay, seconds: 1, status: 529}]",           # status belongs to kind status
    "[{on_call: 1, kind: status, status: 529, after_events: 2}]",     # after_events belongs to streams
    "[{on_call: 1, kind: cut_stream, after_events: 1, seconds: 2}]",
    "[{on_call: 1, kind: delay, seconds: 1, retry_after_s: 2}]",      # retry-after only for status
])
def test_keys_of_another_kind_are_unknown(faults):
    with pytest.raises(SuiteError, match=r"^cases\[0\]\.faults\[0\]: unknown key"):
        suite_with_faults(faults)


@pytest.mark.parametrize("faults, call", [
    ("[{on_call: 1, kind: status, status: 529}, {on_call: 1, kind: delay, seconds: 1}]", 1),
    ("[{on_call: 1, times: 2, kind: status, status: 529}, {on_call: 2, kind: delay, seconds: 1}]", 2),
    ("[{on_call: 3, kind: delay, seconds: 1}, {on_call: 2, times: 3, kind: status, status: 500}]", 3),
])
def test_two_faults_on_one_call_are_rejected(faults, call):
    with pytest.raises(SuiteError) as info:
        suite_with_faults(faults)
    message = str(info.value)
    assert message.startswith("cases[0].faults[1]") and f"call {call}" in message, message


def test_back_to_back_faults_are_fine():
    faults = faults_of("[{on_call: 1, times: 2, kind: status, status: 529}, {on_call: 3, kind: delay, seconds: 1}]")
    assert len(faults) == 2


# --- fault_for_call ----------------------------------------------------------------------------------

OVERLOAD = Fault("status", 2, times=3, status=529)
SLOW = Fault("delay", 6, seconds=1.0)


@pytest.mark.parametrize("call, expected", [
    (1, None), (2, OVERLOAD), (3, OVERLOAD), (4, OVERLOAD), (5, None), (6, SLOW), (7, None),
])
def test_fault_for_call(call, expected):
    assert fault_for_call((OVERLOAD, SLOW), call) == expected


def test_no_faults_means_no_fault():
    assert fault_for_call((), 1) is None
