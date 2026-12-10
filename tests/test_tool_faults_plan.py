"""Spec for M3.4 L2.3a: tool faults, the plan (suite format + registry). Pure code, no proxy yet.

    cases:
      - id: read-fails-once
        question: ...
        tool_faults:
          - {tool: Read, on_call: 1, kind: deny, message: "Error: file system temporarily unavailable"}
          - {tool: Grep, on_call: 2, times: 2, kind: delay, seconds: 3}

suite.py
    TOOL_FAULT_KINDS = ("deny", "delay"); MAX_TOOL_DELAY_S = 8.0; MAX_TOOL_FAULT_MESSAGE = 500
    ToolFault(tool, kind, on_call, times=1, message=None, seconds=None)   frozen
    Case.tool_faults: tuple[ToolFault, ...] = ()   (last field); case key "tool_faults"
    parse_tool_faults(value, where) -> tuple[ToolFault, ...]
        a list of mappings; kind first (else "<where>[i].kind: must be one of deny, delay")
        deny:  keys tool, kind, on_call, message (required), times (optional)
               message non-empty, at most MAX_TOOL_FAULT_MESSAGE characters
        delay: keys tool, kind, on_call, seconds (required), times (optional)
               seconds > 0 and at most MAX_TOOL_DELAY_S (it must finish before the desk's timeout)
        tool: non-empty string, exact (case-sensitive: it's the agent's own tool name)
        on_call, times: positive ints
        two faults on the SAME tool whose call windows overlap -> SuiteError naming the call
        (different tools never clash: "Read call 1" and "Grep call 1" are different calls)
    tool_fault_for_call(faults, tool, call_number) -> ToolFault | None
    load_suite: a case with tool_faults while agent.tool_adapter is "none" -> SuiteError
        ("<where>.tool_faults: needs agent.tool_adapter ...")

proxy/tool_faults.py
    ToolFaultRegistry
        set(run_id, faults)            fresh plan, counters reset
        clear(run_id)                  forget plan, counters and fired count
        next_fault(run_id, tool)       count one more call of `tool` in this run and return the
                                       planned fault for that call (or None). No plan -> None.
        fired(run_id) -> int           how many calls got a fault so far (0 when unknown)
"""

import pytest

from arl.proxy.tool_faults import ToolFaultRegistry
from arl.suite import (
    MAX_TOOL_DELAY_S,
    MAX_TOOL_FAULT_MESSAGE,
    TOOL_FAULT_KINDS,
    Case,
    Expect,
    SuiteError,
    ToolFault,
    load_suite,
    parse_tool_faults,
    tool_fault_for_call,
)

DENY = {"tool": "Read", "on_call": 1, "kind": "deny", "message": "Error: file system temporarily unavailable"}
DELAY = {"tool": "Grep", "on_call": 2, "times": 2, "kind": "delay", "seconds": 3}


# --- parse_tool_faults -------------------------------------------------------------------------

def test_constants():
    assert TOOL_FAULT_KINDS == ("deny", "delay")
    assert MAX_TOOL_DELAY_S == 8.0 and MAX_TOOL_FAULT_MESSAGE == 500


def test_deny_and_delay():
    assert parse_tool_faults([DENY, DELAY], "f") == (
        ToolFault("Read", "deny", 1, 1, "Error: file system temporarily unavailable", None),
        ToolFault("Grep", "delay", 2, 2, None, 3),
    )


def test_case_default():
    assert Case("c", "q", 1, Expect()).tool_faults == ()


@pytest.mark.parametrize("item, match", [
    ({**DENY, "kind": "error"}, r"f\[0\]\.kind: must be one of deny, delay"),
    ({**DENY, "kind": None}, r"f\[0\]\.kind"),
    ({k: v for k, v in DENY.items() if k != "message"}, "message"),
    ({**DENY, "message": ""}, r"f\[0\]\.message"),
    ({**DENY, "message": "x" * 501}, "at most 500"),
    ({**DENY, "seconds": 1}, "seconds"),                       # wrong extra key for deny
    ({k: v for k, v in DELAY.items() if k != "seconds"}, "seconds"),
    ({**DELAY, "seconds": 0}, r"f\[0\]\.seconds"),
    ({**DELAY, "seconds": 8.5}, "at most 8"),
    ({**DELAY, "message": "x"}, "message"),                    # wrong extra key for delay
    ({**DENY, "tool": ""}, r"f\[0\]\.tool"),
    ({**DENY, "on_call": 0}, r"f\[0\]\.on_call"),
    ({**DENY, "times": 0}, r"f\[0\]\.times"),
    ({**DENY, "extra": 1}, "extra"),
])
def test_invalid_items(item, match):
    with pytest.raises(SuiteError, match=match):
        parse_tool_faults([item], "f")


def test_not_a_list_or_not_a_mapping():
    with pytest.raises(SuiteError, match="must be a list"):
        parse_tool_faults(DENY, "f")
    with pytest.raises(SuiteError, match=r"f\[0\]: must be a mapping"):
        parse_tool_faults(["deny"], "f")


def test_same_tool_overlap_is_rejected():
    with pytest.raises(SuiteError, match="Read call 2 already has a fault"):
        parse_tool_faults([{**DENY, "times": 2}, {**DENY, "on_call": 2}], "f")


def test_same_tool_back_to_back_and_different_tools_are_fine():
    parse_tool_faults([{**DENY, "times": 2}, {**DENY, "on_call": 3}], "f")
    parse_tool_faults([DENY, {**DENY, "tool": "Grep"}], "f")


def test_tool_names_are_case_sensitive():
    assert len(parse_tool_faults([DENY, {**DENY, "tool": "read"}], "f")) == 2


# --- tool_fault_for_call -----------------------------------------------------------------------

def test_tool_fault_for_call():
    faults = parse_tool_faults([DENY, DELAY], "f")
    assert tool_fault_for_call(faults, "Read", 1).kind == "deny"
    assert tool_fault_for_call(faults, "Read", 2) is None
    assert [tool_fault_for_call(faults, "Grep", n) is not None for n in (1, 2, 3, 4)] == [False, True, True, False]
    assert tool_fault_for_call(faults, "Bash", 1) is None


# --- load_suite --------------------------------------------------------------------------------

def suite_yaml(adapter):
    return (f'agent: {{command: ["claude", "-p", "{{question}}"], tool_adapter: {adapter}}}\n'
            'cases: [{id: c, question: q, tool_faults: [{tool: Read, on_call: 1, kind: deny, message: boom}]}]')


def test_tool_faults_load_with_an_adapter():
    (case,) = load_suite(suite_yaml("claude_code")).cases
    assert case.tool_faults == (ToolFault("Read", "deny", 1, 1, "boom", None),)


def test_tool_faults_need_an_adapter():
    with pytest.raises(SuiteError, match=r"cases\[0\]\.tool_faults: needs agent.tool_adapter"):
        load_suite(suite_yaml("none"))


# --- ToolFaultRegistry -------------------------------------------------------------------------

def test_registry_counts_per_tool():
    registry = ToolFaultRegistry()
    registry.set("R1", parse_tool_faults([{**DENY, "on_call": 2}], "f"))
    assert registry.next_fault("R1", "Read") is None          # 1st Read
    assert registry.next_fault("R1", "Grep") is None          # other tools don't move Read's counter
    assert registry.next_fault("R1", "Read").kind == "deny"   # 2nd Read
    assert registry.next_fault("R1", "Read") is None          # 3rd Read
    assert registry.fired("R1") == 1


def test_registry_runs_are_separate_and_clear_forgets():
    registry = ToolFaultRegistry()
    plan = parse_tool_faults([DENY], "f")
    registry.set("R1", plan)
    registry.set("R2", plan)
    assert registry.next_fault("R1", "Read") is not None
    assert registry.next_fault("R2", "Read") is not None      # R2 has its own counter
    registry.clear("R1")
    assert registry.next_fault("R1", "Read") is None and registry.fired("R1") == 0
    assert registry.fired("R2") == 1


def test_set_again_starts_fresh():
    registry = ToolFaultRegistry()
    plan = parse_tool_faults([DENY], "f")
    registry.set("R1", plan)
    registry.next_fault("R1", "Read")
    registry.set("R1", plan)
    assert registry.fired("R1") == 0
    assert registry.next_fault("R1", "Read") is not None      # counted from 1 again


def test_no_plan_means_no_fault():
    assert ToolFaultRegistry().next_fault("R9", "Read") is None
    assert ToolFaultRegistry().fired("R9") == 0
