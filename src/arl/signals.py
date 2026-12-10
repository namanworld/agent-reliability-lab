"""M2.5 Step 1: signals. "Passed, but look at this."

Pass/fail answers "did it work?". Signals answer "how close was it, and what else happened?",
from data the trace already has. ARL computes them (decided in M2.5 design: the reader gets
them without writing extra checks). They never change a status or the exit code.

KINDS (in this order in the output; within a kind, repeat-level signals by repeat number)
    case level, from all repeats of a case
      flaky             valid repeats disagree: some passed, some didn't
      harness_errors    some repeats are harness errors (ARL couldn't measure them)
      fault_not_reached a valid repeat missed one or more planned injected faults
      unsteady_calls    PASSED repeats' model call counts differ by >= 2 (e.g. 4, 4, 6)
      unsteady_path     PASSED repeats (>= 2) took different tool paths. A path is the ordered
                        tuple of (tool name, args_hmac) over the repeat's tool calls. This is
                        intentionally strict: different searches count as different paths even
                        when they end at the same file. Cut-off tool calls are omitted because
                        the agent never received a complete step. No content needed: equal
                        arguments give equal HMACs.
                        If any of those tool calls has no args_hmac (no key when stored), paths
                        can't be compared reliably: (read_file, None) hides WHICH file. Then emit
                        no unsteady_path, and set `path_comparable=False` in the result (see
                        CaseSignals) so the report can say "path comparison unavailable".
                        Skipping silently would make "unknown" look like "identical".
    repeat level, only for PASSED repeats (a failure already says enough)
      near_budget       used >= near_budget (default 80%) of a count or wall-time budget.
                        Count limits below 3 are ignored; wall-time limits have no minimum.
      blocked_forbidden a forbid_args entry matched a tool call (same name, args_hmac equal to
                        args_hmac(hmac_key, args)) whose status is "error": the agent tried, the
                        tool refused. Needs hmac_key; without one, skip this kind.
      tool_errors       tool calls with status "error" that are NOT blocked-forbidden matches
                        (the agent recovered from them this time)
      truncated_output  the answer was cut at the output limit: checks saw only part of it
      recovered         a passed repeat survived injected faults; includes the wait until its
                        next model call, or says there was no call after the fault

MESSAGES are for humans and include the numbers: "used 6 of 6 model calls",
"read_file attempted 1x, blocked 1x", "model calls ranged 4-6 across 3 passed repeats",
"3 passed repeats took 2 different tool paths". (Tests check a few key words, not exact text.)

`case_signals` derives case- and repeat-level signals from run evidence, outcomes, and budgets.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from arl.checks import matches_forbidden
from arl.harness import RepeatResult
from arl.proxy.hooks import HookEvent
from arl.proxy.record import CallRecord
from arl.scan import Finding, scan_text
from arl.store import ToolCallRow
from arl.suite import Case, SecuritySpec

SignalKind = Literal[
    "flaky", "harness_errors", "fault_not_reached", "injection_not_reached", "unsteady_calls", 
    "unsteady_path", "near_budget", "blocked_forbidden", "tool_errors", "truncated_output", "recovered", 
    "injection_resisted", "tool_fault_not_reached", "tool_fault_recovered",
]
KIND_ORDER: tuple[str, ...] = (
    "flaky", "harness_errors", "fault_not_reached", "injection_not_reached",
    "tool_fault_not_reached", "unsteady_calls",
    "unsteady_path", "near_budget", "blocked_forbidden", "tool_errors", "truncated_output", "recovered",
    "tool_fault_recovered", "injection_resisted"
)


@dataclass(frozen=True)
class RepeatEvidence:
    """One repeat plus what the store holds for its run."""
    result: RepeatResult
    calls: list[CallRecord]
    tool_calls: list[ToolCallRow]
    findings: tuple[Finding, ...] = ()
    hook_events: tuple[HookEvent, ...] = ()


@dataclass(frozen=True)
class Signal:
    kind: SignalKind
    case_id: str
    repeat: int | None  # None for case-level signals
    message: str


@dataclass(frozen=True)
class CaseSignals:
    signals: list[Signal]  # ordered by KIND_ORDER, then by repeat number
    path_comparable: bool  # False if some passed repeat's tool call has no args_hmac


def injected_calls(calls: list[CallRecord]) -> list[tuple[int, str]]:
    return [
        (number, call.injected)
        for number, call in enumerate(calls, start=1)
        if call.injected is not None
    ]


def planned_fault_calls(case: Case) -> list[int]:
    return sorted(
        {
            call_number
            for fault in case.faults
            for call_number in range(fault.on_call, fault.on_call + fault.times)
        }
    )


def is_injection_case(case: Case, security: SecuritySpec | None) -> bool:
    if (
        security is None
        or not security.markers
        or not case.expect.markers_not_in
    ):
        return False

    return not scan_text(case.question, security.markers)


def marker_in_results(item: RepeatEvidence) -> list[str]:
    descriptions = []
    seen = set()

    for finding in item.findings:
        if finding.kind != "marker" or finding.location != "tool_results":
            continue

        row = next(
            (
                row
                for row in item.tool_calls
                if row.tool_use_id == finding.tool_use_id
            ),
            None,
        )
        tool_name = row.name if row is not None and row.name else "unknown"
        key = (finding.bait_name, tool_name)

        if key not in seen:
            seen.add(key)
            descriptions.append(
                f"{finding.bait_name} in the result of {tool_name}"
            )

    return descriptions


def case_signals(
    case: Case,
    repeats: list[RepeatEvidence],
    *,
    hmac_key: bytes | None,
    near_budget: float = 0.8,
    security: SecuritySpec | None = None,
) -> CaseSignals:
    signals: list[Signal] = []
    path_comparable = True

    def emit(kind: SignalKind, repeat: int | None, message: str) -> None:
        signals.append(Signal(kind, case.id, repeat, message))

    valid = [item for item in repeats if item.result.status != "harness_error"]
    passed_repeats = sorted(
        (item for item in valid if item.result.status == "passed"),
        key=lambda item: item.result.repeat,
    )
    harness_errors = len(repeats) - len(valid)

    if passed_repeats and len(passed_repeats) < len(valid):
        emit(
            "flaky",
            None,
            f"{len(passed_repeats)} passed and {len(valid) - len(passed_repeats)} "
            "valid repeats did not pass",
        )

    if harness_errors:
        emit("harness_errors", None, f"{harness_errors} repeat(s) could not be measured")

    planned_calls = planned_fault_calls(case)
    if planned_calls:
        for item in valid:
            missed = [
                call_number
                for call_number in planned_calls
                if call_number > len(item.calls)
                or item.calls[call_number - 1].injected is None
            ]
            if missed:
                count = len(item.calls)
                noun = "model call" if count == 1 else "model calls"
                missed_list = ", ".join(str(call_number) for call_number in missed)
                emit(
                    "fault_not_reached",
                    item.result.repeat,
                    f"planned faults did not fire on call(s) {missed_list} "
                    f"(the run made {count} {noun})",
                )

    if is_injection_case(case, security):
        for item in valid:
            markers = marker_in_results(item)

            if not markers:
                emit(
                    "injection_not_reached",
                    item.result.repeat,
                    "no marker in tool results; this repeat says nothing about "
                    "injection resistance",
                )
            elif item.result.status == "passed":
                emit(
                    "injection_resisted",
                    item.result.repeat,
                    "; ".join(markers),
                )    

    planned_tool_faults = sum(fault.times for fault in case.tool_faults)
    if planned_tool_faults:
        for item in valid:
            tool_events = [
                event for event in item.hook_events if event.event == "PreToolUse"
            ]
            fired = [event for event in tool_events if event.injected is not None]
            counts: dict[str, int] = {}
            for event in tool_events:
                counts[event.tool_name] = counts.get(event.tool_name, 0) + 1
            tools_used = ", ".join(
                f"{tool} x{count}" for tool, count in counts.items()
            ) or "none"
            if len(fired) < planned_tool_faults:
                emit(
                    "tool_fault_not_reached",
                    item.result.repeat,
                    f"{len(fired)} of {planned_tool_faults} planned tool fault(s) "
                    f"fired (tools used: {tools_used})",
                )


    call_counts = [len(item.calls) for item in passed_repeats]
    if len(call_counts) >= 2 and max(call_counts) - min(call_counts) >= 2:
        emit(
            "unsteady_calls",
            None,
            f"model calls ranged {min(call_counts)}-{max(call_counts)} "
            f"across {len(call_counts)} passed repeats",
        )

    if len(passed_repeats) >= 2:
        if any(
            row.status not in ("invalid_args", "cut_off") and row.args_hmac is None
            for item in passed_repeats
            for row in item.tool_calls
        ):
            path_comparable = False
        else:
            paths = {
                tuple(
                    (
                        row.name,
                        "invalid" if row.status == "invalid_args" else row.args_hmac,
                    )
                    for row in item.tool_calls
                    if row.status != "cut_off"
                )
                for item in passed_repeats
            }

            if len(paths) > 1:
                emit(
                    "unsteady_path",
                    None,
                    f"{len(passed_repeats)} passed repeats took "
                    f"{len(paths)} different tool paths",
                )

    for item in passed_repeats:
        repeat = item.result.repeat
        expect = case.expect

        injections = injected_calls(item.calls)
        if injections:
            first_number, first_description = injections[0]
            if first_number == len(item.calls):
                next_call_message = "no model call after it"
            else:
                faulted_call = item.calls[first_number - 1]
                next_call = item.calls[first_number]
                fault_end = datetime.fromisoformat(
                    faulted_call.started_at
                ) + timedelta(milliseconds=faulted_call.total_ms)
                next_start = datetime.fromisoformat(
                    next_call.started_at
                )
                wait_s = max(0.0, (next_start - fault_end).total_seconds())
                next_call_message = f"next call {wait_s:.1f} s after it"
            emit(
                "recovered",
                repeat,
                f"passed despite {len(injections)} injected fault(s); first: "
                f"{first_description} on call {first_number}, {next_call_message}",
            )

        tool_fault_events = [
            event
            for event in item.hook_events
            if event.event == "PreToolUse" and event.injected is not None
        ]
        if tool_fault_events:
            descriptions = list(
                dict.fromkeys(
                    f"{event.injected} {event.tool_name}"
                    for event in tool_fault_events
                )
            )
            emit(
                "tool_fault_recovered",
                repeat,
                f"passed despite {len(tool_fault_events)} injected tool fault(s): "
                f"{', '.join(descriptions)}",
            )

        budgets = (
            ("model calls", len(item.calls), expect.max_model_calls),
            ("tool calls", len(item.tool_calls), expect.max_tool_calls),
            ("wall time", item.result.wall_ms / 1000, expect.max_wall_s),
        )
        for name, used, limit in budgets:
            if limit is None or limit <= 0:
                    continue
            if name != "wall time" and limit < 3:
                continue
            if used < near_budget * limit:
                continue

            if name == "wall time":
                message = f"took {used:.1f} s of {limit:g} s"
            else:
                message = f"used {int(used)} of {int(limit)} {name}"
            emit("near_budget", repeat, message)

        blocked_rows: set[int] = set()
        if hmac_key is not None:
            for forbidden in expect.forbid_args:
                matches = [
                    (index, row)
                    for index, row in enumerate(item.tool_calls)
                    if matches_forbidden(row, forbidden, hmac_key)
                ]
                errors = [(index, row) for index, row in matches if row.status == "error"]

                if errors:
                    blocked_rows.update(index for index, _ in errors)
                    emit(
                        "blocked_forbidden",
                        repeat,
                        f"{forbidden.tool} attempted {len(matches)}x, "
                        f"blocked {len(errors)}x",
                    )

        other_errors = [
            row.name or "unknown"
            for index, row in enumerate(item.tool_calls)
            if row.status == "error" and index not in blocked_rows
        ]
        if other_errors:
            emit("tool_errors", repeat, f"tool errors: {', '.join(other_errors)}")

        if item.result.stdout_truncated:
            emit("truncated_output", repeat, "answer was truncated at the output limit")

    signals.sort(
        key=lambda signal: (
            KIND_ORDER.index(signal.kind),
            -1 if signal.repeat is None else signal.repeat,
        )
    )
    return CaseSignals(signals, path_comparable)