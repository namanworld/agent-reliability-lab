"""M3.1 Step 2: inject the suite's faults into model calls, one run at a time.

    runner ──set(run_id, case.faults)──► FaultRegistry ◄──next_fault(run_id)── proxy, on each call
           ──clear(run_id)───────────►

WHY AN IN-PROCESS REGISTRY (not a control endpoint, not the URL)
The runner and the proxy share a process (start_proxy), exactly like the in-flight tracker. A
`POST /arl/faults` endpoint would let any program on the machine change faults mid-measurement;
putting the plan in the URL would hand the test plan to the agent. A Python object has neither problem.

COUNTING
next_fault() counts the run's RECORDED model calls (POST .../v1/messages), from 1, in arrival order,
and returns the Fault for that call (suite.fault_for_call) or None. Runs without a plan, and calls
without a run ID, never get faults. A retry is simply the next call: `times` says how many calls in a
row fail. Agents that send calls in parallel get call numbers in arrival order (best effort).

RECORDING (Step 2a: status and delay)
Faults ARL CAUSES and failures it OBSERVES never share a label, or the harness rules would blame the
upstream ("every call upstream_error -> harness_error") for a fault ARL injected on purpose:
- status: answered by the proxy, NOT forwarded (costs nothing). Record outcome "injected", error = the
  Anthropic error type (like a real upstream error), injected = describe(fault).
- delay: wait, then forward normally. The response is real, so the outcome is too; injected =
  describe(fault). If the agent disconnects DURING the wait, the call must still be recorded
  (outcome "client_disconnected"), or the run never becomes idle and the runner waits for nothing.
"""

from __future__ import annotations

import json
from typing import cast

from fastapi.responses import JSONResponse

from arl.suite import ERROR_TYPES, Fault, fault_for_call


class FaultRegistry:
    """Each run's fault plan and model-call counter."""

    def __init__(self) -> None:
        self._plans: dict[str, tuple[Fault, ...]] = {}
        self._counts: dict[str, int] = {}

    def set(self, run_id: str, faults: tuple[Fault, ...]) -> None:
        self._plans[run_id] = faults
        self._counts[run_id] = 0

    def clear(self, run_id: str) -> None:
        self._plans.pop(run_id, None)
        self._counts.pop(run_id, None)

    def next_fault(self, run_id: str | None) -> Fault | None:
        if run_id is None or run_id not in self._plans:
            return None

        call_number = self._counts.get(run_id, 0) + 1
        self._counts[run_id] = call_number
        return fault_for_call(self._plans[run_id], call_number)


def describe(fault: Fault) -> str:
    if fault.kind == "status":
        return f"status {fault.status}"
    if fault.kind == "delay":
        return f"delay {fault.seconds:g}s"
    if fault.kind in ("stream_error", "cut_stream"):
        return f"{fault.kind} after {fault.after_events} events"
    raise ValueError(f"unknown fault kind: {fault.kind}")


def status_fault_response(fault: Fault) -> JSONResponse:
    status = cast(int, fault.status)
    headers = {}
    if fault.retry_after_s is not None:
        headers["retry-after"] = str(fault.retry_after_s)

    return JSONResponse(
        {
            "type": "error",
            "error": {
                "type": ERROR_TYPES[status],
                "message": f"ARL injected status {status}",
            },
        },
        status_code=status,
        headers=headers,
    )




class EventSplitter:
    """Split a byte stream into complete SSE events without changing any bytes.

    feed(chunk) returns the events completed so far, each WITH its terminating blank line
    (b"\n\n", or b"\r\n\r\n": split at whichever comes first), and keeps the rest for later.
    The bytes must be unchanged: joined together, the events must equal what came in.
    flush() returns whatever is left (an unfinished event, or b"") and empties the buffer.
    """

    def __init__(self) -> None:
        self._buffer = b""

    def feed(self, chunk: bytes) -> list[bytes]:
        self._buffer += chunk
        events = []

        while True:
            lf = self._buffer.find(b"\n\n")
            crlf = self._buffer.find(b"\r\n\r\n")

            if lf == -1 and crlf == -1:
                break

            if crlf != -1 and (lf == -1 or crlf < lf):
                end = crlf + 4
            else:
                end = lf + 2

            events.append(self._buffer[:end])
            self._buffer = self._buffer[end:]

        return events


    def flush(self) -> bytes:
        remaining = self._buffer
        self._buffer = b""
        return remaining


class InjectedCut(Exception):
    """Raised inside the relay to drop the connection mid-stream (cut_stream)."""


STREAM_ERROR_TYPE = "overloaded_error"  # what the real API sends mid-stream when it's overloaded


def error_event(fault: Fault) -> bytes:
    payload = {
        "type": "error",
        "error": {
            "type": STREAM_ERROR_TYPE,
            "message": f"ARL injected {describe(fault)}",
        },
    }
    return f"event: error\ndata: {json.dumps(payload)}\n\n".encode()
