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
