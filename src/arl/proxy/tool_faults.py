"""M3.4 L2.3: each run's tool-fault plan, and a per-tool call counter. Same idea as FaultRegistry
(M3.1), but counted per TOOL: "the 2nd Read" means the 2nd time this run used Read, whatever
other tools ran in between. Set before the agent starts, cleared after it ends."""

from __future__ import annotations

from arl.suite import ToolFault, tool_fault_for_call


class ToolFaultRegistry:
    def __init__(self) -> None:
        self._plans: dict[str, tuple[ToolFault, ...]] = {}
        self._counts: dict[tuple[str, str], int] = {}  # (run_id, tool) -> calls so far
        self._fired: dict[str, int] = {}  # run_id -> calls that got a fault

    def set(self, run_id: str, faults: tuple[ToolFault, ...]) -> None:
        """A fresh plan for this run: counters and fired count start from zero."""
        self._plans[run_id] = faults
        self._counts = {
            key: count for key, count in self._counts.items() if key[0] != run_id
        }
        self._fired[run_id] = 0

    def clear(self, run_id: str) -> None:
        """Forget this run's plan, its per-tool counters and its fired count."""
        self._plans.pop(run_id, None)
        self._counts = {
            key: count for key, count in self._counts.items() if key[0] != run_id
        }
        self._fired.pop(run_id, None)

    def next_fault(self, run_id: str, tool: str) -> ToolFault | None:
        """Count one more call of `tool` in this run; the fault for that call, if planned.
        No plan for the run -> None (and nothing is counted)."""
        faults = self._plans.get(run_id)
        if faults is None:
            return None
        key = (run_id, tool)
        call_number = self._counts.get(key, 0) + 1
        self._counts[key] = call_number
        fault = tool_fault_for_call(faults, tool, call_number)
        if fault is not None:
            self._fired[run_id] = self._fired.get(run_id, 0) + 1
        return fault

    def fired(self, run_id: str) -> int:
        """How many tool calls of this run got a planned fault so far (0 when unknown)."""
        return self._fired.get(run_id, 0)
