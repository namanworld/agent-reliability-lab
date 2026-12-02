"""M2.4 Step 3a: know when a run's trace is complete.

THE RACE
The proxy stores a call in the relay's `finally`, AFTER the last chunk has gone to the agent.
The agent can read that chunk, print its answer and exit before the store write happens. A
runner that reads SQLite the moment the agent exits can miss the last call. The runner can't
detect this itself: it can't know about a call it hasn't seen. Only the proxy, which does
the writing, knows what is still in flight.

THE FIX
The proxy counts requests per run that have arrived but are not yet fully stored:
    start(run_id)   when a /runs/{run_id}/... request is accepted
    done(run_id)    after keep() has finished storing it, in a `finally` (every path!)
The runner, once the agent's whole process group is dead (so no NEW request can start),
waits until the count is 0, then calls close(run_id). From then on the proxy refuses requests
for that run (409), so nothing can be written after the run has been closed.

ONE EVENT LOOP, NO LOCKS
The runner hosts the proxy in its own event loop (Step 3b). Everything here runs on that one
loop, so plain dicts and sets are safe: nothing else can run between two lines unless there's
an `await` between them. That's also why the runner can do
    ok = await inflight.wait_idle(run_id, ...)   # returns when count is 0
    inflight.close(run_id)                        # no await in between: no request can sneak in
(If the proxy ran in another thread, this would need a lock and a thread-safe wait.)
"""

from __future__ import annotations

import asyncio
import time


class InflightTracker:
    def __init__(self) -> None:
        self._counts: dict[str, int] = {}
        self._closed: set[str] = set()

    def start(self, run_id: str) -> None:
        self._counts[run_id] = self._counts.get(run_id, 0) + 1

    def done(self, run_id: str) -> None:
        count = self._counts.get(run_id, 0)
        if count <= 1:
            self._counts.pop(run_id, None)
        else:
            self._counts[run_id] = count - 1

    def count(self, run_id: str) -> int:
        return self._counts.get(run_id, 0)

    async def wait_idle(self, run_id: str, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while self.count(run_id) != 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(0.01, remaining))
        return True

    def close(self, run_id: str) -> None:
        self._closed.add(run_id)

    def is_closed(self, run_id: str) -> bool:
        return run_id in self._closed