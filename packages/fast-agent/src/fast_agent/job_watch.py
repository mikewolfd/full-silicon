"""Share one in-flight state read across a runner's parked lanes."""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

Snapshot = dict[str, dict[str, Any]]


class WatchedStates(dict[str, dict[str, Any]]):
    """The coordinator supported a blocking read and all requested IDs were present."""


@dataclass
class _Request:
    ids: list[str]
    done: bool = False
    result: Snapshot | None = None


class JobWatch:
    """The first waiting lane drives the read. No idle thread or retained job cache."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._pending: list[_Request] = []
        self._busy = False
        self._retry_at = 0.0
        self._cap = 1.0

    def retry_delay(self) -> float:
        with self._cv:
            return max(0.0, self._retry_at - time.monotonic())

    def poll(self, ids: list[str], lookup: Callable[[list[str]], Snapshot | None]) -> Snapshot | None:
        request = _Request(ids)
        with self._cv:
            if self.retry_delay():
                return None
            self._pending.append(request)
            self._cv.wait_for(lambda: request.done or not self._busy)
            if request.done:
                return request.result
            self._busy = True
            # Briefly collect simultaneous arrivals. Later lanes join the next read.
            self._cv.wait(timeout=0.02)
            batch, self._pending = self._pending, []

        result = None
        try:
            result = lookup(list(dict.fromkeys(jid for r in batch for jid in r.ids)))
        finally:
            with self._cv:
                if result is None:
                    self._retry_at = time.monotonic() + random.uniform(self._cap / 2, self._cap)
                    self._cap = min(30.0, self._cap * 2)
                    # Share the outage with arrivals during the read, never a partial snapshot.
                    batch.extend(self._pending)
                    self._pending.clear()
                else:
                    self._cap = 1.0
                    self._retry_at = 0.0
                for r in batch:
                    if result is not None:
                        subset = {jid: dict(result[jid]) for jid in r.ids if jid in result}
                        r.result = WatchedStates(subset) if isinstance(result, WatchedStates) else subset
                    r.done = True
                self._busy = False
                self._cv.notify_all()
        return request.result
