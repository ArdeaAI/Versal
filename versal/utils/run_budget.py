"""
A cooperative wall-clock budget for one invocation, including discovery and cleanup.
"""

from __future__ import annotations

import time
from threading import Timer
from typing import Callable


class RunBudget:
    def __init__(self, seconds: float, reserve: float, stop: Callable[[], None], *, clock: Callable[[], float] = time.perf_counter) -> None:
        if seconds < 0 or reserve < 0 or (seconds > 0 and reserve >= seconds):
            raise ValueError("run duration requires 0 <= finalization reserve < max seconds")
        self.seconds, self.reserve, self.stop, self.clock = seconds, reserve, stop, clock
        self.started = clock()
        self.deadline = self.started + seconds - reserve if seconds > 0 else None
        self.time_limit = False
        self.timer: Timer | None = None

    def poll(self) -> bool:
        if self.deadline is not None and self.clock() >= self.deadline and not self.time_limit:
            self.time_limit = True
            self.stop()
        return self.time_limit

    def start(self) -> None:
        if self.deadline is not None:
            self.timer = Timer(max(0.0, self.deadline - self.clock()), self.poll)
            self.timer.daemon = True
            self.timer.start()

    def close(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
