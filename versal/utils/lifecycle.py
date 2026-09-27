"""
Exclusive wall-clock accounting across nested task and strategy operations.
"""

import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, Iterator


@dataclass
class Phase:
    name: str
    started: float
    children: float = 0.0


class Lifecycle:
    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self.clock = clock or time.perf_counter
        self.seconds: dict[str, float] = {}
        self.stack: list[Phase] = []

    @contextmanager
    def measure(self, name: str) -> Iterator[Phase]:
        phase = Phase(name, self.clock())
        self.stack.append(phase)
        try:
            yield phase
        finally:
            elapsed = max(0.0, self.clock() - phase.started)
            self.stack.pop()
            self.seconds[phase.name] = self.seconds.get(phase.name, 0.0) + max(0.0, elapsed - phase.children)
            if self.stack:
                self.stack[-1].children += elapsed


def measured(name: str) -> Callable:
    """
    Measure an orchestrator method when a task lifecycle is active.
    """

    def decorate(method: Callable) -> Callable:
        @wraps(method)
        def call(owner: Any, *args: Any, **kwargs: Any) -> Any:
            lifecycle = getattr(owner, "lifecycle", None)
            with lifecycle.measure(name) if lifecycle is not None else nullcontext():
                return method(owner, *args, **kwargs)

        return call

    return decorate
