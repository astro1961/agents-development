"""Atomic reservations shared by parallel runs and their children."""

from threading import Lock

from .providers import ProviderFailure


class Budget:
    def __init__(self, steps: int, calls: int, deadline: float = float("inf")) -> None:
        if steps < 1 or calls < 0:
            raise ValueError("Invalid shared budget")
        self.steps = steps
        self.calls = calls
        self.deadline = deadline
        self._lock = Lock()

    def reserve(self, *, tool: bool = False) -> None:
        with self._lock:
            if (self.calls if tool else self.steps) <= 0:
                raise ProviderFailure("budget_limit")
            if tool:
                self.calls -= 1
            else:
                self.steps -= 1

    def refund_tool(self) -> None:
        with self._lock:
            self.calls += 1
