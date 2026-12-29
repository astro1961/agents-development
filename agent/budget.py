"""Atomic reservations shared by parallel runs and their children."""

from dataclasses import replace
from threading import Lock

from .llm import payload_size
from .providers import ProviderFailure, Request, group_turns


def _trim_history(request: Request, remaining: int, full_size: int) -> tuple[Request, int]:
    """Find the longest suffix of whole turns leaving at least one output token."""
    if remaining <= 0:
        raise ProviderFailure("budget_limit")
    groups = group_turns(request.messages)
    low, high = 1, len(groups)
    # Start with a proportional cut (one turn for small overflows). Turn sizes vary,
    # so use binary search on exact byte counts for the rest.
    mid = max(1, len(groups) * (full_size - remaining) // full_size)
    best = None
    while low < high:
        messages = tuple(m for group in groups[mid:] for m in group)
        candidate = replace(request, messages=messages)
        estimate = payload_size(candidate)
        if estimate < remaining:
            best = candidate, estimate
            high = mid
        else:
            low = mid + 1
        mid = (low + high) // 2
    if best is None:
        raise ProviderFailure("budget_limit")
    return best


class Budget:
    def __init__(
        self, steps: int, calls: int, deadline: float = float("inf"), *, tokens: int = 0
    ) -> None:
        if steps < 1 or calls < 0 or tokens < 0:
            raise ValueError("Invalid shared budget")
        self.steps = steps
        self.calls = calls
        self.deadline = deadline
        self._lock = Lock()
        self.token_cap = tokens
        self.charged = 0
        self._stopped = ""

    def stop(self, status: str) -> None:
        with self._lock:
            self._stopped = self._stopped or status

    def has_step(self) -> bool:
        with self._lock:
            return self.steps > 0

    def model(
        self,
        request: Request,
        limit: int = 0,
        *,
        step_reserved: bool = False,
        task_charged: int | None = None,
    ) -> tuple[Request, int]:
        # Pre-compute payload byte estimate outside the shared lock to avoid blocking peers.
        initial_estimate = payload_size(request) if self.token_cap or limit else 0
        with self._lock:
            if self._stopped:
                raise ProviderFailure(self._stopped)
            if not step_reserved and not self.steps:
                raise ProviderFailure("budget_limit")
            remaining_caps: list[int] = []
            if self.token_cap:
                remaining_caps.append(self.token_cap - self.charged)
            if limit:
                spent = self.charged if task_charged is None else task_charged
                remaining_caps.append(limit - spent)
            reserved = 0
            if remaining_caps:
                # Conservative byte estimate until the provider reports actual token usage.
                estimate = initial_estimate
                remaining = min(remaining_caps)
                if estimate >= remaining:
                    request, estimate = _trim_history(request, remaining, estimate)
                available = remaining - estimate
                output = min(available, request.model.max_tokens)
                if output != request.model.max_tokens:
                    request = replace(request, model=replace(request.model, max_tokens=output))
                reserved = estimate + output
                self.charged += reserved
            if not step_reserved:
                self.steps -= 1
            return request, reserved

    def settle(self, reserved: int, usage: dict[str, int]) -> int:
        total = usage.get("total_tokens")
        if total is None and {"prompt_tokens", "completion_tokens"} <= usage.keys():
            total = usage["prompt_tokens"] + usage["completion_tokens"]
        if type(total) is int and total > 0:
            delta = total - reserved
            with self._lock:
                self.charged += delta
            return delta
        return 0

    def reserve_batch(self, count: int, *, need_step: bool = True) -> None:
        with self._lock:
            if self._stopped:
                raise ProviderFailure(self._stopped)
            if count < 0:
                raise ValueError("Invalid batch count")
            if (need_step and self.steps < 1) or self.calls < count:
                raise ProviderFailure("budget_limit")
            self.calls -= count
            if need_step:
                self.steps -= 1

    def refund_tools(self, count: int) -> None:
        if count > 0:
            with self._lock:
                self.calls += count

    def refund_step(self) -> None:
        with self._lock:
            self.steps += 1

    def reserve_tool(self) -> None:
        with self._lock:
            if self._stopped:
                raise ProviderFailure(self._stopped)
            if not self.calls:
                raise ProviderFailure("budget_limit")
            self.calls -= 1

    def refund_tool(self) -> None:
        with self._lock:
            self.calls += 1
