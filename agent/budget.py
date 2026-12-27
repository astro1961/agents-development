"""Atomic reservations shared by parallel runs and their children."""

import json
from dataclasses import replace
from threading import Lock

from .nvidia import payload
from .providers import ProviderFailure, Request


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
        body = payload(request) if (self.token_cap or limit) else None
        initial_estimate = len(json.dumps(body, ensure_ascii=False).encode()) if body else 0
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
                # shortcut: conservative byte estimate, use the model tokenizer when available.
                assert body is not None
                estimate = initial_estimate
                remaining = min(remaining_caps)
                if request.history and not request.require_history and estimate >= remaining:
                    # Two JSON brackets cost as much as the separator after a pair.
                    messages = body["messages"]
                    costs = [
                        len(json.dumps(messages[i : i + 2], ensure_ascii=False).encode())
                        for i in range(1, 2 * len(request.history), 2)
                    ]
                    fixed = estimate - sum(costs)
                    request, used = request.select_history(remaining - fixed - 1, costs)
                    estimate = fixed + used
                available = remaining - estimate
                if available < 1:
                    raise ProviderFailure("budget_limit")
                output = min(available, request.model.max_tokens)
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
