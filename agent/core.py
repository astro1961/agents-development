"""Bounded synchronous task loop. One step is one provider invocation."""

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import MappingProxyType

from .harness import Session
from .hooks import Approval, Cached, Deny, FinishTools
from .observability import LOG
from .providers import Answer, Decision, Observation, Provider, ProviderFailure, ToolBatch
from .tools import InvalidArguments, RejectedArguments, ToolCall, ToolFailure


@dataclass(frozen=True)
class Result:
    status: str
    answer: str | None
    steps: int
    tool_calls: int
    duration_ms: int


def run_task(
    question: str,
    session: Session,
    provider: Provider,
    *,
    approve: Approval | None = None,
    on_tool: Callable[[ToolCall, float], None] | None = None,
) -> Result:
    limits = session.profile.limits
    started = time.monotonic()
    deadline = started + limits.timeout_seconds
    steps = calls = repairs = 0
    observations: list[Observation] = []
    phase = "hook"

    def remaining() -> float:
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError
        return seconds

    def finish(status: str, answer: str | None = None) -> Result:
        elapsed = int((time.monotonic() - started) * 1000)
        result = Result(status, answer, steps, calls, elapsed)
        session.hooks.on_task_end(result)
        return result

    def confirm(call: ToolCall) -> bool:
        nonlocal deadline
        if approve is None:
            return False
        remaining()
        start = time.monotonic()
        try:
            return approve(call)
        finally:
            deadline += time.monotonic() - start

    def invoke(call: ToolCall, group: int | None) -> bool:
        nonlocal phase, calls
        phase = "tool"
        try:
            session.authorize(call.name)
        except LookupError:
            raise ToolFailure("unknown_tool") from None
        except PermissionError:
            raise ToolFailure("forbidden_tool") from None

        phase = "hook"
        call = replace(call, arguments=MappingProxyType(dict(call.arguments)))
        verdict = session.hooks.before_tool(call, tuple(observations), confirm)
        if isinstance(verdict, Deny):
            raise ToolFailure("forbidden_tool")
        if isinstance(verdict, FinishTools):
            return True
        phase = "tool"
        tool = session.resolve(call)
        if isinstance(verdict, Cached):
            text = verdict.result
            remaining()
        else:
            phase = "tool"
            LOG.debug("tool_call", extra={"tool_calls": calls + 1})
            timeout = remaining()
            calls += 1
            before = time.monotonic() if on_tool else 0
            try:
                text = tool.execute(call.arguments, timeout)
            except InvalidArguments:
                calls -= 1
                raise
            remaining()
            phase = "hook"
            if on_tool:
                on_tool(call, time.monotonic() - before)

        if not isinstance(text, str):
            raise ToolFailure("tool_error")
        if len(text) > limits.max_result_chars:
            raise ToolFailure("result_too_large")
        observation = session.hooks.after_tool(Observation(call, text, group))
        if len(observation.result) > limits.max_result_chars:
            raise ToolFailure("result_too_large")
        if observation in observations:
            raise ToolFailure("no_progress")
        observations.append(observation)
        return False

    if not question.strip():
        return Result("empty_task", None, 0, 0, 0)
    final_only = False
    try:
        initial = session.begin(question.strip())
        while steps < limits.max_steps:
            phase = "hook"
            if initial is not None:
                reply: Decision = initial
                initial = None
                remaining()
            else:
                request = session.request(question, tuple(observations), final_only=final_only)
                phase = "provider"
                timeout = remaining()
                steps += 1
                LOG.debug("provider_call", extra={"steps": steps})
                raw = provider.complete(request, timeout=timeout)
                if not isinstance(raw, (ToolCall, ToolBatch, Answer)) or (
                    isinstance(raw, Answer)
                    and (not isinstance(raw.text, str) or not raw.text.strip())
                ):
                    return finish("invalid_response")
                phase = "hook"
                decision = session.hooks.after_model(raw, last=steps == limits.max_steps)
                remaining()
                if decision is None:
                    continue
                reply = decision
            if isinstance(reply, Answer):
                if not isinstance(reply.text, str) or not reply.text.strip():
                    return finish("invalid_response")
                session.remember(question, reply.text)
                return finish("ok", reply.text)
            batch = reply.calls if isinstance(reply, ToolBatch) else (reply,)
            if not batch or any(
                not isinstance(c, ToolCall) or not isinstance(c.name, str) for c in batch
            ):
                return finish("invalid_response")
            if final_only:
                return finish("forbidden_tool")
            if steps == limits.max_steps:
                return finish("step_limit")
            if len(batch) > limits.max_tool_calls - calls:
                return finish("tool_limit")
            group = steps if len(batch) > 1 else None
            for call in batch:
                try:
                    if invoke(call, group):
                        final_only = True
                        break
                except InvalidArguments as exc:
                    if (
                        phase != "tool"
                        or isinstance(exc, RejectedArguments)
                        or repairs >= limits.argument_retries
                        or steps + 1 >= limits.max_steps
                        or calls >= limits.max_tool_calls
                    ):
                        return finish("invalid_arguments")
                    repairs += 1
                    LOG.warning("tool_arguments_retry")
                    hint = "invalid_arguments. Исправь аргументы по описанию инструмента."
                    observations.append(
                        Observation(call, hint[: limits.max_result_chars], group, error=True)
                    )
    except (ProviderFailure, ToolFailure) as exc:
        return finish(exc.status)
    except InvalidArguments:
        return finish("invalid_arguments")
    except TimeoutError:
        return finish("timeout")
    except KeyboardInterrupt:
        return finish("cancelled")
    except Exception:
        # Third-party exceptions can contain credentials or request bodies.
        LOG.error("call_failed", extra={"status": phase + "_error"})
        return finish(phase + "_error")
    return finish("step_limit")
