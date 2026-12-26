"""Bounded synchronous task loop. One step is one provider invocation."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from .harness import Session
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
    on_tool: Callable[[ToolCall, float], None] | None = None,
) -> Result:
    limits = session.profile.limits
    started = time.monotonic()
    deadline = started + limits.timeout_seconds
    steps = calls = repairs = 0
    observations: list[Observation] = []

    def remaining() -> float:
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError
        return seconds

    def finish(status: str, answer: str | None = None) -> Result:
        elapsed = int((time.monotonic() - started) * 1000)
        log = LOG.info if status == "ok" else LOG.warning
        log(
            "task_finished",
            extra={"status": status, "steps": steps, "tool_calls": calls, "duration_ms": elapsed},
        )
        return Result(status, answer, steps, calls, elapsed)

    if not question.strip():
        return finish("empty_task")

    initial = session.begin(question.strip())
    phase = "provider"
    try:
        while steps < limits.max_steps:
            phase = "provider"
            if initial is not None:
                reply: Decision = initial
                initial = None
            else:
                request = session.request(question, tuple(observations))
                timeout = remaining()
                steps += 1
                LOG.debug("provider_call", extra={"steps": steps})
                reply = provider.complete(request, timeout=timeout)
            remaining()
            if isinstance(reply, Answer):
                if not isinstance(reply.text, str) or not reply.text.strip():
                    return finish("invalid_response")
                text = session.finalize(question, reply.text, last=steps == limits.max_steps)
                if text is None:
                    continue
                return finish("ok", text)
            batch = reply.calls if isinstance(reply, ToolBatch) else (reply,)
            if not batch or any(
                not isinstance(c, ToolCall) or not isinstance(c.name, str) for c in batch
            ):
                return finish("invalid_response")
            if steps == limits.max_steps:
                return finish("step_limit")
            if len(batch) > limits.max_tool_calls - calls:
                return finish("tool_limit")
            group = steps if len(batch) > 1 else None
            for call in batch:
                if session.reuse_observation(call, observations):
                    break
                phase = "tool"
                try:
                    try:
                        tool = session.resolve(call)
                    except LookupError:
                        return finish("unknown_tool")
                    except PermissionError:
                        return finish("forbidden_tool")
                    LOG.debug("tool_call", extra={"tool_calls": calls + 1})
                    timeout = remaining()
                    calls += 1
                    before = time.monotonic() if on_tool else 0
                    text = tool.execute(call.arguments, timeout)
                    remaining()
                except InvalidArguments as exc:
                    if (
                        isinstance(exc, RejectedArguments)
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
                    continue
                if on_tool:
                    on_tool(call, time.monotonic() - before)
                if not isinstance(text, str):
                    return finish("tool_error")
                if len(text) > limits.max_result_chars:
                    return finish("result_too_large")
                observation = Observation(call, text, group)
                if observation in observations:
                    return finish("no_progress")
                observations.append(observation)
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
