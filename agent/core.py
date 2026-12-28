"""Bounded synchronous task loop. One step is one provider invocation."""

import time
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

from .budget import Budget
from .harness import InterruptedTask, Session
from .hooks import ActionRecord, Approval, Cached, Deny, FinishTools, TaskContext
from .observability import LOG, public_status, safe
from .providers import (
    Answer,
    Decision,
    ModelResponse,
    Observation,
    Provider,
    ProviderFailure,
    ToolBatch,
)
from .tools import (
    ActionError,
    InvalidArguments,
    RejectedArguments,
    ToolCall,
    ToolFailure,
    canonical_call,
    clean_optional_args,
)


@dataclass(frozen=True)
class Result:
    status: str
    answer: str | None
    steps: int
    tool_calls: int
    duration_ms: int
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None
    reasoning_chars: int = 0


@dataclass(frozen=True)
class Execution:
    session: Session
    ctx: TaskContext
    provider: Provider
    budget: Budget


active: ContextVar[Execution] = ContextVar("active_task")
_UNRESOLVED_HEADER = "\n\nНевыполненные изменения:\n"


def _mutation_target(call: ToolCall) -> tuple[tuple[str, str], str]:
    if call.name in {"file_write", "file_patch", "table_write"} and "path" in call.arguments:
        raw_path = str(call.arguments["path"]).strip()
        norm = Path(raw_path).as_posix() if raw_path else ""
        return ("file", norm), f"{call.name} {safe(raw_path)[:80]}"
    if call.name in {"task_update", "task_delete"} and "task_id" in call.arguments:
        ident = str(call.arguments["task_id"]).strip().upper()
        return ("task", ident), f"{call.name} {safe(ident)}"
    if call.name == "task_add":
        return ("task_add", str(call.arguments.get("text", "")).strip().casefold()), call.name
    return (call.name, ""), call.name


def run_task(
    question: str,
    session: Session,
    provider: Provider,
    *,
    approve: Approval | None = None,
    budget: Budget | None = None,
    initial_observations: tuple[Observation, ...] = (),
) -> Result:
    limits = session.profile.limits
    started = time.monotonic()
    budget = budget or Budget(
        limits.max_steps, limits.max_tool_calls, tokens=limits.max_total_tokens
    )
    deadline = min(started + limits.timeout_seconds, budget.deadline)
    parent = active.get(None)
    if parent:
        deadline = min(deadline, parent.ctx.deadline)
    ctx = TaskContext(question.strip(), started, deadline, observations=initial_observations)
    if initial_observations:
        ctx.flags.add("continued")
    execution = Execution(session, ctx, provider, budget)
    repairs = 0
    phase = "hook"
    step_reserved = False
    reserved_calls = 0
    task_charged = 0
    last_failure_detail = ""
    unresolved_failures: dict[tuple[str, str], tuple[str, str]] = {}

    def remaining() -> float:
        seconds = ctx.remaining_s
        if seconds <= 0:
            raise TimeoutError
        return seconds

    def finish(status: str, answer: str | None = None) -> Result:
        if status in {"auth_error", "rate_limit", "cancelled"}:
            budget.stop(status)
        elapsed = ctx.duration_ms
        usage: dict[str, int] = {}
        for response in ctx.responses:
            for name, count in response.usage.items():
                usage[name] = usage.get(name, 0) + count
        result = Result(
            status,
            answer,
            ctx.total_steps,
            ctx.tool_calls,
            elapsed,
            usage,
            ctx.responses[-1].finish_reason if ctx.responses else None,
            sum(r.reasoning_chars for r in ctx.responses),
        )
        if session.archive and not session.archive.enabled:
            ctx.flags.add("private")
        if status == "ok":
            session.interrupted = None
            carried = tuple(
                obs
                for obs in ctx.observations
                if obs.call.name
                not in {"skill_load", "memory_propose", "web_search", "web_extract"}
            )
            if carried:
                session.prior_evidence = carried[-4:]
        else:
            interrupted_statuses = {
                "output_limit",
                "step_limit",
                "tool_limit",
                "no_progress",
                "timeout",
                "budget_limit",
                "cancelled",
            }
            if status != "empty_task":
                session.interrupted = InterruptedTask(
                    question,
                    status,
                    ctx.observations,
                    tuple(ctx.actions),
                    detail=last_failure_detail,
                )
            succeeded = [
                _mutation_target(a.call)[1] for a in ctx.actions if a.mutating and a.status == "ok"
            ]
            if succeeded:
                note = (
                    f"[Задача прервана ({status}). "
                    f"Выполненные изменения: {', '.join(dict.fromkeys(succeeded))}.]"
                )
                session.remember(question, note)
            elif status in interrupted_statuses and ctx.actions:
                items: list[str] = []
                for act in ctx.actions[-8:]:
                    path_arg = act.call.arguments.get("path")
                    label = act.call.name + (
                        f" {safe(str(path_arg))[:40]}" if isinstance(path_arg, str) else ""
                    )
                    if act.status != "ok":
                        label += f" ({act.status})"
                    items.append(label)
                note = (
                    f"[Предыдущая задача прервана ({status}). "
                    f"Выполненные шаги: {'; '.join(items)}.]"
                )
                session.remember_ephemeral(question, note)
        session.hooks.on_task_end(ctx, result)
        return result

    def confirm(call: ToolCall) -> bool | Deny:
        if approve is None:
            return False
        remaining()
        start = time.monotonic()
        try:
            return approve(call)
        finally:
            ctx.deadline += time.monotonic() - start

    def invoke(call: ToolCall, group: int | None, batch_declined: dict[str, str]) -> bool:
        nonlocal phase, reserved_calls, last_failure_detail
        ctx.start_attempt(call)
        phase = "tool"
        try:
            session.authorize(call.name)
        except LookupError:
            last_failure_detail = f"неизвестный инструмент {safe(call.name)[:60]}"
            raise ToolFailure("unknown_tool") from None
        except PermissionError:
            last_failure_detail = f"инструмент {safe(call.name)[:60]} запрещён"
            raise ToolFailure("forbidden_tool") from None
        if not isinstance(call.arguments, Mapping):
            last_failure_detail = f"вызов {safe(call.name)[:60]}: аргументы не являются объектом"
            raise InvalidArguments

        phase = "hook"
        spec = next((t for t in session.tools if t.name == call.name), None)
        cleaned_args = (
            clean_optional_args(spec, call.arguments) if spec is not None else dict(call.arguments)
        )
        call = replace(call, arguments=MappingProxyType(cleaned_args))
        if call.name in batch_declined:
            ctx.end_attempt("declined")
            ctx.actions.append(
                ActionRecord(
                    call,
                    "declined",
                    batch_declined[call.name],
                    mutating=bool(spec and spec.mutating),
                )
            )
            ctx.observations += (
                Observation(
                    call, batch_declined[call.name][: limits.max_result_chars], group, error=True
                ),
            )
            return False
        if call.name in ctx.declined:
            raise ToolFailure("forbidden_tool")
        call_key = canonical_call(call)
        dup_mutating = bool(
            spec
            and spec.mutating
            and any(
                not obs.error and canonical_call(obs.call) == call_key for obs in ctx.observations
            )
        )

        def _confirm_guard(c: ToolCall) -> bool | Deny:
            if dup_mutating:
                raise ToolFailure("no_progress")
            return confirm(c)

        verdict = session.hooks.before_tool(ctx, call, _confirm_guard)
        if isinstance(verdict, Deny):
            if verdict.terminal:
                raise ToolFailure("forbidden_tool")
            ctx.end_attempt("declined")
            ctx.declined.add(call.name)
            batch_declined[call.name] = verdict.reason
            ctx.actions.append(
                ActionRecord(
                    call, "declined", verdict.reason, mutating=bool(spec and spec.mutating)
                )
            )
            ctx.observations += (
                Observation(call, verdict.reason[: limits.max_result_chars], group, error=True),
            )
            return False
        if isinstance(verdict, FinishTools):
            ctx.end_attempt("synthesize")
            return True
        phase = "tool"
        tool = session.resolve(call)
        ctx.cached = isinstance(verdict, Cached)
        ctx.tool_ms = 0.0
        if isinstance(verdict, Cached):
            text = verdict.result
            remaining()
        else:
            phase = "tool"
            call_key = canonical_call(call)
            if tool.spec.mutating and any(
                not obs.error and canonical_call(obs.call) == call_key for obs in ctx.observations
            ):
                raise ToolFailure("no_progress")
            LOG.debug("tool_call", extra={"tool_calls": ctx.tool_calls + 1})
            timeout = remaining()
            if ctx.tool_calls >= limits.max_tool_calls:
                raise ToolFailure("tool_limit")
            reserved_calls -= 1
            ctx.tool_calls += 1
            token = active.set(execution)
            try:
                text = tool.execute(call.arguments, timeout)
            except InvalidArguments:
                reserved_calls += 1
                ctx.tool_calls -= 1
                raise
            finally:
                active.reset(token)
            ctx.tool_ms = (timeout - remaining()) * 1000
            phase = "hook"

        if not isinstance(text, str):
            raise ToolFailure("tool_error")
        if len(text) > limits.max_result_chars:
            raise ToolFailure("result_too_large")
        action_failed = isinstance(text, ActionError)
        if action_failed:
            LOG.warning("tool_action_failed")
        if tool.spec.mutating:
            target_key, label = _mutation_target(call)
            if action_failed:
                reason = safe(str(text)).splitlines()[0][:200]
                unresolved_failures[target_key] = (label, reason)
            else:
                unresolved_failures.pop(target_key, None)
        ctx.actions.append(
            ActionRecord(
                call,
                "failed" if action_failed else "ok",
                safe(str(text)).splitlines()[0][:200] if action_failed else "",
                mutating=tool.spec.mutating,
            )
        )
        observation = session.hooks.after_tool(
            ctx, Observation(call, str(text), group, error=action_failed)
        )
        if len(observation.result) > limits.max_result_chars:
            raise ToolFailure("result_too_large")
        obs_key = canonical_call(observation.call)
        if not action_failed and any(
            not obs.error
            and obs.result == observation.result
            and canonical_call(obs.call) == obs_key
            for obs in ctx.observations
        ):
            raise ToolFailure("no_progress")
        ctx.end_attempt("tool_failed" if action_failed else ("cached" if ctx.cached else "ok"))
        ctx.observations += (observation,)
        return False

    if not question.strip():
        return Result("empty_task", None, 0, 0, 0)
    try:
        initial = session.hooks.on_task_start(ctx)
        while ctx.total_steps < limits.max_steps:
            phase = "hook"
            if initial is not None:
                reply: Decision = initial
                initial = None
                remaining()
            else:
                last_step_wrap = (
                    not ctx.final_only
                    and bool(ctx.observations)
                    and (
                        ctx.total_steps == limits.max_steps - 1
                        or (not step_reserved and budget.steps == 1)
                    )
                )
                if last_step_wrap:
                    ctx.final_only = True
                try:
                    request = session.request(ctx)
                except ProviderFailure as exc:
                    if (
                        exc.status == "context_limit"
                        and not ctx.final_only
                        and len(ctx.observations) > 1
                    ):
                        ctx.final_only = True
                        LOG.warning("context_limit_final_only")
                        request = session.request(ctx)
                        request, _ = replace(
                            request,
                            instructions=request.instructions
                            + "\nКонтекст близок к лимиту; дай итоговый ответ по уже "
                            "собранным данным без новых вызовов.",
                        ).fit_context(limits.context_chars)
                    else:
                        raise
                if "output_retry" in ctx.flags:
                    request, _ = replace(
                        request,
                        instructions=request.instructions
                        + "\nПредыдущий ответ превысил лимит длины генерации. "
                        "Выдай полный, чётко структурированный и ёмкий итог по уже собранным "
                        "данным без лишних повторов.",
                        final_only=True,
                        tools=(),
                    ).fit_context(limits.context_chars)
                elif last_step_wrap:
                    request, _ = replace(
                        request,
                        instructions=request.instructions
                        + "\nЭто последний шаг задачи. Новые вызовы инструментов недоступны — "
                        "дай связный итоговый ответ по уже собранным данным и честно укажи, "
                        "что не успел проверить.",
                    ).fit_context(limits.context_chars)
                phase = "provider"
                timeout = remaining()
                request, reserved = budget.model(
                    request,
                    limits.max_total_tokens,
                    step_reserved=step_reserved,
                    task_charged=task_charged,
                )
                task_charged += reserved
                step_reserved = False
                ctx.step += 1
                ctx.start_attempt()
                LOG.debug("provider_call", extra={"steps": ctx.step})
                try:
                    response = provider.complete(request, timeout=timeout)
                except ProviderFailure as exc:
                    if exc.usage:
                        task_charged += budget.settle(reserved, exc.usage)
                        ctx.responses.append(
                            ModelResponse(None, exc.usage, "error", exc.reasoning_chars)
                        )
                    raise
                if not isinstance(response, ModelResponse):
                    # Existing local providers may still return just the decision.
                    if not isinstance(response, (Answer, ToolCall, ToolBatch)):
                        return finish("invalid_response")
                    response = ModelResponse(
                        response,
                        finish_reason="stop" if isinstance(response, Answer) else "tool_calls",
                    )
                task_charged += budget.settle(reserved, response.usage)
                ctx.responses.append(response)
                if response.finish_reason == "length":
                    if (
                        ctx.observations
                        and "output_retry" not in ctx.flags
                        and ctx.total_steps < limits.max_steps
                        and (step_reserved or budget.has_step())
                    ):
                        ctx.flags.add("output_retry")
                        ctx.final_only = True
                        LOG.warning("output_limit_retry")
                        ctx.end_attempt("retry")
                        continue
                    return finish("output_limit")
                raw = response.decision
                if not isinstance(raw, (ToolCall, ToolBatch, Answer)) or (
                    isinstance(raw, Answer)
                    and (not isinstance(raw.text, str) or not raw.text.strip())
                ):
                    return finish("invalid_response")
                phase = "hook"
                decision = session.hooks.after_model(
                    ctx,
                    raw,
                    last=ctx.total_steps == limits.max_steps
                    or (not step_reserved and not budget.has_step()),
                )
                remaining()
                ctx.end_attempt("retry" if decision is None else "ok")
                if decision is None:
                    continue
                reply = decision
            if isinstance(reply, Answer):
                if not isinstance(reply.text, str) or not reply.text.strip():
                    return finish("invalid_response")
                final_text = reply.text
                if unresolved_failures:
                    details = "\n".join(
                        f"- {label}: {reason}" for label, reason in unresolved_failures.values()
                    )
                    final_text = f"{final_text.rstrip()}{_UNRESOLVED_HEADER}{details}"
                session.remember(question, final_text)
                return finish("ok", final_text)
            batch = reply.calls if isinstance(reply, ToolBatch) else (reply,)
            if not batch or any(
                not isinstance(c, ToolCall) or not isinstance(c.name, str) for c in batch
            ):
                return finish("invalid_response")
            if ctx.final_only:
                return finish("forbidden_tool")
            if ctx.total_steps == limits.max_steps:
                return finish("step_limit")
            if len(batch) > limits.max_tool_calls - ctx.tool_calls:
                if ctx.observations and ctx.total_steps < limits.max_steps and budget.has_step():
                    ctx.final_only = True
                    note = (
                        "Достигнут лимит вызовов инструментов; дай итоговый ответ по уже "
                        "собранным данным без новых вызовов."
                    )
                    ctx.observations += (Observation(batch[0], note, None, error=True),)
                    continue
                return finish("tool_limit")
            # Pre-validate the entire batch before any mutating tool can execute.
            phase = "tool"
            batch_mutating = False
            for pending in batch:
                try:
                    session.authorize(pending.name)
                except LookupError:
                    raise ToolFailure("unknown_tool") from None
                except PermissionError:
                    raise ToolFailure("forbidden_tool") from None
                if not isinstance(pending.arguments, Mapping):
                    raise InvalidArguments
                if pending.name in ctx.declined:
                    raise ToolFailure("forbidden_tool")
                spec = next((t for t in session.tools if t.name == pending.name), None)
                if spec and spec.mutating:
                    batch_mutating = True
            if len(batch) > 1 and batch_mutating:
                bad_call: ToolCall | None = None
                bad_reason = ""
                for pending in batch:
                    p_spec = next((t for t in session.tools if t.name == pending.name), None)
                    norm_pending = (
                        replace(pending, arguments=clean_optional_args(p_spec, pending.arguments))
                        if p_spec is not None and isinstance(pending.arguments, Mapping)
                        else pending
                    )
                    try:
                        session.resolve(norm_pending)
                    except RejectedArguments:
                        last_failure_detail = (
                            f"вызов {safe(pending.name)[:60]}: отклонённые аргументы"
                        )
                        return finish("invalid_arguments")
                    except InvalidArguments as exc:
                        bad_call = norm_pending
                        bad_reason = safe(str(exc))[:160]
                        last_failure_detail = (
                            f"вызов {safe(pending.name)[:60]}: "
                            f"{bad_reason or 'недопустимые аргументы'}"
                        )
                        break
                if bad_call is not None:
                    if (
                        ctx.step == 0
                        or repairs >= limits.argument_retries
                        or ctx.total_steps + 1 >= limits.max_steps
                        or ctx.tool_calls >= limits.max_tool_calls
                    ):
                        return finish("invalid_arguments")
                    repairs += 1
                    LOG.warning("tool_arguments_retry")
                    hint = (
                        f"invalid_arguments ({bad_reason}). "
                        "Исправь аргументы по описанию инструмента."
                        if bad_reason
                        else "invalid_arguments. Исправь аргументы по описанию инструмента."
                    )
                    bad_spec = next((t for t in session.tools if t.name == bad_call.name), None)
                    if bad_spec and bad_spec.mutating:
                        t_key, t_label = _mutation_target(bad_call)
                        unresolved_failures[t_key] = (t_label, "некорректные аргументы")
                        ctx.actions.append(
                            ActionRecord(bad_call, "failed", "invalid_arguments", mutating=True)
                        )
                    ctx.observations += (
                        Observation(bad_call, hint[: limits.max_result_chars], None, error=True),
                    )
                    continue
            budget.reserve_batch(len(batch), need_step=True)
            reserved_calls = len(batch)
            step_reserved = True
            group = ctx.step if len(batch) > 1 else None
            batch_declined: dict[str, str] = {}
            try:
                for call in batch:
                    try:
                        if invoke(call, group, batch_declined):
                            ctx.final_only = True
                            break
                    except InvalidArguments as exc:
                        if (
                            isinstance(exc, RejectedArguments)
                            and str(exc) == "secret_detected"
                            and call.name == "file_read"
                        ):
                            reserved_calls -= 1
                            ctx.tool_calls += 1
                            note = (
                                "Файл пропущен фильтром секретов: в содержимом найден фрагмент, "
                                "похожий на ключ, токен или пароль. Продолжай без этого файла."
                            )
                            ctx.actions.append(
                                ActionRecord(call, "failed", "secret_detected", mutating=False)
                            )
                            obs = session.hooks.after_tool(
                                ctx, Observation(call, note, group, error=True)
                            )
                            ctx.end_attempt("tool_failed")
                            ctx.observations += (obs,)
                            continue
                        reason = safe(str(exc))[:160]
                        detail_msg = (
                            "отклонённые аргументы"
                            if isinstance(exc, RejectedArguments)
                            else (reason or "недопустимые аргументы")
                        )
                        last_failure_detail = f"вызов {safe(call.name)[:60]}: {detail_msg}"
                        if (
                            phase != "tool"
                            or ctx.step == 0
                            or isinstance(exc, RejectedArguments)
                            or repairs >= limits.argument_retries
                            or ctx.total_steps + 1 >= limits.max_steps
                            or ctx.tool_calls >= limits.max_tool_calls
                        ):
                            return finish("invalid_arguments")
                        ctx.end_attempt("invalid_arguments")
                        repairs += 1
                        LOG.warning("tool_arguments_retry")
                        hint = (
                            f"invalid_arguments ({reason}). "
                            "Исправь аргументы по описанию инструмента."
                            if reason
                            else "invalid_arguments. Исправь аргументы по описанию инструмента."
                        )
                        call_spec = next((t for t in session.tools if t.name == call.name), None)
                        if call_spec and call_spec.mutating:
                            t_key, t_label = _mutation_target(call)
                            unresolved_failures[t_key] = (t_label, "некорректные аргументы")
                            ctx.actions.append(
                                ActionRecord(call, "failed", "invalid_arguments", mutating=True)
                            )
                        ctx.observations += (
                            Observation(call, hint[: limits.max_result_chars], group, error=True),
                        )
            finally:
                budget.refund_tools(reserved_calls)
                reserved_calls = 0
    except (ProviderFailure, ToolFailure) as exc:
        return finish(public_status(exc.status))
    except InvalidArguments:
        return finish("invalid_arguments")
    except TimeoutError:
        return finish("timeout")
    except KeyboardInterrupt:
        return finish("cancelled")
    except Exception as exc:
        # Third-party exceptions can contain credentials or request bodies.
        LOG.error(
            "call_failed",
            extra={"status": phase + "_error", "exc_type": type(exc).__name__},
        )
        return finish(phase + "_error")
    finally:
        budget.refund_tools(reserved_calls)
        if step_reserved:
            budget.refund_step()
    return finish("step_limit")
