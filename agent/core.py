"""Simple bounded ReAct loop operating directly on Session.transcript (messages[])."""

import time
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType

from .budget import Budget
from .checkpoint import (
    FILE_TOOLS,
    TASK_TOOLS,
    Checkpoint,
    CheckpointConflict,
    Receipt,
    operation_key,
    session_tasks,
    workspace_id,
)
from .guard import Approval, Deny, StepStatus, TaskEvents
from .harness import Session
from .observability import LOG, public_status, safe
from .providers import (
    Answer,
    Decision,
    Message,
    ModelResponse,
    Provider,
    ProviderFailure,
    ToolBatch,
    Turn,
)
from .storage import MemoryErrorLocal, mask_secrets
from .tools import (
    ActionError,
    InvalidArguments,
    RejectedArguments,
    Tool,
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
    provider: Provider
    budget: Budget
    deadline: float


active: ContextVar[Execution] = ContextVar("active_task")
_UNRESOLVED_HEADER = "\n\nНевыполненные изменения:\n"


def _mutation_target(call: ToolCall) -> tuple[tuple[str, ...], str]:
    if call.name in {"file_write", "file_patch", "table_write"} and "path" in call.arguments:
        raw_path = str(call.arguments["path"]).strip()
        norm = Path(raw_path).as_posix() if raw_path else ""
        # A retry can change the write mode without changing the intended contents.
        fields = {
            "file_patch": ("old_text", "new_text"),
            "file_write": ("content",),
            "table_write": ("data",),
        }
        keys = fields[call.name]
        intent = (
            tuple(str(call.arguments[k]) for k in keys)
            if all(k in call.arguments for k in keys)
            else ()
        )
        target = (call.name, norm, *intent)
        return target, f"{call.name} {safe(raw_path)[:80]}"
    if call.name in {"task_update", "task_delete"} and "task_id" in call.arguments:
        ident = str(call.arguments["task_id"]).strip().upper()
        return ("task", ident), f"{call.name} {safe(ident)}"
    if call.name == "task_add":
        return ("task_add", str(call.arguments.get("text", "")).strip().casefold()), call.name
    return (call.name, ""), call.name


def _truncate_result(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n… [обрезано по лимиту результата]"
    return text[: max(32, limit - len(marker))].rstrip() + marker


def run_task(
    question: str,
    session: Session,
    provider: Provider,
    *,
    approve: Approval | None = None,
    budget: Budget | None = None,
    events: TaskEvents | None = None,
) -> Result:
    text_q = question.strip()
    if not text_q:
        return Result("empty_task", None, 0, 0, 0)

    limits = session.profile.limits
    started = time.monotonic()
    budget = budget or Budget(
        limits.max_steps, limits.max_tool_calls, tokens=limits.max_total_tokens
    )
    deadline = min(started + limits.timeout_seconds, budget.deadline)
    parent = active.get(None)
    if parent:
        deadline = min(deadline, parent.deadline)

    steps = 0
    tool_calls = 0
    task_charged = 0
    responses: list[ModelResponse] = []
    completed_ok_calls: set[tuple[str, tuple[tuple[str, str | int | bool], ...]]] = set()
    mutated_ok_keys: set[tuple[str, tuple[tuple[str, str | int | bool], ...]]] = set()
    declined_tools: set[str] = set()
    needs_approval: list[str] = []
    declined_labels: list[str] = []
    unresolved_failures: dict[tuple[str, ...], tuple[str, str]] = {}
    final_only = False
    output_retried = False
    citation_retry = False
    consecutive_errors = 0
    pending_tool_ids: list[tuple[str, str]] = []
    plan: list[StepStatus] = []
    step_reserved = False
    reserved_calls = 0
    known = {spec.name: spec for spec in session.tools}
    recovered = session.checkpoint
    verified_id: str | None = None
    staged = False
    retry_seen = False
    labels: tuple[str, ...] = ()
    recorded_todo: tuple[str, ...] = ()
    used_ids = {
        c.call_id for msg in session.transcript.messages for c in msg.tool_calls if c.call_id
    }
    call_seq = 0

    def remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return left

    def assign_ids(batch: tuple[ToolCall, ...]) -> tuple[ToolCall, ...]:
        nonlocal call_seq
        supplied = {c.call_id for c in batch if c.call_id}
        assigned = []
        for call in batch:
            cid = call.call_id
            while not cid or cid in used_ids:
                call_seq += 1
                cid = f"call_{call_seq}"
                if cid in supplied:
                    cid = None
            used_ids.add(cid)
            assigned.append(replace(call, call_id=cid))
        return tuple(assigned)

    def failure(call: ToolCall, message: str) -> tuple[str, bool]:
        spec = known.get(call.name)
        if spec and spec.mutating:
            target, label = _mutation_target(call)
            reason = safe(message).strip().partition("\n")[0][:200] or "ошибка записи"
            unresolved_failures[target] = (label, reason)
        return message, True

    def prepare(call: ToolCall) -> tuple[ToolCall, Tool] | str:
        spec = known.get(call.name)
        if spec is None:
            return f"Ошибка: инструмент «{safe(call.name)[:60]}» не зарегистрирован."
        if not isinstance(call.arguments, Mapping):
            return "Ошибка: аргументы инструмента должны быть объектом JSON."
        cleaned = clean_optional_args(spec, call.arguments)
        call = replace(call, arguments=MappingProxyType(cleaned))
        try:
            return call, session.resolve(call)
        except InvalidArguments as exc:
            reason = safe(str(exc))[:180] or "недопустимые аргументы"
            return f"Ошибка аргументов ({reason}). Исправь параметры по описанию."

    def close_dangling_tools() -> tuple[str, ...]:
        remaining_labels = labels[-len(pending_tool_ids) :] if pending_tool_ids else ()
        while pending_tool_ids:
            cid, name = pending_tool_ids.pop(0)
            verified = cid == verified_id
            if verified:
                remaining_labels = remaining_labels[1:]
            session.transcript.append(
                Message(
                    "tool",
                    "Запись проверена и выполнена." if verified else "Прервано.",
                    tool_call_id=cid,
                    tool_name=name,
                    error=not verified,
                )
            )
        return remaining_labels

    def close_plan() -> None:
        if plan:
            outcomes = tuple(plan)
            plan.clear()
            if events and events.on_plan_done:
                events.on_plan_done(outcomes)

    def record(state: Checkpoint, todo: tuple[str, ...]) -> None:
        nonlocal staged, recorded_todo
        session.checkpoint = state
        recorded_todo = todo
        if session.archive and session.archive.enabled:
            session.archive.save(
                Turn(text_q, state.summary(todo)), pending=state, replace_last=staged
            )
            if not session.archive.enabled:
                raise CheckpointConflict("Не удалось сохранить состояние операции.")
            staged = True
        LOG.info("checkpoint_recorded", extra={"rows": len(state.done)})

    def update_progress(remaining_labels: tuple[str, ...]) -> None:
        state = session.checkpoint
        if staged and state and not state.uncertain:
            failed = (label for label, _ in unresolved_failures.values())
            todo = (*failed, *declined_labels, *remaining_labels)
            if todo != recorded_todo:
                record(state, todo)

    def finish(status: str, answer: str | None = None) -> Result:
        remaining_labels = close_dangling_tools()
        close_plan()
        elapsed = int((time.monotonic() - started) * 1000)
        usage: dict[str, int] = {}
        for item in responses:
            for key, count in item.usage.items():
                usage[key] = usage.get(key, 0) + count
        reasoning_chars = sum(r.reasoning_chars for r in responses)
        finish_reason = responses[-1].finish_reason if responses else None
        if status == "ok" and answer is not None:
            if unresolved_failures:
                details = "\n".join(
                    f"- {label}: {reason}" for label, reason in unresolved_failures.values()
                )
                answer = f"{answer.rstrip()}{_UNRESOLVED_HEADER}{details}"
            session.transcript.append(Message("assistant", answer))
            session.transcript.trim_to_limits()
            # An informational follow-up (e.g. "what happened?") is not a retry.
            keep = recovered if not retry_seen and session.checkpoint is recovered else None
            if session.archive:
                session.archive.save(Turn(text_q, answer), pending=keep, replace_last=staged)
            session.checkpoint = keep
        else:
            if status != "recovery_conflict":
                try:
                    update_progress(remaining_labels)
                except MemoryErrorLocal:
                    LOG.warning("checkpoint_update_failed")
            if session.memory:
                session.memory.pending = None
            session.transcript.trim_to_limits()
        log = LOG.info if status == "ok" else LOG.warning
        log(
            "task_finished",
            extra={
                "status": status,
                "steps": steps,
                "tool_calls": tool_calls,
                "duration_ms": elapsed,
                "reasoning_chars": reasoning_chars,
                **{
                    k: usage[k]
                    for k in (
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                        "reasoning_tokens",
                    )
                    if k in usage
                },
            },
        )
        return Result(
            status, answer, steps, tool_calls, elapsed, usage, finish_reason, reasoning_chars
        )

    def confirm(call: ToolCall) -> bool | Deny:
        nonlocal deadline
        if approve is None:
            return False
        remaining()
        wait_start = time.monotonic()
        try:
            return approve(call)
        finally:
            deadline += time.monotonic() - wait_start

    def execute_call(
        call: ToolCall, tool: Tool, *, direct: bool = False, plan_index: int | None = None
    ) -> tuple[str, bool]:
        nonlocal tool_calls, final_only, reserved_calls, retry_seen, verified_id
        spec = tool.spec
        if final_only:
            return failure(call, "Инструменты отключены до завершения задачи.")
        if call.name in declined_tools:
            return "Ошибка: вызов отклонён в этом ходе. Продолжи без этого инструмента.", True

        call_key = canonical_call(call)
        tracked = spec.mutating and (
            (call.name in FILE_TOOLS and "files" in session.capabilities)
            or (call.name in TASK_TOOLS and "tasks" in session.capabilities)
        )
        if tracked and recovered:
            try:
                key = operation_key(call)
            except InvalidArguments:
                return failure(call, "Путь запрещён политикой.")
            if any(r.key == key for r in recovered.done):
                assert session.checkpoint
                session.checkpoint.verify(session)
                retry_seen = True
                LOG.info("checkpoint_duplicate_skipped")
                return "Изменение уже выполнено до сбоя и проверено. Повтор пропущен.", False
        if spec.mutating and call_key in mutated_ok_keys:
            return "Операция с этими аргументами уже выполнена. Не повторяй вызов.", True
        if not spec.mutating and call_key in completed_ok_calls:
            return (
                "Этот вызов уже выполнялся с тем же результатом; используй данные выше "
                "или укажи другие параметры (например start_line/end_line)."
            ), False

        if session.web is not None and call.name == "web_search" and session.web.searches >= 2:
            final_only = True
            return "Достигнут лимит веб-поисков (2). Ответь по уже найденным источникам.", True
        if session.web is not None and call.name == "web_extract" and session.web.extracts >= 2:
            final_only = True
            return "Достигнут лимит чтений страниц (2). Ответь по уже собранным данным.", True

        verdict = session.guard.check(
            call,
            spec,
            direct=direct,
            has_user_memory=bool(session.memory and session.memory.has_user_data()),
        )
        if verdict == "deny":
            declined_tools.add(call.name)
            return "Ошибка: вызов запрещён политикой изоляции в этом ходе.", True
        if verdict == "ask":
            if approve is None:
                reason = "Подтверждение недоступно в этом режиме."
                if spec.mutating:
                    needs_approval.append(_mutation_target(call)[1])
                    return failure(call, reason)
                declined_tools.add(call.name)
                return reason, True
            preview = call
            if call.name == "task_delete" and (tasks := session_tasks(session)) is not None:
                item = tasks.get_item(str(call.arguments["task_id"]))
                if item is None:
                    return failure(call, "Задача не найдена.")
                preview = replace(call, approval_detail=item.render_line())
                tool = replace(tool, execute=partial(tasks.tool_delete, expected=item))
            decision = confirm(preview)
            if decision is not True:
                reason = (
                    decision.reason if isinstance(decision, Deny) else "Отклонено пользователем."
                )
                declined_tools.add(call.name)
                return f"Действие не выполнено: {reason} Продолжи без него.", True

        if tool_calls >= limits.max_tool_calls:
            final_only = True
            return (
                "Достигнут лимит вызовов инструментов. Дай итоговый ответ по уже собранным данным.",
                True,
            )

        state = None
        todo = labels[plan_index:] if tracked and plan_index is not None else ()
        if tracked:
            state = session.checkpoint or Checkpoint(workspace_id(session))
            state.prepare(session, call)
            record(replace(state, uncertain=True), todo)
        timeout = remaining()
        if direct:
            budget.reserve_tool()
        else:
            reserved_calls -= 1
        tool_calls += 1
        if plan and plan_index is not None:
            plan[plan_index] = "unconfirmed"
        t0 = time.monotonic()
        token = active.set(Execution(session, provider, budget, deadline))
        try:
            LOG.debug("tool_call", extra={"tool_calls": tool_calls})
            raw_out = tool.execute(call.arguments, timeout)
        except RejectedArguments:
            if state:
                record(state, todo)
            return failure(call, "Ошибка безопасности: путь или аргумент запрещён политикой.")
        except InvalidArguments as exc:
            if state:
                record(state, todo)
            reason = safe(str(exc))[:180] or "недопустимые аргументы"
            return failure(call, f"Ошибка аргументов ({reason}). Исправь параметры и повтори.")
        except ToolFailure as exc:
            if state:
                raise CheckpointConflict("Результат записи не подтверждён.") from exc
            return failure(call, f"Ошибка инструмента ({public_status(exc.status)}).")
        except (TimeoutError, KeyboardInterrupt):
            raise
        except Exception as exc:
            LOG.error("call_failed", extra={"status": "tool_error", "exc_type": type(exc).__name__})
            if state:
                raise CheckpointConflict("Результат записи не подтверждён.") from exc
            return failure(call, "Ошибка выполнения инструмента.")
        finally:
            active.reset(token)

        if state:
            if not isinstance(raw_out, str):
                raise CheckpointConflict("Результат записи не подтверждён.")
            if isinstance(raw_out, ActionError):
                record(state, todo)
            else:
                receipt = Receipt.capture(session, call)
                verified_id = call.call_id
                if plan and plan_index is not None:
                    plan[plan_index] = "done"
                record(replace(state, done=(*state.done, receipt)), todo[1:])
        remaining()
        elapsed_ms = (time.monotonic() - t0) * 1000
        if not isinstance(raw_out, str):
            return failure(call, "Ошибка инструмента: некорректный формат результата.")
        is_err = isinstance(raw_out, ActionError)
        output = mask_secrets(raw_out) if spec.domain == "files" else str(raw_out)
        content = _truncate_result(output, limits.max_result_chars)
        if spec.mutating and not is_err:
            target, _ = _mutation_target(call)
            unresolved_failures.pop(target, None)
            # A successful retry also supplies previously missing required fields.
            unresolved_failures.pop(target[:2], None)
        session.guard.record(spec, ok=not is_err)
        if not is_err:
            if spec.mutating:
                mutated_ok_keys.add(call_key)
                completed_ok_calls.difference_update(
                    {key for key in completed_ok_calls if known[key[0]].domain == spec.domain}
                )
            else:
                completed_ok_calls.add(call_key)
            if session.skills is not None and (call.name == "skill_load" or spec.untrusted_output):
                session.skills.can_load = False
        if events and events.on_tool_done:
            events.on_tool_done(call, elapsed_ms, is_err)
        return failure(call, content) if is_err else (content, False)

    if recovered:
        try:
            recovered.verify(session)
            if session.archive and session.archive.enabled:
                _ = session.archive.revision
        except (OSError, ValueError):
            LOG.warning("checkpoint_conflict")
            return Result("recovery_conflict", None, 0, 0, 0)
    LOG.info("task_started")
    try:
        session.begin_task(text_q)
        session.transcript.append(Message("user", text_q))

        # Handle direct /search <query> command without asking for web approval.
        q_parts = text_q.split(None, 1)
        if (
            session.web is not None
            and q_parts
            and q_parts[0].casefold() == "/search"
            and len(q_parts) > 1
            and q_parts[1].strip()
        ):
            (search_call,) = assign_ids((ToolCall("web_search", {"query": q_parts[1].strip()}),))
            assert search_call.call_id is not None
            session.transcript.append(Message("assistant", "", tool_calls=(search_call,)))
            pending_tool_ids.append((search_call.call_id, search_call.name))
            search = prepare(search_call)
            out_text, is_err = (
                (search, True) if isinstance(search, str) else execute_call(*search, direct=True)
            )
            pending_tool_ids.pop(0)
            session.transcript.append(
                Message(
                    "tool",
                    out_text,
                    tool_call_id=search_call.call_id,
                    tool_name=search_call.name,
                    error=is_err,
                )
            )

        while steps < limits.max_steps:
            if (
                not final_only
                and tool_calls > 0
                and (
                    steps == limits.max_steps - 1
                    or budget.steps + int(step_reserved) == 1
                    or tool_calls >= limits.max_tool_calls
                )
            ):
                final_only = True

            req = session.request(final_only=final_only)
            if citation_retry and session.web:
                req = replace(req, instructions=req.instructions + "\n" + session.web.retry_hint())
            try:
                fitted, ctx_chars = req.fit_context(limits.context_chars)
            except ProviderFailure as exc:
                if exc.status == "context_limit" and not final_only:
                    final_only = True
                    req = session.request(final_only=True)
                    fitted, ctx_chars = req.fit_context(limits.context_chars)
                else:
                    raise
            session.last_context_chars = ctx_chars

            timeout = remaining()
            fitted, reserved = budget.model(
                fitted,
                limits.max_total_tokens,
                task_charged=task_charged,
                step_reserved=step_reserved,
            )
            step_reserved = False
            task_charged += reserved
            steps += 1
            session.last_local_usage = None
            LOG.debug("provider_call", extra={"steps": steps})
            if events and events.on_model_start:
                events.on_model_start()
            try:
                raw_resp = provider.complete(fitted, timeout=timeout)
            except ProviderFailure as exc:
                if exc.usage:
                    task_charged += budget.settle(reserved, exc.usage)
                    responses.append(ModelResponse(None, exc.usage, "error", exc.reasoning_chars))
                raise
            except (TimeoutError, KeyboardInterrupt):
                raise
            except Exception as exc:
                LOG.error(
                    "call_failed",
                    extra={"status": "provider_error", "exc_type": type(exc).__name__},
                )
                return finish("provider_error")

            if isinstance(raw_resp, ModelResponse):
                response = raw_resp
            elif isinstance(raw_resp, (Answer, ToolCall, ToolBatch)):
                response = ModelResponse(
                    raw_resp,
                    finish_reason="stop" if isinstance(raw_resp, Answer) else "tool_calls",
                )
            else:
                return finish("invalid_response")

            if fitted.model.ollama and "prompt_tokens" in response.usage:
                session.last_local_usage = response.usage["prompt_tokens"], fitted.model.max_tokens
            task_charged += budget.settle(reserved, response.usage)
            responses.append(response)
            if events and events.on_model_end:
                events.on_model_end(response.usage, response.reasoning_chars)

            remaining()
            if response.finish_reason == "length":
                if not output_retried and steps < limits.max_steps and budget.has_step():
                    output_retried = True
                    final_only = True
                    LOG.warning("output_limit_retry")
                    continue
                return finish("output_limit")

            decision: Decision | None = response.decision
            if isinstance(decision, Answer):
                if not isinstance(decision.text, str) or not decision.text.strip():
                    return finish("invalid_response")
                answer = session.web.answer(decision.text) if session.web else decision.text
                if answer is None:
                    assert session.web is not None
                    diagnostic = {
                        "reason_code": session.web.citation_issue,
                        "finish_reason": "stop" if response.finish_reason == "stop" else "other",
                        "has_content": True,
                        "proposed_calls": 0,
                    }
                    if citation_retry or steps >= limits.max_steps or not budget.has_step():
                        LOG.warning("invalid_citations", extra=diagnostic)
                        return finish("invalid_citations")
                    citation_retry = final_only = True
                    LOG.warning("citation_retry", extra=diagnostic)
                    continue
                return finish("ok", answer)

            if not isinstance(decision, (ToolCall, ToolBatch)):
                return finish("invalid_response")

            if fitted.final_only:
                return finish("forbidden_tool")
            if steps == limits.max_steps:
                return finish("step_limit")

            raw_calls = decision.calls if isinstance(decision, ToolBatch) else (decision,)
            if not raw_calls or any(
                not isinstance(c, ToolCall) or not isinstance(c.name, str) for c in raw_calls
            ):
                return finish("invalid_response")

            calls = assign_ids(raw_calls)
            stored_calls = tuple(
                c
                if isinstance(c.arguments, Mapping)
                else replace(c, arguments=MappingProxyType({}))
                for c in calls
            )
            session.transcript.append(Message("assistant", "", tool_calls=stored_calls))
            for c in calls:
                assert c.call_id is not None
                pending_tool_ids.append((c.call_id, c.name))
            labels = tuple(_mutation_target(c)[1] if c.name in known else "?" for c in stored_calls)

            # Validate all schemas before the first write. Policy is still checked at
            # dispatch time because earlier reads can change the permission gate.
            prepared = [prepare(c) for c in calls]
            writes = any(c.name in known and known[c.name].mutating for c in calls)
            available = limits.max_tool_calls - tool_calls
            batch_error = ""
            if writes:
                invalid = next((item for item in prepared if isinstance(item, str)), None)
                if invalid:
                    batch_error = f"Записи отменены. {invalid}"
                elif len(calls) > available:
                    final_only = True
                    batch_error = "Записи отменены: превышен лимит вызовов инструментов."

            if not batch_error:
                count = min(available, sum(not isinstance(item, str) for item in prepared))
                budget.reserve_batch(count)
                step_reserved = True
                reserved_calls = count

            if len(calls) > 1 and events and (events.on_plan or events.on_plan_done):
                plan.extend(["skipped"] * len(calls))
                if events.on_plan:
                    # Only registered names, never arguments or arbitrary model text.
                    events.on_plan(tuple(c.name if c.name in known else "?" for c in calls))

            dispatch = zip(calls, prepared, stored_calls, strict=True)
            for index, (c, item, stored) in enumerate(dispatch):
                assert c.call_id is not None
                if batch_error:
                    out_text, is_err = failure(stored, batch_error)
                elif isinstance(item, str):
                    out_text, is_err = failure(stored, item)
                else:
                    out_text, is_err = execute_call(*item, plan_index=index)
                    if is_err and c.name in declined_tools and item[1].spec.mutating:
                        declined_labels.append(f"{labels[index]} (отклонено, не повторяй)")
                    if plan and plan[index] == "unconfirmed":
                        plan[index] = "failed" if is_err else "done"
                pending_tool_ids.pop(0)
                session.transcript.append(
                    Message(
                        "tool",
                        out_text,
                        tool_call_id=c.call_id,
                        tool_name=c.name,
                        error=is_err,
                    )
                )
                if is_err:
                    consecutive_errors += 1
                else:
                    consecutive_errors = 0

            update_progress(())
            close_plan()
            budget.refund_tools(reserved_calls)
            reserved_calls = 0
            if needs_approval:
                return finish(
                    "approval_required",
                    "Без подтверждения не выполнены изменения: "
                    + ", ".join(needs_approval)
                    + ". Запустите Smith в терминале без --json.",
                )
            if consecutive_errors >= 3:
                final_only = True

        return finish("step_limit")
    except (ProviderFailure, ToolFailure) as exc:
        return finish(public_status(exc.status))
    except TimeoutError:
        return finish("timeout")
    except KeyboardInterrupt:
        return finish("cancelled")
    except CheckpointConflict:
        LOG.warning("checkpoint_conflict")
        return finish("recovery_conflict")
    except MemoryErrorLocal:
        LOG.warning("storage_error")
        return finish("memory_error")
    except Exception as exc:
        LOG.error("call_failed", extra={"status": "engine_error", "exc_type": type(exc).__name__})
        return finish("error")
    finally:
        budget.refund_tools(reserved_calls)
        if step_reserved:
            budget.refund_step()
