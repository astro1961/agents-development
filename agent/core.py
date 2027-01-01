"""Simple bounded ReAct loop operating directly on Session.transcript (messages[])."""

import re
import time
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType

from .batch import BatchTracker, mutation_target
from .budget import Budget
from .checkpoint import (
    FILE_TOOLS,
    TASK_TOOLS,
    CheckpointConflict,
    Receipt,
    TurnCheckpoint,
    _workspace,
    session_tasks,
)
from .graphics import validate_request
from .guard import Approval, Deny, TaskEvents
from .harness import Session
from .image_generation import resolve_for_profile
from .observability import LOG, public_status, safe
from .providers import (
    Answer,
    Decision,
    EmptyCompletion,
    Message,
    ModelResponse,
    Provider,
    ProviderFailure,
    ToolBatch,
)
from .storage import MemoryErrorLocal, mask_secrets
from .tools import (
    IMAGE_TOOLS,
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
_SAVE_REPORT = re.compile(
    r"(?i)(?:^|[.!?;\n]\s*|\b(?:и|and)\s+)(?:пожалуйста[, ]+|please )?"
    r"(?:сохрани(?:те)?|запиши(?:те)?|save|write)\b"
)
_REREAD_TABLE = re.compile(
    r"""(?i)(?:^|[.!?;\n]\s*|\b(?:и|and)\s+)(?:перечитай(?:те)?|re-?read)\s+"""
    r"""[\x22'`]?([\w./-]+\.(?:csv|tsv|xlsx))\b"""
)
_TABLE_READERS = {"table_read", "file_read", "table_aggregate"}
_SAVED = re.compile(
    r"(?i)(?<!не )(?<!not )\b(?:сохран[её]н[аоы]?|записан[аоы]?|сохранил[аи]?|"
    r"записал[аи]?|saved|written)\b"
)
_UNRESOLVED_HEADER = "\n\nНевыполненные изменения:\n"
_STRAY_SCRIPTS = re.compile(r"[\u0600-\u06ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
_SCRIPT_REQUEST = re.compile(
    r"(?i)(?:китайск|японск|корейск|арабск|иероглиф|кандзи|хангыль|"
    r"chinese|japanese|korean|arabic|kanji|hanzi|hangul|cjk)"
)
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_LATIN = re.compile(r"[A-Za-z]")
_ENGLISH_REQUEST = re.compile(
    r"(?i)(?:английск|по-английски|на\s+английском|латиниц|english|translate|перевед)"
)
_FENCED_CODE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_URL_TEXT = re.compile(r"https?://\S+")


def _has_language_drift(answer: str, question: str, context_texts: Sequence[str]) -> bool:
    found = _STRAY_SCRIPTS.findall(answer)
    if found and not _SCRIPT_REQUEST.search(question):
        allowed = set(_STRAY_SCRIPTS.findall(question))
        for text in context_texts:
            if text:
                allowed.update(_STRAY_SCRIPTS.findall(text))
        if any(ch not in allowed for ch in found):
            return True
    # Catch full drift from a Russian question into an English-only answer (e.g. after English web).
    stripped = answer.lstrip()
    if (
        len(_CYRILLIC.findall(question)) >= 8
        and not _ENGLISH_REQUEST.search(question)
        and not stripped.startswith(("{", "["))
    ):
        prose = _URL_TEXT.sub(" ", _INLINE_CODE.sub(" ", _FENCED_CODE.sub(" ", answer)))
        cyr = len(_CYRILLIC.findall(prose))
        lat = len(_LATIN.findall(prose))
        if cyr + lat >= 120 and cyr / (cyr + lat) < 0.15:
            return True
    return False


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
    parent = active.get(None)
    hard_deadline = min(budget.deadline, parent.deadline) if parent else budget.deadline
    deadline = min(started + limits.timeout_seconds, hard_deadline)

    steps = 0
    tool_calls = 0
    task_charged = 0
    responses: list[ModelResponse] = []
    completed_ok_calls: set[tuple[str, tuple[tuple[str, str | int | bool], ...]]] = set()
    mutated_ok_keys: set[tuple[str, tuple[tuple[str, str | int | bool], ...]]] = set()
    declined_tools: set[str] = set()
    declined_paths: set[tuple[str, ...]] = set()
    needs_approval: list[str] = []
    declined_labels: list[str] = []
    unresolved_failures: dict[tuple[str, ...], tuple[str, str]] = {}
    final_only = False
    output_retried = False
    citation_retry = False
    script_retried = False
    report_requested = (
        session.checkpoint is None
        and any(ext in text_q.casefold() for ext in (".md", "markdown"))
        and bool(_SAVE_REPORT.search(text_q))
    )
    reread = _REREAD_TABLE.search(text_q) if session.checkpoint is None else None
    pending_read = (
        Path(reread[1]) if reread and any(t.name in _TABLE_READERS for t in session.tools) else None
    )
    write_proposed = report_retried = False
    file_hint = ""
    approval_wait = 0.0
    consecutive_errors = 0
    step_reserved = False
    reserved_calls = 0
    known = {spec.name: spec for spec in session.tools}
    checkpoint = TurnCheckpoint(session, text_q)
    batch = BatchTracker(session.transcript, known, events)

    def remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return left

    def failure(call: ToolCall, message: str) -> tuple[str, bool]:
        spec = known.get(call.name)
        if spec and spec.mutating:
            target, label = mutation_target(call)
            reason = safe(message).strip().partition("\n")[0][:200] or "ошибка записи"
            unresolved_failures[target] = (label, reason)
        return message, True

    def prepare(call: ToolCall) -> tuple[ToolCall, Tool] | str:
        spec = known.get(call.name)
        if spec is None:
            return f"Ошибка: инструмент «{safe(call.name)[:60]}» не зарегистрирован."
        if spec.domain == "web" and session.web is not None:
            # Even a request stopped before network I/O must use this turn's evidence.
            session.web.requested = True
        if not isinstance(call.arguments, Mapping):
            return "Ошибка: аргументы инструмента должны быть объектом JSON."
        cleaned = clean_optional_args(spec, call.arguments)
        if call.name == "image_generate":
            resolved = resolve_for_profile(session.profile.profile_id, session.profile.model_key)
            if resolved is None:
                return "Ошибка: нет настроенной модели генерации изображений."
            requested = cleaned.get("provider")
            if requested is not None and requested != resolved:
                return (
                    f"Ошибка: активна модель генерации «{safe(resolved)}»; "
                    "сменить её можно только через /image-model."
                )
            cleaned["provider"] = resolved
        call = replace(call, arguments=MappingProxyType(cleaned))
        try:
            tool = session.resolve(call)
            if call.name in IMAGE_TOOLS:
                validate_request(call.name, call.arguments)
            return call, tool
        except RejectedArguments:
            return "Ошибка: аргументы запрещены политикой."
        except InvalidArguments as exc:
            reason = safe(str(exc))[:180] or "недопустимые аргументы"
            return f"Ошибка аргументов ({reason}). Исправь параметры по описанию."

    def update_progress(remaining_labels: tuple[str, ...]) -> None:
        failed = (label for label, _ in unresolved_failures.values())
        checkpoint.update_progress((*failed, *declined_labels, *remaining_labels))

    def finish(status: str, answer: str | None = None) -> Result:
        remaining_labels = batch.close()
        elapsed = max(0, int((time.monotonic() - started - approval_wait) * 1000))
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
            checkpoint.finish(answer)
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
        nonlocal deadline, approval_wait
        if approve is None:
            return False
        remaining()
        wait_start = time.monotonic()
        try:
            return approve(call)
        finally:
            waited = max(0.0, time.monotonic() - wait_start)
            approval_wait += waited
            deadline = min(deadline + waited, hard_deadline)

    def execute_call(call: ToolCall, tool: Tool, *, direct: bool = False) -> tuple[str, bool]:
        nonlocal tool_calls, final_only, reserved_calls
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
        write_path = None
        if tracked:
            try:
                if call.name in FILE_TOOLS and (workspace := _workspace(session)) is not None:
                    write_path = workspace.normalize_path(str(call.arguments["path"]))
                    if write_path in declined_paths:
                        return "Запись этого файла отклонена в текущем ходе. Не повторяй.", True
                if checkpoint.already_done(call):
                    return "Изменение уже выполнено до сбоя и проверено. Повтор пропущен.", False
            except InvalidArguments:
                return failure(call, "Путь запрещён политикой.")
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
                    needs_approval.append(mutation_target(call)[1])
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
            remaining()  # Do not start a write checkpoint after an external deadline.
            if decision is not True:
                reason = (
                    decision.reason if isinstance(decision, Deny) else "Отклонено пользователем."
                )
                declined_tools.add(call.name)
                if write_path is not None:
                    declined_paths.add(write_path)
                    return (
                        f"Файл не записан. {reason} В этом ходе не повторяй запись "
                        "другими инструментами. Если пользователь снова попросит сохранить "
                        "файл в новом сообщении, потребуется новое подтверждение.",
                        True,
                    )
                if spec.sends_external and call.name in ("web_search", "web_extract"):
                    return (
                        f"Действие не выполнено: {reason} Внешние данные не получены: "
                        "не ссылайся на непроверенные отчёты или источники и явно укажи, "
                        "если отвечаешь по памяти.",
                        True,
                    )
                return f"Действие не выполнено: {reason} Продолжи без него.", True

        if tool_calls >= limits.max_tool_calls:
            final_only = True
            return (
                "Достигнут лимит вызовов инструментов. Дай итоговый ответ по уже собранным данным.",
                True,
            )

        todo = batch.remaining if tracked else ()
        state = checkpoint.prepare(call, todo) if tracked else None
        timeout = remaining()
        if direct:
            budget.reserve_tool()
        else:
            reserved_calls -= 1
        tool_calls += 1
        batch.started()
        t0 = time.monotonic()
        token = active.set(Execution(session, provider, budget, deadline))
        try:
            LOG.debug("tool_call", extra={"tool_calls": tool_calls})
            raw_out = tool.execute(call.arguments, timeout)
        except RejectedArguments:
            if state:
                checkpoint.record(state, todo)
            return failure(call, "Ошибка безопасности: путь или аргумент запрещён политикой.")
        except InvalidArguments as exc:
            if state:
                checkpoint.record(state, todo)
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
                checkpoint.record(state, todo)
            else:
                receipt = Receipt.capture(session, call)
                batch.verified()
                checkpoint.record(replace(state, done=(*state.done, receipt)), todo[1:])
                if call.name in IMAGE_TOOLS and events and events.on_image:
                    events.on_image(receipt.target)
        remaining()
        elapsed_ms = (time.monotonic() - t0) * 1000
        if not isinstance(raw_out, str):
            return failure(call, "Ошибка инструмента: некорректный формат результата.")
        is_err = isinstance(raw_out, ActionError)
        output = mask_secrets(raw_out) if spec.domain == "files" else str(raw_out)
        content = _truncate_result(output, limits.max_result_chars)
        if spec.mutating and not is_err:
            target, _ = mutation_target(call)
            unresolved_failures.pop(target, None)
            # A successful retry also supplies previously missing required fields.
            unresolved_failures.pop(target[:2], None)
            if call.name in FILE_TOOLS and len(target) >= 2:
                ws = _workspace(session)
                root_prefix = f"{ws.root.name}/" if ws else ""
                leaf = Path(target[1]).name
                intent = target[2:]
                for old_target in list(unresolved_failures):
                    if len(old_target) < 2 or old_target[0] != call.name:
                        continue
                    old_path = old_target[1]
                    old_intent = old_target[2:]
                    is_bad_path = (
                        old_path.startswith(("/", "~"))
                        or ".." in Path(old_path).parts
                        or (bool(root_prefix) and old_path.startswith(root_prefix))
                    )
                    if (
                        is_bad_path
                        and Path(old_path).name == leaf
                        and (not old_intent or old_intent == intent)
                    ):
                        unresolved_failures.pop(old_target, None)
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

    try:
        checkpoint.verify_recovery()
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
            (search_call,) = batch.register(
                (ToolCall("web_search", {"query": q_parts[1].strip()}),)
            )
            search = prepare(search_call)
            out_text, is_err = (
                (search, True) if isinstance(search, str) else execute_call(*search, direct=True)
            )
            batch.reply(out_text, is_err)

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
            if file_hint and not final_only:
                req = replace(req, instructions=req.instructions + "\n" + file_hint)
                file_hint = ""
            if citation_retry and session.web:
                req = replace(req, instructions=req.instructions + "\n" + session.web.retry_hint())
            if script_retried:
                req = replace(
                    req,
                    instructions=req.instructions
                    + "\nПерепиши ответ строго на языке вопроса пользователя, "
                    "без смены языка и посторонних алфавитов.",
                )
            try:
                fitted, ctx_chars = req.fit_context(limits.context_chars)
            except ProviderFailure as exc:
                if exc.status == "context_limit" and not final_only:
                    final_only = True
                    req = session.request(final_only=True)
                    fitted, ctx_chars = req.fit_context(limits.context_chars)
                else:
                    raise
            before_budget = fitted.messages

            timeout = remaining()
            fitted, reserved = budget.model(
                fitted,
                limits.max_total_tokens,
                task_charged=task_charged,
                step_reserved=step_reserved,
            )
            if fitted.messages is not before_budget:
                # The token budget can drop extra turns after fitting the character limit.
                _, ctx_chars = fitted.fit_context(limits.context_chars)
            session.record_request(fitted, ctx_chars)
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
                if (
                    isinstance(exc, EmptyCompletion)
                    and not fitted.final_only
                    and steps < limits.max_steps
                    and budget.has_step()
                    and tool_calls
                    and fitted.messages
                    and fitted.messages[-1].role == "tool"
                    and not fitted.messages[-1].error
                ):
                    if events and events.on_model_end:
                        events.on_model_end(exc.usage, exc.reasoning_chars)
                    output_retried = final_only = True
                    LOG.warning("empty_completion_retry")
                    continue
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

            session.last_prompt_tokens = response.usage.get("prompt_tokens")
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
                if (
                    not script_retried
                    and steps < limits.max_steps
                    and budget.has_step()
                    and _has_language_drift(
                        decision.text,
                        text_q,
                        [
                            m.content
                            for m in session.transcript.messages
                            if m.role in {"user", "tool"}
                        ],
                    )
                ):
                    script_retried = final_only = True
                    LOG.warning("script_drift_retry")
                    continue
                can_correct = (
                    not report_retried
                    and not write_proposed
                    and not declined_tools
                    and steps + 2 <= limits.max_steps
                    and budget.steps >= 2
                    and budget.calls > 0
                )
                if pending_read and any(
                    name in _TABLE_READERS and Path(str(dict(args).get("path", ""))) == pending_read
                    for name, args in completed_ok_calls
                ):
                    pending_read = None
                if pending_read and any(c.isdigit() for c in answer):
                    if can_correct and any(t.name in _TABLE_READERS for t in fitted.tools):
                        report_retried = True
                        file_hint = (
                            "Файл ещё не перечитан в этом ходе. Перечитай запрошенную таблицу "
                            "инструментом перед расчётом. Не используй прошлые значения."
                        )
                        LOG.warning("table_reread_retry")
                        continue
                    LOG.warning("table_reread_missing")
                    answer = "Не удалось перечитать таблицу. Новые значения не проверены."
                if report_requested and not any(name in FILE_TOOLS for name, _ in mutated_ok_keys):
                    if (
                        can_correct
                        and approve is not None
                        and "file_write" in session.profile.confirm_tools
                        and any(t.name == "file_write" for t in fitted.tools)
                        and not re.search(r"(?i)\b(?:не|not)\b|\?", answer)
                    ):
                        report_retried = True
                        file_hint = (
                            "Запись файла не выполнена. Если пользователь явно просил сохранить "
                            "отчёт, вызови file_write с текстом. Smith запросит подтверждение. "
                            "Не утверждай, что файл сохранён, без успешного вызова."
                        )
                        LOG.warning("report_write_retry")
                        continue
                    if _SAVED.search(answer):
                        LOG.warning("unverified_report_write")
                        # Keep the report, removing unsupported claims even after a denial.
                        parts = re.split(r"(?<=[.!?])(?= )|(?=\n)", answer)
                        body = "".join(part for part in parts if not _SAVED.search(part))
                        answer = ("Файл не записан.\n\n" + body.strip()).rstrip()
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

            if any(c.name in FILE_TOOLS for c in raw_calls):
                write_proposed = True
            calls = batch.register(raw_calls)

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

            batch.announce()
            for c, item in zip(calls, prepared, strict=True):
                if batch_error:
                    out_text, is_err = failure(batch.current, batch_error)
                elif isinstance(item, str):
                    out_text, is_err = failure(batch.current, item)
                else:
                    out_text, is_err = execute_call(*item)
                    if is_err and c.name in declined_tools and item[1].spec.mutating:
                        declined_labels.append(f"{batch.remaining[0]} (отклонено, не повторяй)")
                batch.reply(out_text, is_err)
                if is_err:
                    consecutive_errors += 1
                else:
                    consecutive_errors = 0

            update_progress(())
            batch.close()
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
