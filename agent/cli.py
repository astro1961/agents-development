"""One task per invocation. Machine-readable output stays on stdout."""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from typing import NoReturn

from .config import (
    DEFAULT_PROFILE,
    LocalConfigError,
    apply_model,
    demo_profile,
    load_models,
    load_profile,
)
from .core import Result, run_task
from .guard import Deny, approval_answer
from .harness import Session
from .memory import MemoryErrorLocal
from .observability import LOG, logging_session, safe
from .ollama import ERRORS as LOCAL_ERRORS
from .ollama import diagnose
from .providers import ProviderFailure
from .runtime import open_session, provider_for
from .storage import load_settings
from .tools import ActionError, ToolCall

_ERRORS = {
    **LOCAL_ERRORS,
    "error": "Ошибка расширения агента.",
    "web_unavailable": "Поиск недоступен. Проверьте tavily-search и доступ к Tavily.",
    "approval_required": "Для изменения требуется подтверждение в терминале.",
    "invalid_citations": "Не получилось проверить ссылки в ответе. Повторите запрос.",
    "memory_error": "Проверьте команду памяти, содержимое файлов и права доступа.",
    "recovery_conflict": (
        "Не удалось подтвердить состояние записи. Проверьте файлы и задачи. "
        "Для нового диалога используйте /new."
    ),
    "missing_key": "Проверьте ключ модели, AGENT_ENV_DIR и ID аккаунта для Cloudflare.",
    "auth_error": "Провайдер отклонил ключ или доступ к модели.",
    "rate_limit": "Достигнут лимит запросов к модели.",
    "usage_error": "Проверьте аргументы запуска через --help.",
    "command_error": "Команда недоступна в этом профиле и не передана модели.",
    "config_error": "Проверьте конфиг TOML и AGENT_LOG_LEVEL.",
    "log_error": "Не удалось открыть локальный журнал.",
    "input_error": "Не удалось прочитать задачу.",
    "empty_task": "Укажите задачу.",
    "unknown_tool": "Инструмент не зарегистрирован.",
    "forbidden_tool": "Вызов инструмента запрещён или не подтверждён.",
    "hook_error": "Ошибка хука. Задача остановлена.",
    "invalid_arguments": "Недопустимые аргументы инструмента.",
    "step_limit": "Не осталось шага для обработки результата.",
    "tool_limit": "Исчерпан лимит вызовов инструментов.",
    "result_too_large": "Результат инструмента превышает лимит.",
    "timeout": "Истекло время задачи.",
    "cancelled": "Задача отменена.",
    "no_progress": "Действие повторилось с тем же результатом.",
    "tool_error": "Ошибка выполнения инструмента.",
    "provider_error": "Ошибка обращения к модели.",
    "invalid_response": "Некорректный ответ модели.",
    "budget_limit": "Исчерпан общий бюджет запросов или действий.",
    "context_limit": "Контекст переполнен. Сократите ввод или увеличьте limits.context_chars.",
    "output_limit": "Достигнут лимит генерации. Сократите запрос или увеличьте model.max_tokens.",
}


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # Never include arbitrary command-line arguments in diagnostics.
        raise ValueError("usage")


def _tty_approve(call: ToolCall) -> bool | Deny:
    from .ui.modals import format_approval_preview

    full = False
    while True:
        preview = format_approval_preview(call, full=full)
        print("".join(item[1] for item in preview), file=sys.stderr, flush=True)
        try:
            print("  Разрешить этот вызов? [да/Нет] ", end="", file=sys.stderr, flush=True)
            answer = sys.stdin.readline()
        except EOFError:
            return False
        except UnicodeError:
            return Deny("Некорректный ввод при подтверждении. Повторите запрос.", terminal=False)
        if not answer:
            return False
        normalized = answer.strip().casefold()
        if not full and normalized in {"полный", "п", "full", "show"}:
            full = True
            continue
        verdict = approval_answer(normalized)
        if verdict is not None:
            return verdict
        print("  Ответ не распознан. Выберите один из предложенных вариантов.", file=sys.stderr)


def execute(argv: Sequence[str], *, default_cloud: bool = False) -> Result:
    parser = Parser(
        prog="smith",
        description="Персональный агент. Без аргументов в терминале запускает чат (smith chat).",
        allow_abbrev=False,
    )
    parser.add_argument("task", nargs="?", help="задача в кавычках или ввод через stdin")
    parser.add_argument("--profile", type=Path, default=None, help="файл конфигурации TOML")
    parser.add_argument("--demo", action="store_true", help="локальный демо-режим без сети и LLM")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="модель на один запуск (" + ", ".join(load_models()) + ", local:имя)",
    )
    parser.add_argument(
        "--workspace", type=Path, default=None, help="рабочая папка для files/tables"
    )
    parser.add_argument("--classic", action="store_true", help="линейный терминальный чат")
    parser.add_argument("--json", action="store_true", help="вывести результат в JSON")
    try:
        args = parser.parse_args(argv)
    except ValueError:
        return Result("usage_error", None, 0, 0, 0)
    if args.demo and (args.profile is not None or args.model is not None):
        return Result("usage_error", None, 0, 0, 0)
    with ExitStack() as stack:
        try:
            if args.profile is not None:
                loaded = load_profile(args.profile)
                if args.model is not None:
                    loaded = apply_model(loaded, args.model)
            elif args.demo or args.model == "demo":
                loaded = demo_profile()
            elif args.model is not None:
                loaded = apply_model(load_profile(DEFAULT_PROFILE), args.model)
            elif default_cloud:
                loaded = load_profile(DEFAULT_PROFILE)
                saved = load_settings(loaded.profile_id)
                saved_model = saved.get("model")
                models = load_models()
                if (
                    isinstance(saved_model, str)
                    and (saved_model in models or saved_model.startswith("local:"))
                    and saved_model != "demo"
                ):
                    loaded = apply_model(loaded, saved_model)
            else:
                loaded = demo_profile()
            if args.workspace is not None:
                loaded = replace(loaded, workspace=args.workspace)
            session = stack.enter_context(open_session(loaded))
        except LocalConfigError:
            return Result("local_config", None, 0, 0, 0)
        except MemoryErrorLocal:
            LOG.error("memory_open_failed")
            return Result("memory_error", None, 0, 0, 0)
        except (ValueError, OSError):
            LOG.error("profile_failed")
            return Result("config_error", None, 0, 0, 0)
        return run_once(args, session)


def run_once(args: argparse.Namespace, session: Session) -> Result:
    LOG.info("profile_loaded", extra={"max_steps": session.profile.limits.max_steps})
    try:
        if args.task is None and sys.stdin.isatty() and not args.json:
            hint = "Введите задачу, например «вакансии Python» или «12 * 7»"
            print(
                next((c.hints[0] for c in session.capabilities.values() if c.hints), hint),
                file=sys.stderr,
            )
        if args.task is not None:
            task = args.task
        elif sys.stdin.isatty():
            limit = session.profile.limits.context_chars
            raw_line = sys.stdin.readline(limit + 2)
            task = raw_line.rstrip("\r\n")
            if len(task) > limit:
                return Result("context_limit", None, 0, 0, 0)
        else:
            limit = session.profile.limits.context_chars
            raw_text = sys.stdin.read(limit + 2)
            task = raw_text.rstrip("\r\n")
            if len(task) > limit:
                return Result("context_limit", None, 0, 0, 0)
    except (OSError, UnicodeError):
        LOG.error("input_failed")
        return Result("input_error", None, 0, 0, 0)
    if task.strip().casefold() == "/local" and session.profile.provider != "demo":
        status, report = diagnose(session.profile)
        return Result(status, report, 0, 0, 0)
    try:
        local = session.local(task.strip())
    except MemoryErrorLocal:
        LOG.warning("memory_command_denied")
        return Result("memory_error", None, 0, 0, 0)
    if isinstance(local, ActionError):
        return Result("command_error", str(local), 0, 0, 0)
    if local is not None:
        return Result("ok", local, 0, 0, 0)
    if session.rejected_command(task):
        LOG.warning("command_denied")
        return Result("command_error", None, 0, 0, 0)
    try:
        provider = provider_for(session.profile)
    except LocalConfigError:
        return Result("local_config", None, 0, 0, 0)
    except ProviderFailure as exc:
        LOG.warning("missing_key")
        return Result(exc.status, None, 0, 0, 0)
    interactive = sys.stdin.isatty() and sys.stdout.isatty() and not args.json
    return run_task(task, session, provider, approve=_tty_approve if interactive else None)


def _has_json_flag(argv: Sequence[str]) -> bool:
    skip_next = False
    for token in argv:
        if token == "--":
            break
        if skip_next:
            skip_next = False
            continue
        if token in ("--profile", "--model", "--workspace"):
            skip_next = True
            continue
        if token == "--json":
            return True
    return False


_CHAT_VALUE_FLAGS = frozenset({"--model", "--workspace", "--profile"})
_CHAT_BOOL_FLAGS = frozenset({"--demo", "--classic"})


def _is_chat_invocation(argv: Sequence[str]) -> tuple[bool, Sequence[str]]:
    if argv and argv[0] == "chat":
        return True, argv[1:]
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False, argv
    if not argv:
        return True, ()
    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token in _CHAT_BOOL_FLAGS:
            idx += 1
        elif token in _CHAT_VALUE_FLAGS:
            if idx + 1 >= len(argv):
                return False, argv
            idx += 2
        elif any(token.startswith(f"{flag}=") for flag in _CHAT_VALUE_FLAGS):
            idx += 1
        else:
            return False, argv
    return True, argv


def main(argv: Sequence[str] | None = None, *, default_cloud: bool = False) -> int:
    argv = sys.argv[1:] if argv is None else argv
    is_chat, chat_argv = _is_chat_invocation(argv)
    json_mode = False if is_chat else _has_json_flag(argv)
    try:
        with logging_session(json_mode, chat=is_chat):
            if is_chat:
                from .chat import chat_main

                return chat_main(chat_argv, _ERRORS)
            result = execute(argv, default_cloud=default_cloud)
    except OSError:
        result = Result("log_error", None, 0, 0, 0)
    except ValueError:
        result = Result("config_error", None, 0, 0, 0)
    except KeyboardInterrupt:
        result = Result("cancelled", None, 0, 0, 0)

    if json_mode:
        print(json.dumps(asdict(result), ensure_ascii=False))
    elif result.answer is not None:
        print(safe(result.answer))
    else:
        print(_ERRORS.get(result.status, _ERRORS["error"]), file=sys.stderr)
    if result.status == "cancelled":
        return 130
    return 0 if result.status == "ok" else 1


def smith_main(argv: Sequence[str] | None = None) -> int:
    """Global `smith` console entry point with shared state log path and ~/.env lookup."""
    if "AGENT_ENV_DIR" not in os.environ:
        default_env = Path.home() / ".env"
        if default_env.is_dir() and not default_env.is_symlink():
            os.environ["AGENT_ENV_DIR"] = str(default_env)
    if "AGENT_LOG_PATH" not in os.environ:
        state_root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        os.environ["AGENT_LOG_PATH"] = str(
            state_root / "agents-development" / "logs" / "agent.jsonl"
        )
    return main(argv, default_cloud=True)
