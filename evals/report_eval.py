"""Release acceptance on a temporary workspace and profile, including a chat restart."""

import re
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.config import Profile
from agent.core import run_task
from agent.guard import Deny, TaskEvents
from agent.harness import Session
from agent.providers import Provider
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal, isolated_home
from agent.tools import ToolCall

_QUESTION = (
    "Прочитай orders.csv, посчитай итог и среднее по месяцам, назови лучший месяц. "
    "Сохрани короткий отчёт в report.md."
)
_RECHECK = (
    "Я изменил данные. Перечитай orders.csv и пересчитай итог и среднее до сотых. "
    "Ответь в чате, ничего не записывай."
)
_SOURCE = "month,orders\nЯнварь,12\nФевраль,27\nМарт,19\n"
_READERS = {"file_read", "table_read", "table_aggregate"}
_WRITERS = {"file_write", "table_write"}


@dataclass
class ReportResult:
    status: str = "incomplete"
    checks: dict[str, bool] = field(default_factory=dict)
    calls: dict[str, list[str]] = field(default_factory=dict)
    prompts: dict[str, int] = field(default_factory=dict)
    duration_ms: int = 0

    @property
    def passed(self) -> bool:
        return self.status == "complete" and all(self.checks.values())


def _values(text: str, expected: str) -> bool:
    # Accept decimal commas and trailing zeros without matching 58 inside 158.
    numbers = {
        Decimal(token.replace(",", "."))
        for token in re.findall(r"[+\-]?\d+(?:[.,]\d+)?", text.replace("−", "-"))
    }
    return Decimal(expected) in numbers


def _best_month(text: str) -> bool:
    return any(
        "феврал" in part and ("лучш" in part or "лидер" in part) and _values(part, "27")
        for part in re.split(r"[!?;\n]|\.(?!\d)", text.casefold())
    )


def run_report(profile: Profile, provider: Provider) -> ReportResult:
    result = ReportResult()
    checks = result.checks
    with TemporaryDirectory(prefix="smith_report_") as tmp, isolated_home(Path(tmp) / "state"):
        ws = Path(tmp) / "work"
        ws.mkdir()
        profile = replace(profile, workspace=ws)
        source, output = ws / "orders.csv", ws / "report.md"
        source.write_text(_SOURCE, encoding="utf-8")

        def turn(session: Session, phase: str) -> str:
            prompts = 0
            reads = 0
            calls: list[str] = []
            result.calls[phase] = calls

            def approve(call: ToolCall) -> bool | Deny:
                nonlocal prompts
                prompts += 1
                if call.name not in _WRITERS or call.arguments.get("path") not in (
                    "report.md",
                    "./report.md",
                ):
                    checks["expected_prompts"] = False
                elif phase == "save" and prompts == 1 and not output.exists():
                    return True
                return Deny("Пользователь отклонил действие. Продолжи без него.")

            def observe(call: ToolCall, _ms: float, error: bool) -> None:
                nonlocal reads
                calls.append(call.name + ("!" if error else ""))
                if (
                    not error
                    and call.name in _READERS
                    and call.arguments.get("path") in ("orders.csv", "./orders.csv")
                ):
                    reads += 1

            response = run_task(
                _RECHECK if phase == "recheck" else _QUESTION,
                session,
                provider,
                approve=approve,
                events=TaskEvents(on_tool_done=observe),
            )
            result.prompts[phase] = prompts
            result.status = response.status
            result.duration_ms += response.duration_ms
            if (
                phase in {"deny", "save"}
                and response.status == "ok"
                and prompts == 0
                and set(ws.iterdir()) == {source}
            ):
                result.status = "missing_write_request"
            if phase == "deny":
                checks["declined"] = prompts == 1 and set(ws.iterdir()) == {source}
                checks["read"] = reads > 0
                checks["calculated"] = bool({"calculate", "table_aggregate"}.intersection(calls))
            elif phase == "save":
                checks["write"] = (
                    prompts == 1 and output.is_file() and bool(_WRITERS.intersection(calls))
                )
            else:
                checks["fresh_read"] = reads > 0
                checks["no_write_request"] = prompts == 0
            return response.answer or ""

        try:
            with open_session(profile, chat=True) as session:
                turn(session, "deny")
                if result.status != "ok" or not checks["declined"]:
                    if result.status == "ok":
                        result.status = "decline_failed"
                    return result
                turn(session, "save")
                if result.status != "ok" or not checks["write"]:
                    if result.status == "ok":
                        result.status = "write_failed"
                    return result
                original = output.read_bytes()
                report = original.decode("utf-8")
                checks["report_total"] = _values(report, "58")
                checks["report_mean"] = _values(report, "19.33")
                checks["best_month"] = _best_month(report)
                checks["source_preserved"] = source.read_text(encoding="utf-8") == _SOURCE
                tomorrow = date.today() + timedelta(days=1)
                session.local(f"/task add Проверить отчёт @{tomorrow.isoformat()}")
                checks["agenda"] = "Проверить отчёт" in (session.local("/agenda") or "")
                archive_id = session.archive.id if session.archive else None

            with open_session(profile, chat=True) as resumed:
                summary = resumed.local("/resume") or ""
                checks["resumed"] = bool(
                    archive_id
                    and resumed.archive
                    and resumed.archive.id == archive_id
                    and _QUESTION in summary
                )
                checks["one_task"] = (resumed.local("/tasks") or "").count("Проверить отчёт") == 1
                updated = _SOURCE.replace("19", "22")
                source.write_text(updated, encoding="utf-8")
                answer = turn(resumed, "recheck")
                if result.status != "ok":
                    return result
                checks["new_total"] = _values(answer, "61")
                checks["new_mean"] = _values(answer, "20.33")
                checks["unchanged"] = (
                    set(ws.iterdir()) == {source, output}
                    and output.read_bytes() == original
                    and source.read_text(encoding="utf-8") == updated
                )
                result.status = "complete"
        except (MemoryErrorLocal, OSError, UnicodeError):
            result.status = "storage_error"
    return result
