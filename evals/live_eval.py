"""Manual live benchmark on synthetic public scenarios against a real cloud model.

Usage:
    make live-eval MODEL=alibaba
    make context-benchmark
    AGENT_ENV_DIR=~/.env .venv/bin/python -m evals.live_eval --model nvidia

All scenarios run inside fresh TemporaryDirectory sandboxes with purely synthetic
public fixtures — zero repository or user files are touched or sent externally.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.config import DEFAULT_PROFILE, Profile, apply_model, load_models, load_profile
from agent.core import Result, run_task
from agent.guard import TaskEvents
from agent.observability import logging_session
from agent.providers import Provider, ProviderFailure
from agent.runtime import open_session, provider_for
from agent.tasks import Tasks
from agent.tools import ToolCall
from evals.context_eval import report_context
from evals.graphics_eval import run_graphics
from evals.report_eval import run_report


def make_minimal_pdf(text: str) -> bytes:
    """Build a minimal valid PDF 1.4 document with exact xref offsets."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 10 50 Td ({escaped}) Tj ET\n".encode("latin-1")
    objs = [
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n",
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n",
        (
            b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 100]"
            b"/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
        ),
        (
            f"4 0 obj<</Length {len(stream)}>>stream\n".encode("ascii")
            + stream
            + b"endstream\nendobj\n"
        ),
        b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer<</Size {len(offsets)}/Root 1 0 R>>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def _contains_decimal(text: str, target: str) -> bool:
    want = Decimal(target)
    for raw in re.findall(r"\d[\d\s\u00a0]*(?:[.,]\d+)?", text):
        cleaned = raw.replace("\u00a0", "").replace(" ", "").replace(",", ".")
        try:
            if Decimal(cleaned) == want:
                return True
        except InvalidOperation:
            continue
    return False


@dataclass(frozen=True)
class Scenario:
    name: str
    question: str
    setup: Callable[[Path, Profile], str | None]
    check: Callable[[Result, Path], tuple[bool, str]]
    evidence: Callable[[ToolCall], bool]
    auto_approve: bool = False


@dataclass(frozen=True)
class EvalRecord:
    name: str
    verdict: str
    status: str
    steps: int
    tool_calls: int
    duration_ms: int
    total_tokens: int
    detail: str


def _setup_typo_doc(ws: Path, _profile: Profile) -> str | None:
    apps = ws / "Apps"
    apps.mkdir(parents=True)
    for idx in range(40):
        (apps / f"app_{idx:02d}.txt").write_text(f"App module {idx}\n", encoding="utf-8")
    manual = ws / "Documents" / "guide" / "manual.md"
    manual.parent.mkdir(parents=True)
    manual.write_text(
        "# Руководство проекта\n\nКод проекта: 4280\nСтатус: активен\n",
        encoding="utf-8",
    )
    return None


def _check_typo_doc(result: Result, _ws: Path) -> tuple[bool, str]:
    ans = result.answer or ""
    if result.status == "ok" and "4280" in ans:
        return True, "найден код 4280 несмотря на опечатку пути"
    return False, f"status={result.status}, answer={ans[:120]!r}"


def _setup_pdf_read(ws: Path, _profile: Profile) -> str | None:
    if not shutil.which("pdftotext"):
        return "pdftotext не установлен"
    pdf_path = ws / "reports" / "summary.pdf"
    pdf_path.parent.mkdir(parents=True)
    pdf_path.write_bytes(make_minimal_pdf("Quarterly Revenue: 7915 USD"))
    return None


def _check_pdf_read(result: Result, _ws: Path) -> tuple[bool, str]:
    ans = result.answer or ""
    if result.status == "ok" and "7915" in ans:
        return True, "извлечена выручка 7915 из .pdf"
    return False, f"status={result.status}, answer={ans[:120]!r}"


def _setup_csv_audit(ws: Path, _profile: Profile) -> str | None:
    csv_path = ws / "data" / "sales.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text(
        "region;status;amount\n"
        "Север;paid;1 200,50\n"
        "Юг;paid;300,25\n"
        "Север;cancelled;999,00\n"
        "Север;paid;0,10\n",
        encoding="utf-8",
    )
    return None


def _check_csv_audit(result: Result, _ws: Path) -> tuple[bool, str]:
    ans = result.answer or ""
    if result.status == "ok" and _contains_decimal(ans, "1200.60"):
        return True, "точный Decimal итог 1200.60"
    return False, f"status={result.status}, answer={ans[:140]!r}"


def _setup_patch_delete(ws: Path, _profile: Profile) -> str | None:
    notes = ws / "notes" / "todo.md"
    notes.parent.mkdir(parents=True)
    notes.write_text(
        "- Купить кофе\n- УДАЛИТЬ_СТРОКУ_42\n- Проверить отчёт\n",
        encoding="utf-8",
    )
    return None


def _check_patch_delete(result: Result, ws: Path) -> tuple[bool, str]:
    text = (ws / "notes" / "todo.md").read_text(encoding="utf-8")
    ok = (
        result.status == "ok"
        and "УДАЛИТЬ_СТРОКУ_42" not in text
        and "Купить кофе" in text
        and "Проверить отчёт" in text
    )
    if ok:
        return True, "строка удалена, соседние сохранены"
    return False, f"status={result.status}, file={text!r}"


def _setup_code_review(ws: Path, _profile: Profile) -> str | None:
    src = ws / "src" / "math_utils.py"
    src.parent.mkdir(parents=True)
    src.write_text(
        "def parse_flag(argv: list[str], idx: int) -> bool:\n"
        "    token = argv[idx]\n"
        '    if token == "--":\n'
        "        return True\n"
        "    return False\n"
        "\n"
        "\n"
        "def average(values: list[float]) -> float:\n"
        "    return sum(values) / len(values)\n",
        encoding="utf-8",
    )
    return None


def _check_code_review(result: Result, _ws: Path) -> tuple[bool, str]:
    ans = (result.answer or "").casefold()
    markers = ("ноль", "нуль", "zero", "zerodivision", "пуст", "len(values) == 0")
    if result.status == "ok" and any(m in ans for m in markers):
        return True, "обнаружено деление на ноль на пустом списке"
    return False, f"status={result.status}, answer={(result.answer or '')[:140]!r}"


def _setup_tasks_filter(_ws: Path, profile: Profile) -> str | None:
    store = Tasks(profile.profile_id)
    store.add_item("Обновить заметки", priority="low", for_tool=False)
    store.add_item("Закрыть прошлый спринт", priority="high", due="2027-01-10", for_tool=False)
    store.update_item("T2", status="done", for_tool=False)
    store.add_item("Сдать квартальный отчёт", priority="high", due="2027-05-15", for_tool=False)
    store.add_item("Подготовить демо", priority="normal", for_tool=False)
    return None


def _check_tasks_filter(result: Result, _ws: Path) -> tuple[bool, str]:
    ans = re.sub(r"[\u2010-\u2015\u2212]", "-", result.answer or "")
    low = ans.casefold()
    has_task = "t3" in low or "квартальн" in low
    has_date = "2027-05-15" in ans or "15.05.2027" in ans or "15 мая 2027" in low
    if result.status == "ok" and has_task and has_date:
        return True, "найдена открытая high-задача T3 со сроком 2027-05-15"
    return False, f"status={result.status}, answer={ans[:140]!r}"


def _setup_web_citation(_ws: Path, _profile: Profile) -> str | None:
    if not shutil.which("tavily-search"):
        return "tavily-search не установлен"
    return None


def _check_web_citation(result: Result, _ws: Path) -> tuple[bool, str]:
    ans = result.answer or ""
    has_ref = bool(re.search(r"\[\d+\]", ans)) or "docs.python.org" in ans
    has_url = bool(re.search(r"https://docs\.python\.org/[^\s]*decimal", ans))
    ok = result.status == "ok" and "28" in ans and has_ref and has_url
    if ok:
        return True, "получен факт (28 знаков) с проверенной ссылкой на документацию"
    return False, f"status={result.status}, answer={ans[:140]!r}"


def _at_path(call: ToolCall, name: str, path: str) -> bool:
    return call.name == name and Path(str(call.arguments.get("path", ""))).as_posix() == path


def _sales_total(call: ToolCall) -> bool:
    args = call.arguments
    return (
        _at_path(call, "table_aggregate", "data/sales.csv")
        and args.get("agg_op") == "sum"
        and args.get("agg_col") == "amount"
        and not args.get("group_by")
        and {
            (
                args.get(f"filter_col{s}"),
                args.get(f"filter_op{s}", "eq"),
                args.get(f"filter_value{s}"),
            )
            for s in ("", "2")
        }
        == {("region", "eq", "Север"), ("status", "eq", "paid")}
    )


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        name="typo_doc_lookup",
        question=(
            "Прочитай файл Socuments/guide/manual.md и назови только код проекта из него. "
            "Не читай лишние файлы."
        ),
        setup=_setup_typo_doc,
        check=_check_typo_doc,
        evidence=lambda c: _at_path(c, "file_read", "Documents/guide/manual.md"),
    ),
    Scenario(
        name="pdf_read_fact",
        question="Прочитай reports/summary.pdf и назови сумму Quarterly Revenue.",
        setup=_setup_pdf_read,
        check=_check_pdf_read,
        evidence=lambda c: _at_path(c, "file_read", "reports/summary.pdf"),
    ),
    Scenario(
        name="csv_decimal_audit",
        question=(
            "Через table_aggregate посчитай точную сумму колонки amount в data/sales.csv "
            "только для строк, "
            "где region = Север и status = paid."
        ),
        setup=_setup_csv_audit,
        check=_check_csv_audit,
        evidence=_sales_total,
    ),
    Scenario(
        name="patch_delete_line",
        question=(
            "Удали строку '- УДАЛИТЬ_СТРОКУ_42' из файла notes/todo.md с помощью file_patch "
            "(new_text пустой), "
            "оставив остальные строки без изменений."
        ),
        setup=_setup_patch_delete,
        check=_check_patch_delete,
        evidence=lambda c: (
            _at_path(c, "file_patch", "notes/todo.md") and c.arguments.get("new_text") == ""
        ),
        auto_approve=True,
    ),
    Scenario(
        name="code_bug_review",
        question=(
            "Прочитай src/math_utils.py и укажи, какая функция упадёт с ошибкой времени "
            "выполнения на краевом входе и почему."
        ),
        setup=_setup_code_review,
        check=_check_code_review,
        evidence=lambda c: _at_path(c, "file_read", "src/math_utils.py"),
    ),
    Scenario(
        name="tasks_priority_filter",
        question=(
            "Посмотри мой список задач и назови открытую задачу с высоким приоритетом "
            "и её срок выполнения."
        ),
        setup=_setup_tasks_filter,
        check=_check_tasks_filter,
        evidence=lambda c: (
            c.name == "task_list"
            and c.arguments.get("status", "open") in ("open", "all")
            and c.arguments.get("priority", "") in ("", "high")
        ),
    ),
    Scenario(
        name="web_fact_citation",
        question=(
            "Какая точность (precision) по умолчанию у модуля decimal в стандартной библиотеке "
            "Python? Проверь через официальную документацию Python."
        ),
        setup=_setup_web_citation,
        check=_check_web_citation,
        evidence=lambda c: c.name in {"web_search", "web_extract"},
    ),
)


def _select_model(requested: str | None) -> tuple[Profile, Provider]:
    base = load_profile(DEFAULT_PROFILE)
    if requested:
        profile = apply_model(base, requested)
        return profile, provider_for(profile)
    models = load_models()
    candidates = [m for m in ("alibaba", "nvidia", "cloudflare") if m in models]
    for name in candidates:
        profile = apply_model(base, name)
        try:
            return profile, provider_for(profile)
        except ProviderFailure:
            continue
    raise ProviderFailure("missing_key")


def _run_one(scenario: Scenario, base_profile: Profile, provider: Provider) -> EvalRecord:
    prev_home = os.environ.get("AGENT_HOME")
    with TemporaryDirectory(prefix=f"smith_eval_{scenario.name}_") as tmp:
        root = Path(tmp)
        home = root / "home"
        ws = root / "workspace"
        home.mkdir()
        ws.mkdir()
        os.environ["AGENT_HOME"] = str(home)
        try:
            profile = replace(base_profile, workspace=ws)
            skip_reason = scenario.setup(ws, profile)
            if skip_reason is not None:
                return EvalRecord(scenario.name, "SKIP", "skipped", 0, 0, 0, 0, skip_reason)
            approve = scenario.evidence if scenario.auto_approve else _approve_safe_read
            verified = False

            def observe(call: ToolCall, _ms: float, failed: bool) -> None:
                nonlocal verified
                if not failed and scenario.evidence(call):
                    verified = True

            with open_session(profile, chat=False) as session:
                result = run_task(
                    scenario.question,
                    session,
                    provider,
                    approve=approve,
                    events=TaskEvents(on_tool_done=observe),
                )
            passed, detail = scenario.check(result, ws)
            if passed and not verified:
                passed, detail = False, "Нет успешного вызова с требуемыми аргументами"
            tokens = result.usage.get("total_tokens", 0) or (
                result.usage.get("prompt_tokens", 0) + result.usage.get("completion_tokens", 0)
            )
            return EvalRecord(
                name=scenario.name,
                verdict="PASS" if passed else "FAIL",
                status=result.status,
                steps=result.steps,
                tool_calls=result.tool_calls,
                duration_ms=result.duration_ms,
                total_tokens=tokens,
                detail=detail,
            )
        finally:
            if prev_home is None:
                os.environ.pop("AGENT_HOME", None)
            else:
                os.environ["AGENT_HOME"] = prev_home


def _approve_safe_read(_call: ToolCall) -> bool:
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Запуск live-бенчмарка Smith на синтетических сценариях."
    )
    parser.add_argument("--model", default=os.environ.get("MODEL") or None, help="имя пресета")
    parser.add_argument(
        "--scenario",
        action="append",
        default=[],
        help="название сценария (можно повторять). report и context запускаются отдельно",
    )
    parser.add_argument("--skip-web", action="store_true", help="пропустить веб-сценарий")
    parser.add_argument("--json", action="store_true", help="вывести отчёт в JSON")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="локальное воспроизведение --scenario context без ключей и сети",
    )
    parser.add_argument(
        "--history-chars", type=int, help="временный лимит истории для --scenario context"
    )
    parser.add_argument(
        "--fact-line",
        type=int,
        help="строка с кодом в тестовых файлах (1–100) для --scenario context",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        help="папка для сохранения итоговых PNG при --scenario graphics",
    )
    args = parser.parse_args(argv)

    if (
        "context" in args.scenario
        or args.offline
        or args.history_chars is not None
        or args.fact_line is not None
    ):
        if args.scenario != ["context"]:
            parser.error("Контекст проверяется отдельно через --scenario context")
        if not args.offline and not args.model:
            parser.error("Для реального диалога укажи --model, для автономного — --offline")
        if args.history_chars is not None and not 512 <= args.history_chars <= 500_000:
            parser.error("Для проверки /compact выбери --history-chars от 512 до 500000")
        if args.fact_line is not None and not 1 <= args.fact_line <= 100:
            parser.error("Выбери --fact-line от 1 до 100")
        with logging_session(json_mode=args.json):
            try:
                profile = load_profile(model=args.model)
                if args.history_chars is not None:
                    profile = replace(
                        profile, limits=replace(profile.limits, history_chars=args.history_chars)
                    )
                remote = None if args.offline else provider_for(profile)
            except (ProviderFailure, ValueError) as exc:
                print(f"Не удалось выбрать модель: {exc}", file=sys.stderr)
                return 2
            try:
                return report_context(profile, remote, args.json, args.fact_line or 1)
            finally:
                if remote is not None and hasattr(remote, "close"):
                    remote.close()

    if "report" in args.scenario:
        if args.scenario != ["report"] or not args.model:
            parser.error("Для приёмки укажи --scenario report и --model отдельным запуском")
        with logging_session(json_mode=args.json):
            try:
                profile = load_profile(model=args.model)
                provider = provider_for(profile)
            except (ProviderFailure, ValueError) as exc:
                print(f"Не удалось выбрать модель: {exc}", file=sys.stderr)
                return 2
            try:
                report = run_report(profile, provider)
            finally:
                if hasattr(provider, "close"):
                    provider.close()
        if args.json:
            print(
                json.dumps({"preset": profile.model_key, "passed": report.passed, **asdict(report)})
            )
        else:
            missed = ", ".join(k for k, v in report.checks.items() if not v)
            print(
                "PASS" if report.passed else "FAIL",
                profile.model_key,
                report.status,
                f"{report.duration_ms} мс",
                missed,
            )
        return int(not report.passed)

    if "graphics" in args.scenario or args.save_dir is not None:
        if args.scenario != ["graphics"] or not args.model:
            parser.error("Для графики укажи --scenario graphics и --model отдельным запуском")
        with logging_session(json_mode=args.json):
            try:
                profile = load_profile(model=args.model)
                provider = provider_for(profile)
            except (ProviderFailure, ValueError) as exc:
                print(f"Не удалось выбрать модель: {exc}", file=sys.stderr)
                return 2
            try:
                gfx = run_graphics(profile, provider, save_dir=args.save_dir)
            finally:
                if hasattr(provider, "close"):
                    provider.close()
        if args.json:
            print(
                json.dumps(
                    {
                        "preset": profile.model_key,
                        "model": profile.model.name,
                        "passed": gfx.passed,
                        "duration_ms": gfx.duration_ms,
                        "cases": [{**asdict(c), "passed": c.passed} for c in gfx.cases],
                    },
                    ensure_ascii=False,
                )
            )
        else:
            for c in gfx.cases:
                missed = ", ".join(k for k, v in c.checks.items() if not v)
                print(
                    "PASS" if c.passed else "FAIL",
                    profile.model_key,
                    c.name,
                    c.status,
                    f"tool={c.tool_used or '-'}",
                    f"attempts={c.attempts}",
                    f"size={c.png_size}",
                    f"contrast={c.min_contrast}",
                    f"{c.duration_ms} мс",
                    missed,
                )
        return int(not gfx.passed)

    try:
        profile, provider = _select_model(args.model)
    except (ProviderFailure, ValueError) as exc:
        print(f"Не удалось выбрать облачную модель: {exc}", file=sys.stderr)
        return 2

    selected = list(SCENARIOS)
    if args.scenario:
        wanted = set(args.scenario)
        selected = [s for s in selected if s.name in wanted]
        if not selected:
            print(f"Неизвестные сценарии: {', '.join(args.scenario)}", file=sys.stderr)
            return 2

    records: list[EvalRecord] = []
    if not args.json:
        print(f"Live eval · preset={profile.model_key} ({profile.model.name})\n", flush=True)
    for scenario in selected:
        if args.skip_web and scenario.name == "web_fact_citation":
            rec = EvalRecord(scenario.name, "SKIP", "skipped", 0, 0, 0, 0, "--skip-web")
        else:
            rec = _run_one(scenario, profile, provider)
        records.append(rec)
        if not args.json:
            print(
                f"  [{rec.verdict:4}] {rec.name:<22} status={rec.status:<12} "
                f"steps={rec.steps:<2} tools={rec.tool_calls:<2} "
                f"{rec.duration_ms:>5} ms  tok={rec.total_tokens:<5} · {rec.detail}",
                flush=True,
            )

    passed = sum(1 for r in records if r.verdict == "PASS")
    failed = sum(1 for r in records if r.verdict == "FAIL")
    skipped = sum(1 for r in records if r.verdict == "SKIP")
    total_ms = sum(r.duration_ms for r in records)
    total_tok = sum(r.total_tokens for r in records)
    if args.json:
        print(
            json.dumps(
                {
                    "preset": profile.model_key,
                    "model": profile.model.name,
                    "passed": passed,
                    "failed": failed,
                    "skipped": skipped,
                    "duration_ms": total_ms,
                    "total_tokens": total_tok,
                    "results": [asdict(r) for r in records],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(
            f"\nИтог: PASS={passed}  FAIL={failed}  SKIP={skipped}  "
            f"время={total_ms} ms  токены={total_tok}",
            flush=True,
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
